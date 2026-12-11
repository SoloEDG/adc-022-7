"""Coordinator driver: real multi-process run with faults and retries.

This is where the abstract :class:`Rendezvous` guarantees meet real
processes.  Per step it:

1. opens a rendezvous with a fence token and broadcasts work;
2. collects responses, letting a :class:`FaultPlan` duplicate / reorder /
   stale-inject deliveries *on the wire* before they reach the aggregator;
3. feeds every delivery to the aggregator - rejects never mutate state;
4. on a missing contributor (a simulated timeout/late message), bumps the
   fence and retries only the missing ranks; late mail from the old attempt
   and replayed old-epoch results are then rejected by the fence;
5. commits only the full quorum, then records the ledger entry.

The fault injection never edits aggregator internals; it only manipulates the
message stream, exactly like real network trouble.
"""
import pickle
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .messages import Contribution
from .model import initial_weights, noise_vector, sample_plan
from .rendezvous import Rendezvous
from .worker import WorkerPool


# --------------------------------------------------------------------------
# Fault plan: lists of (step, rank) where a wire fault is injected exactly once
# --------------------------------------------------------------------------
@dataclass
class FaultPlan:
    duplicates: List[Tuple[int, int]] = field(default_factory=list)
    out_of_order: List[Tuple[int, int]] = field(default_factory=list)
    stale: List[Tuple[int, int]] = field(default_factory=list)
    # A dropped reply simulates a real timeout: the worker's answer is never
    # delivered on the first attempt, collection times out and the step retries.
    timeouts: List[Tuple[int, int]] = field(default_factory=list)

    def take(self, kind: str, step: int, rank: int) -> bool:
        table = {
            "duplicate": self.duplicates,
            "out_of_order": self.out_of_order,
            "stale": self.stale,
            "timeout": self.timeouts,
        }[kind]
        hit = (step, rank) in table
        if hit:
            table.remove((step, rank))
        return hit


@dataclass
class StepTrace:
    step: int
    fence: int
    attempts: int
    accepted_ranks: Tuple[int, ...]
    rejects: List[dict]
    committed: bool


def wire_size(msg) -> int:
    """Bytes the contribution occupies when pickled across the process queue."""
    return len(pickle.dumps(msg, protocol=pickle.HIGHEST_PROTOCOL))


class Driver:
    def __init__(self, world_size, dim, steps, batch=64, lr=0.1, seed=7,
                 n_records=128, start_method="spawn", faults: Optional[FaultPlan] = None,
                 timeout=10.0):
        self.world_size = world_size
        self.dim = dim
        self.steps = steps
        self.batch = batch
        self.lr = lr
        self.seed = seed
        self.n_records = n_records
        self.timeout = timeout
        self.faults = faults or FaultPlan()
        self.start_method = start_method
        self.max_payload_bytes = 0
        self.timed_out = 0
        self.trace: List[StepTrace] = []

    # ------------------------------------------------------------------
    def _broadcast(self, rv: Rendezvous, step, fence, weights, nonce_base):
        records = sample_plan(step, self.n_records, self.batch, self.seed)
        for rank in rv.missing_ranks():
            self.pool.request(rank, step, fence, weights, records,
                              nonce=nonce_base + rank)

    def _collect_one(self) -> Contribution:
        try:
            return self.pool.resp_q.get(timeout=self.timeout)
        except Exception as exc:  # queue.Empty
            raise TimeoutError("timed out waiting for worker response: %s" % exc)

    def _offer(self, rv: Rendezvous, msg: Contribution, rejects: List[dict]):
        ok, payload = rv.offer(msg)
        if not ok:
            rejects.append(payload.__dict__)

    def run(self) -> dict:
        start_clock = time.perf_counter()
        pool = WorkerPool(self.world_size, self.dim, self.n_records,
                          self.batch, self.seed, self.start_method)
        self.pool = pool
        try:
            return self._run(start_clock)
        finally:
            pool.close()

    def _run(self, start_clock) -> dict:
        weights = initial_weights(self.dim, self.seed)
        rv = Rendezvous(self.world_size, self.dim)
        total_attempts = 0

        for step in range(self.steps):
            rv.open_step(step, fence=0)
            fence = 0
            attempts = 0
            rejects: List[dict] = []
            held_late: List[Contribution] = []  # out-of-order, delivered post-retry
            nonce_base = step * 10_000 + 1

            while not rv.is_complete():
                attempts += 1
                total_attempts += 1
                # Inject a real timeout before broadcasting: the targeted rank's
                # first-attempt reply will be dropped on arrival.
                dropped = {r for r in rv.missing_ranks()
                           if self.faults.take("timeout", step, r)}
                self._broadcast(rv, step, fence, weights, nonce_base)

                # Collect one response per still-missing rank.
                want = set(rv.missing_ranks())
                fresh: Dict[int, Contribution] = {}
                timed_out = False
                while want and not timed_out:
                    try:
                        msg = self._collect_one()
                    except TimeoutError:
                        # Collection window exhausted with a contributor still
                        # missing: stop this attempt and retry under a new fence.
                        timed_out = True
                        break
                    self.max_payload_bytes = max(
                        self.max_payload_bytes, wire_size(msg))
                    if not isinstance(msg, Contribution):
                        continue
                    if msg.rank in dropped:
                        # Simulated lost reply: discard it; the rank stays in
                        # ``want`` so the window times out like a real failure.
                        dropped.discard(msg.rank)
                        self.timed_out += 1
                        continue

                    # ---- wire-level fault injection (injected exactly once) -
                    if (msg.step == step and msg.rank in want
                            and self.faults.take("duplicate", step, msg.rank)):
                        # Timeout re-send: same logical contribution arrives
                        # twice with a fresh delivery nonce. The first counts;
                        # the second is rejected and changes nothing.
                        self._offer(rv, msg, rejects)
                        dup = Contribution(**{**msg.__dict__,
                                              "nonce": msg.nonce + 500_000})
                        self._offer(rv, dup, rejects)
                        want.discard(msg.rank)
                        continue

                    if (msg.step == step and msg.rank in want
                            and self.faults.take("stale", step, msg.rank)):
                        # A result from an older logical step/version is replayed
                        # against the open rendezvous. Both its step and its
                        # fence are obsolete, so the fence check rejects it
                        # before any state touch; the genuine current reply
                        # still counts.
                        old = Contribution(**{**msg.__dict__,
                                              "step": max(0, step - 1),
                                              "fence": max(0, fence - 1),
                                              "nonce": msg.nonce + 700_000})
                        self._offer(rv, old, rejects)
                        fresh[msg.rank] = msg
                        want.discard(msg.rank)
                        continue

                    if (msg.step == step and msg.rank in want
                            and self.faults.take("out_of_order", step, msg.rank)):
                        # This reply is delayed past the timeout; the step is
                        # retried under a higher fence and the late mail then
                        # arrives carrying the obsolete fence.
                        held_late.append(msg)
                        want.discard(msg.rank)
                        continue

                    if msg.rank in want:
                        fresh[msg.rank] = msg
                        want.discard(msg.rank)
                    else:
                        # Stray/retried mail for an already satisfied rank:
                        # let the fence/identity rules adjudicate it.
                        self._offer(rv, msg, rejects)

                for msg in fresh.values():
                    self._offer(rv, msg, rejects)

                if rv.is_complete():
                    break

                # Simulated timeout (a delayed/lost contributor): bump the fence
                # and re-dispatch only the missing ranks. Any reply that landed
                # just after the window, plus the held-back out-of-order mail,
                # is flushed and adjudicated by the new fence (-> stale reject).
                fence = rv.retry_step()
                nonce_base += 100
                for stray in self.pool.drain():
                    if isinstance(stray, Contribution):
                        self._offer(rv, stray, rejects)
                for late in held_late:
                    self._offer(rv, late, rejects)
                held_late = []

            noise = noise_vector(step, self.dim, self.seed)
            weights, entry = rv.commit(weights, noise, self.lr)
            self.trace.append(StepTrace(
                step=step, fence=fence, attempts=attempts,
                accepted_ranks=entry["ranks"], rejects=rejects, committed=True,
            ))

        return {
            "weights": weights,
            "elapsed_s": time.perf_counter() - start_clock,
            "ledger": list(rv.ledger),
            "journal": [r.__dict__ for r in rv.journal],
            "rejection_counts": rv.rejection_counts(),
            "trace": self.trace,
            "max_payload_bytes": self.max_payload_bytes,
            "total_attempts": total_attempts,
            "timed_out": self.timed_out,
        }
