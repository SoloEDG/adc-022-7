"""Idempotent, fenced rendezvous for one logical training step.

Threat model this module answers (the failure described in the task):
workers may time out and re-send, messages may arrive late or out of order,
and an old attempt's results may be replayed.  A naive "sum everything that
arrives" merge would count such deliveries more than once and make the
distributed update diverge from the single-process one.

Guarantees:

* **Identity** - every accepted contribution is keyed by
  ``(step, fence, rank)`` and a rank can be counted at most once per fence.
* **Fence (epoch token)** - each retry bumps the step's fence.  Messages
  carrying an older fence are rejected as ``stale_fence`` before any state is
  touched; unknown/newer fences are rejected too.
* **Idempotence** - re-delivering the same accepted contribution (a timeout
  retry that actually arrived twice) returns the same result and changes
  nothing the second time.
* **No half commits** - a step commits only when *every* rank of the current
  fence is present and every shard validates.  Partial/incomplete attempts
  leave the committed state and the ledger untouched.
* **Auditability** - every rejection is appended to an append-only journal
  with a reason code, so a bad rendezvous points at the exact delivery.
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .messages import Contribution, Reject, Rejected
from .model import shard_bounds


def _all_finite(values) -> bool:
    return all(isinstance(v, float) and math.isfinite(v) for v in values)


@dataclass
class StepState:
    """Bookkeeping for the single open rendezvous."""

    step: int
    fence: int
    world_size: int
    dim: int
    accepted: Dict[int, Contribution] = field(default_factory=dict)
    nonces: Dict[int, int] = field(default_factory=dict)
    committed: bool = False
    merged: Optional[Tuple[float, ...]] = None


class Rendezvous:
    """State machine that turns sharded contributions into one committed step."""

    def __init__(self, world_size: int, dim: int):
        if world_size < 1:
            raise ValueError("world_size must be >= 1")
        if dim < world_size:
            raise ValueError("dim must be >= world_size")
        self.world_size = int(world_size)
        self.dim = int(dim)
        self._open: Optional[StepState] = None
        self.journal: List[Rejected] = []
        # Ledger: one entry per *committed* step, in commit order.
        self.ledger: List[dict] = []
        self.committed_steps: Dict[int, dict] = {}

    # ------------------------------------------------------------------
    def open_step(self, step: int, fence: int = 0) -> None:
        """Open a rendezvous for logical ``step`` under attempt token ``fence``."""
        if self._open is not None and not self._open.committed:
            raise RuntimeError(
                "step %d is still open; retry it instead of opening another"
                % self._open.step
            )
        self._open = StepState(step=int(step), fence=int(fence),
                               world_size=self.world_size, dim=self.dim)

    def retry_step(self, new_fence: Optional[int] = None) -> int:
        """Re-arm the current step with a strictly higher fence.

        All contributions from previous attempts are now stale and will be
        rejected; nothing from them has been committed.
        """
        if self._open is None or self._open.committed:
            raise RuntimeError("no open step to retry")
        fence = self._open.fence + 1 if new_fence is None else int(new_fence)
        if fence <= self._open.fence:
            raise ValueError("retry fence must be strictly higher")
        old = self._open
        self._open = StepState(step=old.step, fence=fence,
                               world_size=old.world_size, dim=old.dim)
        return fence

    # ------------------------------------------------------------------
    def _reject(self, msg: Contribution, reason: str, detail: str) -> Rejected:
        rec = Rejected(reason=reason, step=msg.step, fence=msg.fence,
                       rank=msg.rank, nonce=msg.nonce, detail=detail)
        self.journal.append(rec)
        return rec

    def offer(self, msg: Contribution):
        """Process one incoming contribution.

        Returns ``(accepted_bool, payload)``.  On acceptance payload is the
        :class:`Contribution`; on rejection it is a :class:`Rejected` audit
        record.  A rejection never mutates the accepted set, the ledger or the
        committed state.
        """
        if not isinstance(msg, Contribution):
            raise TypeError("offer expects a Contribution")
        st = self._open
        if st is None:
            return False, self._reject(msg, Reject.WRONG_STEP, "no open rendezvous")
        if msg.step != st.step:
            return False, self._reject(msg, Reject.WRONG_STEP,
                                       "open step is %d" % st.step)
        if msg.fence < st.fence:
            return False, self._reject(msg, Reject.STALE_FENCE,
                                       "fence %d < current %d" % (msg.fence, st.fence))
        if msg.fence > st.fence:
            return False, self._reject(msg, Reject.FUTURE_FENCE,
                                       "fence %d > current %d" % (msg.fence, st.fence))
        if not (0 <= msg.rank < self.world_size) or msg.rank >= st.world_size:
            return False, self._reject(msg, Reject.UNKNOWN_RANK,
                                       "rank %d not in [0,%d)" % (msg.rank, self.world_size))
        if msg.rank in st.accepted:
            # Two distinct idempotence cases:
            #  * byte-identical retransmission (same nonce and payload) is a
            #    silent no-op success - the wire simply delivered it twice;
            #  * a new delivery/nonce for an already counted rank is a
            #    duplicate contribution and is rejected + audited, so a double
            #    count can never reach the ledger.
            prev = st.accepted[msg.rank]
            if msg.nonce == prev.nonce and (
                prev.start, prev.stop, prev.values, prev.count
            ) == (msg.start, msg.stop, msg.values, msg.count):
                return True, prev
            return False, self._reject(msg, Reject.DUPLICATE_RANK,
                                       "rank %d already counted under this fence"
                                       % msg.rank)
        start, stop = shard_bounds(self.dim, self.world_size, msg.rank)
        if (msg.start, msg.stop) != (start, stop):
            return False, self._reject(msg, Reject.BAD_SHARD,
                                       "expected shard (%d,%d) got (%d,%d)"
                                       % (start, stop, msg.start, msg.stop))
        if len(msg.values) != (stop - start):
            return False, self._reject(msg, Reject.BAD_LENGTH,
                                       "expected %d values got %d"
                                       % (stop - start, len(msg.values)))
        if not _all_finite(msg.values):
            return False, self._reject(msg, Reject.NON_FINITE, "NaN/Inf in payload")
        # First valid delivery for this (step, fence, rank): count it once.
        st.accepted[msg.rank] = msg
        st.nonces[msg.rank] = msg.nonce
        return True, msg

    # ------------------------------------------------------------------
    def is_complete(self) -> bool:
        st = self._open
        return st is not None and len(st.accepted) == self.world_size

    def missing_ranks(self) -> Tuple[int, ...]:
        st = self._open
        if st is None:
            return tuple(range(self.world_size))
        return tuple(r for r in range(self.world_size) if r not in st.accepted)

    def commit(self, weights, noise, lr: float):
        """Commit only when the full current-fence quorum is present.

        Returns ``(new_weights, entry)`` or raises ``RuntimeError`` for an
        incomplete rendezvous (a half-finished attempt is simply not committed).
        """
        st = self._open
        if st is None:
            raise RuntimeError("no open step to commit")
        if st.committed:
            raise RuntimeError("step %d already committed" % st.step)
        missing = self.missing_ranks()
        if missing:
            raise RuntimeError("incomplete rendezvous, missing ranks %s" % (missing,))
        # Reassemble in rank order; each coordinate is owned by exactly one
        # rank, so no cross-process float summation order is involved here.
        merged = [0.0] * self.dim
        total_count = 0
        for rank in range(self.world_size):
            c = st.accepted[rank]
            merged[c.start:c.stop] = c.values
            total_count += c.count
        merged = tuple(merged)
        new_weights = tuple(
            w - lr * (g + z) for w, g, z in zip(weights, merged, noise)
        )
        st.merged = merged
        st.committed = True
        entry = {
            "step": st.step,
            "fence": st.fence,
            "ranks": tuple(sorted(st.accepted)),
            "nonces": dict(st.nonces),
            "sample_count": total_count,
            "shards": [(c.start, c.stop) for c in
                       (st.accepted[r] for r in sorted(st.accepted))],
        }
        self.ledger.append(entry)
        self.committed_steps[st.step] = entry
        return new_weights, entry

    # ------------------------------------------------------------------
    def rejection_counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for rec in self.journal:
            out[rec.reason] = out.get(rec.reason, 0) + 1
        return out

    def state_snapshot(self) -> dict:
        """Inspectable view used by tests to prove rejects change nothing."""
        st = self._open
        return {
            "open_step": None if st is None else st.step,
            "fence": None if st is None else st.fence,
            "accepted_ranks": () if st is None else tuple(sorted(st.accepted)),
            "committed": False if st is None else st.committed,
            "ledger_len": len(self.ledger),
            "journal_len": len(self.journal),
        }
