"""Real worker processes.

A worker owns no authoritative state: on every request it derives the same
deterministic dataset/sample plan, computes its parameter shard of the
gradient for its record shard, and replies with a fenced
:class:`Contribution`.  Because the math is a pure function of
``(step, weights, records)``, retrying after a timeout yields byte-identical
values - the property that makes retries idempotent end to end.
"""
import multiprocessing

from .messages import Contribution, Request
from .model import (
    initial_weights,
    local_gradient,
    make_dataset,
    sample_plan,
    shard_bounds,
)

_SHUTDOWN = "shutdown"


def worker_loop(rank, world_size, dim, n_records, batch, seed, req_q, resp_q):
    """Entry point run inside a spawned/forked process."""
    xs, ys = make_dataset(n_records, dim, seed)
    while True:
        msg = req_q.get()
        if msg == _SHUTDOWN:
            return
        if not isinstance(msg, Request):
            continue
        start, stop = shard_bounds(dim, world_size, rank)
        records = sample_plan(msg.step, n_records, batch, seed)
        local = tuple(records[i] for i in range(rank, len(records), world_size))
        values, count = local_gradient(msg.weights, local, start, stop, xs, ys)
        resp_q.put(
            Contribution(
                step=msg.step,
                fence=msg.fence,
                rank=rank,
                world_size=world_size,
                start=start,
                stop=stop,
                values=values,
                count=count,
                nonce=msg.nonce,
            )
        )


class WorkerPool:
    """Spawns ``world_size`` long-lived workers and owns their queues."""

    def __init__(self, world_size, dim, n_records, batch, seed, start_method="spawn"):
        self.world_size = world_size
        self.dim = dim
        self.ctx = multiprocessing.get_context(start_method)
        self.resp_q = self.ctx.Queue()
        self.req_qs = []
        self.procs = []
        for rank in range(world_size):
            q = self.ctx.Queue()
            p = self.ctx.Process(
                target=worker_loop,
                args=(rank, world_size, dim, n_records, batch, seed, q, self.resp_q),
                daemon=True,
            )
            p.start()
            self.req_qs.append(q)
            self.procs.append(p)

    def request(self, rank, step, fence, weights, records, nonce):
        self.req_qs[rank].put(
            Request(step=step, fence=fence, rank=rank,
                    world_size=self.world_size, weights=tuple(weights),
                    records=tuple(records), nonce=nonce)
        )

    def drain(self, grace=0.05):
        """Flush responses already in flight (e.g. a reply that landed just
        after a timeout). They are returned so the fence can adjudicate them
        instead of letting them contaminate a later attempt's collection."""
        out = []
        while True:
            try:
                out.append(self.resp_q.get(timeout=grace if not out else 0.01))
            except Exception:  # queue.Empty
                break
        return out

    def close(self):
        for q in self.req_qs:
            try:
                q.put(_SHUTDOWN)
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
                p.join(timeout=1.0)
