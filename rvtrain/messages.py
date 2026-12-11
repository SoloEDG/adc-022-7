"""Immutable wire messages and rejection reason codes.

Every contribution that crosses a process boundary carries the full identity
needed to make a rendezvous *idempotent* and *fenced*:

* ``step``  - logical training step the contribution belongs to;
* ``fence`` - monotonically increasing attempt/epoch token for that step.
              A retry after a timeout bumps the fence, so every message
              produced by an earlier attempt is recognisably stale;
* ``rank``  - the unique contributor identity inside the step;
* ``nonce`` - unique per-delivery id; the same payload re-sent after a
              timeout gets a fresh nonce but keeps the same (step, fence,
              rank), which is what lets the aggregator dedupe it;
* ``start``/``stop`` - the parameter shard covered by ``values``;
* ``values`` - float64 partial contribution (a contiguous parameter shard);
* ``count``  - number of local samples represented (metadata only).

Messages are plain, picklable, immutable dataclasses - no third-party types -
so the same code runs over ``multiprocessing`` pipes/queues or in-process.
"""
from dataclasses import dataclass


class Reject:
    """Machine-readable rejection reason codes (stable API)."""

    WRONG_STEP = "wrong_step"          # step is not the open rendezvous
    STALE_FENCE = "stale_fence"        # older attempt token for the step
    FUTURE_FENCE = "future_fence"      # never-issued attempt token
    UNKNOWN_RANK = "unknown_rank"      # rank outside [0, world_size)
    DUPLICATE_RANK = "duplicate_rank"  # (step, fence, rank) already counted
    BAD_SHARD = "bad_shard"            # start/stop do not match rank layout
    BAD_LENGTH = "bad_length"          # payload length disagrees with shard
    NON_FINITE = "non_finite"          # NaN/Inf payload


@dataclass(frozen=True)
class Request:
    """Coordinator -> worker: compute one (step, fence) attempt."""

    kind: str = "request"
    step: int = 0
    fence: int = 0
    rank: int = 0
    world_size: int = 0
    weights: tuple = ()
    records: tuple = ()
    nonce: int = 0


@dataclass(frozen=True)
class Contribution:
    """Worker -> coordinator: one sharded, fenced partial result."""

    kind: str = "contribution"
    step: int = 0
    fence: int = 0
    rank: int = 0
    world_size: int = 0
    start: int = 0
    stop: int = 0
    values: tuple = ()
    count: int = 0
    nonce: int = 0


@dataclass(frozen=True)
class Rejected:
    """Coordinator audit record for a message that never touched the ledger."""

    kind: str = "rejected"
    reason: str = ""
    step: int = 0
    fence: int = 0
    rank: int = 0
    nonce: int = 0
    detail: str = ""
