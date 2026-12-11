"""Deterministic float64 model math - standard library only.

The same functions are used by the worker processes and by the single-process
reference, so "what is computed" is identical on both paths; only *where* the
shards are summed differs.

Arithmetic ordering is part of the contract: for parameter coordinate ``j``
owned by rank ``r`` the gradient is the sum over rank ``r``'s samples in
record order.  The reference reproduces exactly that per-rank order, which is
why the distributed result can match the reference to zero ULP (the test
still enforces the required 1e-12 ceiling rather than relying on equality).
"""
import math


# --------------------------------------------------------------------------
# Deterministic pseudo-randomness (no numpy, stable across processes/runs)
# --------------------------------------------------------------------------
def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def _unit_float(key: int) -> float:
    """A deterministic float in (-1, 1) for an integer key."""
    return (_splitmix64(key) / float(1 << 63)) - 1.0


def make_dataset(n: int, dim: int, seed: int = 7):
    """``n`` synthetic (x, y) pairs generated from a fixed teacher model."""
    teacher = [0.5 * _unit_float(seed * 1_000_003 + j) for j in range(dim)]
    xs, ys = [], []
    for i in range(n):
        x = tuple(_unit_float(seed * 7919 + i * dim + j) for j in range(dim))
        y = math.fsum(teacher[j] * x[j] for j in range(dim))
        xs.append(x)
        ys.append(y)
    return xs, ys


def initial_weights(dim: int, seed: int = 7) -> tuple:
    return tuple(0.01 * _unit_float(seed * 131 + j) for j in range(dim))


def sample_plan(step: int, n: int, batch: int, seed: int = 7) -> tuple:
    """Deterministic shuffled batch: a permutation of record ids per step."""
    order = list(range(n))
    # Fisher-Yates with an addressed PRNG so every process derives the plan.
    for k in range(n - 1, 0, -1):
        r = _splitmix64(seed * 101 + step * 1_000_003 + k) % (k + 1)
        order[k], order[r] = order[r], order[k]
    return tuple(order[: min(batch, n)])


# --------------------------------------------------------------------------
# Gradients
# --------------------------------------------------------------------------
def local_gradient(weights, records, start, stop, xs, ys):
    """Clipping-free per-sample gradient sum for one parameter shard.

    Returns ``(values, count)`` where ``values`` has length ``stop - start``.
    Samples are accumulated in ``records`` order, each sample's coordinates
    in increasing parameter order - the canonical summation order.
    """
    width = stop - start
    acc = [0.0] * width
    for rec in records:
        x = xs[rec]
        # residual needs the full dot product even though we only return a shard
        err = math.fsum(weights[j] * x[j] for j in range(len(weights))) - ys[rec]
        for j in range(width):
            acc[j] += err * x[start + j]
    return tuple(acc), len(records)


def noise_vector(step: int, dim: int, seed: int = 7, scale: float = 1e-4) -> tuple:
    """Addressed Gaussian-ish noise: same (step, index) always maps same value."""
    return tuple(
        scale * math.sin(seed * 3.1 + step * 12.9898 + j * 78.233)
        for j in range(dim)
    )


def sgd_update(weights, gradient, noise, lr: float) -> tuple:
    return tuple(w - lr * (g + z) for w, g, z in zip(weights, gradient, noise))


# --------------------------------------------------------------------------
# Single-process reference: identical arithmetic, no IPC
# --------------------------------------------------------------------------
def shard_bounds(dim: int, world_size: int, rank: int):
    base, rem = divmod(dim, world_size)
    start = rank * base + min(rank, rem)
    stop = start + base + (1 if rank < rem else 0)
    return start, stop


def reference_run(steps, dim, world_size, batch, lr, seed=7, n_records=128):
    """Run the whole training loop in one process and return final weights."""
    xs, ys = make_dataset(n_records, dim, seed)
    weights = initial_weights(dim, seed)
    for step in range(steps):
        records = sample_plan(step, n_records, batch, seed)
        pieces = [None] * world_size
        for rank in range(world_size):
            start, stop = shard_bounds(dim, world_size, rank)
            local = tuple(records[i] for i in range(rank, len(records), world_size))
            values, _ = local_gradient(weights, local, start, stop, xs, ys)
            pieces[rank] = values
        gradient = tuple(v for piece in pieces for v in piece)
        noise = noise_vector(step, dim, seed)
        weights = sgd_update(weights, gradient, noise, lr)
    return weights
