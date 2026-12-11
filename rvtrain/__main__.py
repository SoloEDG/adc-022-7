"""Command line entry: run the fault-injected multi-process training.

Example:
    python3 -m rvtrain --workers 4 --dim 8192 --steps 8
"""
import argparse
import json

from .driver import Driver, FaultPlan
from .model import reference_run


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Idempotent fenced rendezvous demo")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dim", type=int, default=8192)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--start-method", default="spawn",
                    choices=["spawn", "fork"])
    args = ap.parse_args(argv)

    # Required injection: 3 duplicates, 2 out-of-order, 1 stale version.
    faults = FaultPlan(
        duplicates=[(1, 0), (3, 2), (6, 1)],
        out_of_order=[(2, 1), (5, 3)],
        stale=[(4, 2)],
    )

    drv = Driver(args.workers, args.dim, args.steps, batch=args.batch,
                 lr=args.lr, seed=args.seed, start_method=args.start_method,
                 faults=faults)
    result = drv.run()
    ref = reference_run(args.steps, args.dim, args.workers, args.batch,
                        args.lr, seed=args.seed)
    diff = max_abs_diff(result["weights"], ref)

    report = {
        "workers": args.workers,
        "dim": args.dim,
        "steps": args.steps,
        "wall_clock_s": round(result["elapsed_s"], 4),
        "max_abs_diff_vs_single_process": diff,
        "rejection_counts": result["rejection_counts"],
        "committed_steps": len(result["ledger"]),
        "max_payload_bytes": result["max_payload_bytes"],
        "max_payload_mib": round(result["max_payload_bytes"] / (1 << 20), 4),
        "total_attempts": result["total_attempts"],
        "per_step": [
            {"step": t.step, "fence": t.fence, "attempts": t.attempts,
             "ranks": list(t.accepted_ranks), "rejects": len(t.rejects)}
            for t in result["trace"]
        ],
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if diff <= 1e-12 else 1


if __name__ == "__main__":
    raise SystemExit(main())
