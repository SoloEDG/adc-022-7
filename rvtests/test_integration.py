"""Real multi-process integration tests with wire fault injection."""
import unittest

from rvtrain.driver import Driver, FaultPlan
from rvtrain.messages import Reject
from rvtrain.model import reference_run


def max_abs_diff(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


WORKERS, DIM, STEPS = 4, 8192, 8
LIMIT_DIFF = 1e-12
LIMIT_PAYLOAD = 1 << 20       # 1 MiB
LIMIT_WALL = 2.5              # seconds, including process startup


class FaultInjectionTests(unittest.TestCase):
    def _fault_plan(self):
        # Exactly the required mix: 3 duplicates, 2 out-of-order, 1 stale.
        return FaultPlan(
            duplicates=[(1, 0), (3, 2), (6, 1)],
            out_of_order=[(2, 1), (5, 3)],
            stale=[(4, 2)],
        )

    def test_end_to_end_matches_single_process_within_tolerance(self):
        drv = Driver(WORKERS, DIM, STEPS, faults=self._fault_plan())
        result = drv.run()
        ref = reference_run(STEPS, DIM, WORKERS, batch=64, lr=0.1)
        diff = max_abs_diff(result["weights"], ref)
        self.assertLessEqual(diff, LIMIT_DIFF,
                             "distributed update diverged: %.3e" % diff)

    def test_exact_fault_counts_and_rejection_reasons(self):
        drv = Driver(WORKERS, DIM, STEPS, faults=self._fault_plan())
        result = drv.run()
        counts = result["rejection_counts"]
        # 3 timeout re-sends deduped as duplicate_rank.
        self.assertEqual(counts.get(Reject.DUPLICATE_RANK, 0), 3)
        # 2 late out-of-order mails hit the bumped fence; the replayed old
        # version carries an obsolete step -> wrong_step. All three are stale
        # and none of them mutates any state.
        self.assertEqual(counts.get(Reject.STALE_FENCE, 0), 2)
        self.assertEqual(counts.get(Reject.WRONG_STEP, 0), 1)
        self.assertEqual(sum(counts.values()), 6)
        # No malformed/structural messages in this scenario - every rejection
        # is an identity/fence decision, never a corrupt payload.
        for bad in (Reject.BAD_SHARD, Reject.BAD_LENGTH, Reject.NON_FINITE,
                    Reject.UNKNOWN_RANK, Reject.FUTURE_FENCE):
            self.assertNotIn(bad, counts)

    def test_rejects_do_not_change_ledger_or_committed_state(self):
        drv = Driver(WORKERS, DIM, STEPS, faults=self._fault_plan())
        result = drv.run()
        # Exactly one ledger entry per logical step, every step committed once.
        self.assertEqual(len(result["ledger"]), STEPS)
        self.assertEqual([e["step"] for e in result["ledger"]],
                         list(range(STEPS)))
        for t in result["trace"]:
            self.assertTrue(t.committed)
            # Every rank appears exactly once in the committed quorum.
            self.assertEqual(tuple(t.accepted_ranks), tuple(range(WORKERS)))
        # The 2 out-of-order steps needed a second attempt (fence bump).
        retried = {t.step for t in result["trace"] if t.attempts == 2}
        self.assertEqual(retried, {2, 5})
        clean = {t.step for t in result["trace"] if t.attempts == 1}
        self.assertEqual(clean, {0, 1, 3, 4, 6, 7})

    def test_retry_is_equivalent_to_single_submission(self):
        # Same run without any faults must produce bit-identical weights.
        faulty = Driver(WORKERS, DIM, STEPS, faults=self._fault_plan()).run()
        clean = Driver(WORKERS, DIM, STEPS, faults=FaultPlan()).run()
        self.assertEqual(faulty["weights"], clean["weights"])
        self.assertEqual(max_abs_diff(faulty["weights"], clean["weights"]), 0.0)
        self.assertEqual(clean["rejection_counts"], {})

    def test_payload_budget_and_wall_clock(self):
        drv = Driver(WORKERS, DIM, STEPS, faults=self._fault_plan())
        result = drv.run()
        self.assertLessEqual(result["max_payload_bytes"], LIMIT_PAYLOAD,
                             "per-step contribution exceeds 1 MiB")
        self.assertLessEqual(result["elapsed_s"], LIMIT_WALL,
                             "wall clock %.3fs exceeds budget" % result["elapsed_s"])

    def test_real_timeout_retry_matches_reference(self):
        # A genuinely lost first-attempt reply: collection window expires, the
        # fence is bumped, only the missing rank is re-requested, and the late
        # old-fence reply is rejected. Final weights must still equal the
        # single-process reference to the full tolerance.
        faults = FaultPlan(timeouts=[(3, 1)])
        drv = Driver(WORKERS, DIM, STEPS, faults=faults, timeout=0.3)
        result = drv.run()
        ref = reference_run(STEPS, DIM, WORKERS, batch=64, lr=0.1)
        self.assertLessEqual(max_abs_diff(result["weights"], ref), LIMIT_DIFF)
        self.assertEqual(result["timed_out"], 1)
        self.assertEqual(result["trace"][3].attempts, 2)
        self.assertEqual(result["trace"][3].fence, 1)
        # The retried step still committed a full quorum exactly once.
        self.assertEqual(result["ledger"][3]["ranks"], tuple(range(WORKERS)))
        self.assertEqual(len(result["ledger"]), STEPS)


if __name__ == "__main__":
    unittest.main()
