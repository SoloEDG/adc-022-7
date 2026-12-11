"""In-process unit tests for the idempotent fenced rendezvous."""
import copy
import unittest

from rvtrain.messages import Contribution, Reject
from rvtrain.rendezvous import Rendezvous


def make_contrib(step=0, fence=0, rank=0, world_size=4, dim=40, nonce=1,
                 values=None):
    base = dim // world_size
    start, stop = rank * base, (rank + 1) * base
    if values is None:
        values = tuple(float(rank + 1) * (j + 1) for j in range(stop - start))
    return Contribution(step=step, fence=fence, rank=rank,
                        world_size=world_size, start=start, stop=stop,
                        values=values, count=8, nonce=nonce)


def substantive(rv):
    """State that a rejection must never change (audit journal is excluded:
    a rejection is itself an auditable event and is allowed to append to it)."""
    snap = rv.state_snapshot()
    return {k: v for k, v in snap.items() if k != "journal_len"}


class RendezvousTests(unittest.TestCase):
    def setUp(self):
        self.world = 4
        self.dim = 40
        self.rv = Rendezvous(self.world, self.dim)
        self.rv.open_step(step=0, fence=0)

    def test_happy_path_commits_full_quorum_only(self):
        for r in range(self.world):
            ok, _ = self.rv.offer(make_contrib(rank=r, nonce=10 + r))
            self.assertTrue(ok)
        self.assertTrue(self.rv.is_complete())
        weights = tuple(0.0 for _ in range(self.dim))
        noise = tuple(0.0 for _ in range(self.dim))
        new_w, entry = self.rv.commit(weights, noise, lr=0.1)
        self.assertEqual(len(entry["ranks"]), self.world)
        self.assertEqual(len(self.rv.ledger), 1)
        self.assertTrue(self.rv.state_snapshot()["committed"])

    def test_duplicate_same_payload_counted_once(self):
        msg = make_contrib(rank=1)
        ok1, p1 = self.rv.offer(msg)
        snap = self.rv.state_snapshot()
        ok2, p2 = self.rv.offer(copy.deepcopy(msg))  # re-delivery, new object
        self.assertTrue(ok1 and ok2)
        self.assertIs(p1, p2)  # idempotent: returns the stored contribution
        self.assertEqual(self.rv.state_snapshot(), snap)  # nothing changed
        self.assertEqual(self.rv.journal, [])
        self.assertEqual(sorted(self.rv.state_snapshot()["accepted_ranks"]), [1])

    def test_duplicate_conflicting_payload_rejected(self):
        ok1, _ = self.rv.offer(make_contrib(rank=2, values=tuple([1.0] * 10)))
        before = substantive(self.rv)
        ok2, rec = self.rv.offer(make_contrib(rank=2, values=tuple([9.0] * 10),
                                               nonce=999))
        self.assertTrue(ok1)
        self.assertFalse(ok2)
        self.assertEqual(rec.reason, Reject.DUPLICATE_RANK)
        # Rejection leaves accepted set/ledger exactly as before.
        self.assertEqual(substantive(self.rv), before)
        self.assertEqual(len(self.rv.ledger), 0)

    def test_stale_fence_rejected_after_retry(self):
        ok, _ = self.rv.offer(make_contrib(rank=0, fence=0))
        self.assertTrue(ok)
        self.rv.retry_step()  # fence 0 -> 1; old contributions now stale
        before = substantive(self.rv)
        ok, rec = self.rv.offer(make_contrib(rank=1, fence=0))
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.STALE_FENCE)
        self.assertEqual(substantive(self.rv), before)
        # Current-fence delivery is accepted.
        ok, _ = self.rv.offer(make_contrib(rank=1, fence=1))
        self.assertTrue(ok)

    def test_future_and_wrong_step_rejected(self):
        ok, rec = self.rv.offer(make_contrib(rank=0, fence=5))
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.FUTURE_FENCE)
        ok, rec = self.rv.offer(make_contrib(step=9, fence=0, rank=0))
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.WRONG_STEP)
        self.assertEqual(self.rv.state_snapshot()["accepted_ranks"], ())

    def test_unknown_rank_bad_shard_bad_length_non_finite(self):
        ok, rec = self.rv.offer(make_contrib(rank=4))
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.UNKNOWN_RANK)

        m = make_contrib(rank=0)
        bad = Contribution(**{**m.__dict__, "start": 3, "stop": 13})
        ok, rec = self.rv.offer(bad)
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.BAD_SHARD)

        bad = Contribution(**{**m.__dict__, "values": tuple([1.0] * 9)})
        ok, rec = self.rv.offer(bad)
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.BAD_LENGTH)

        bad = Contribution(**{**m.__dict__,
                              "values": tuple([float("nan")] + [1.0] * 9)})
        ok, rec = self.rv.offer(bad)
        self.assertFalse(ok)
        self.assertEqual(rec.reason, Reject.NON_FINITE)
        self.assertEqual(self.rv.state_snapshot()["accepted_ranks"], ())

    def test_incomplete_rendezvous_cannot_commit(self):
        self.rv.offer(make_contrib(rank=0))
        self.rv.offer(make_contrib(rank=1))
        with self.assertRaises(RuntimeError):
            self.rv.commit(tuple([0.0] * self.dim),
                           tuple([0.0] * self.dim), 0.1)
        # Failed commit attempt leaves no ledger trace.
        self.assertEqual(self.rv.ledger, [])
        self.assertFalse(self.rv.state_snapshot()["committed"])

    def test_every_rejection_leaves_ledger_and_commit_state_untouched(self):
        # Drive every rejection path and assert substantive state is identical
        # immediately before and after each rejected offer.
        self.rv.offer(make_contrib(rank=0, fence=0))  # one accepted rank
        bad_messages = [
            make_contrib(rank=0, nonce=42),                        # duplicate
            make_contrib(rank=1, fence=9),                         # future fence
            make_contrib(step=5, rank=1, fence=0),                 # wrong step
            make_contrib(rank=9, fence=0),                         # unknown rank
        ]
        shard_bad = make_contrib(rank=1, fence=0)
        bad_messages.append(Contribution(**{**shard_bad.__dict__, "start": 0}))
        for msg in bad_messages:
            before = substantive(self.rv)
            ok, rec = self.rv.offer(msg)
            self.assertFalse(ok)
            self.assertIsInstance(rec, type(self.rv.journal[-1]))
            self.assertEqual(substantive(self.rv), before)
            self.assertEqual(len(self.rv.ledger), 0)
            self.assertFalse(self.rv.state_snapshot()["committed"])
        # The one legitimately accepted contribution is still the only state.
        self.assertEqual(self.rv.state_snapshot()["accepted_ranks"], (0,))

    def test_retry_then_full_quorum_commits_once(self):        # Attempt 0 gets two ranks then times out.
        self.rv.offer(make_contrib(rank=0, fence=0))
        self.rv.offer(make_contrib(rank=1, fence=0))
        self.rv.retry_step()
        # All four ranks answer under fence 1.
        for r in range(self.world):
            ok, _ = self.rv.offer(make_contrib(rank=r, fence=1, nonce=20 + r))
            self.assertTrue(ok)
        weights = tuple(0.0 for _ in range(self.dim))
        _, entry = self.rv.commit(weights, tuple([0.0] * self.dim), 0.1)
        self.assertEqual(entry["fence"], 1)
        self.assertEqual(len(self.rv.ledger), 1)
        counts = self.rv.rejection_counts()
        self.assertEqual(sum(counts.values()), 0)  # nothing replayed here


if __name__ == "__main__":
    unittest.main()
