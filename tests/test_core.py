"""Core invariant tests for the commute console (stdlib unittest).

Run from /workspace:  python3 -m unittest discover -s tests -v
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from commute_console import model, data
from commute_console.data import BatchSpec, partition_range, generate_example, generate_stress_bin, read_bin_records
from commute_console.ledger import BatchLedger, OpenBatch, SealedBatchError, LedgerViolation
from commute_console.seats import Receipt, SeatPool
from commute_console.trainer import run_seat_step_records
from commute_console.checkpoint import open_batch_from_dict


def make_trips(n, seed=1):
    import random
    rng = random.Random(seed)
    return [(i, f"T-{i:05d}", rng.randrange(32), rng.randrange(32),
             rng.choice([7, 8, 12, 18, 20]), rng.randrange(2)) for i in range(n)]


def synth_receipt(rid, step, a, b, grad=None):
    return Receipt(rid, step, seat=0, generation="t", shard_id=rid,
                   start=a, end=b, n=b - a,
                   grad=grad or [0.0] * model.D)


class TestPartition(unittest.TestCase):
    def test_ranges_cover_exactly(self):
        for width in range(1, 50):
            for seats in range(1, min(6, width) + 1):
                ranges = partition_range(100, 100 + width, seats)
                self.assertEqual(ranges[0][0], 100)
                self.assertEqual(ranges[-1][1], 100 + width)
                for (a, b), (c, d) in zip(ranges, ranges[1:]):
                    self.assertEqual(b, c)
                    self.assertTrue(b > a)
                self.assertEqual(sum(b - a for a, b in ranges), width)


class TestLedger(unittest.TestCase):
    def setUp(self):
        self.plan = [BatchSpec(step=1, start=0, end=10, trip_ids=tuple(f"T{i}" for i in range(10)))]
        self.ledger = BatchLedger(self.plan, [0.0] * model.D)

    def test_commit_requires_full_coverage(self):
        r = synth_receipt("r1", 1, 0, 6)
        with self.assertRaises(LedgerViolation):
            self.ledger.commit(1, [0.0] * model.D, [r])

    def test_overlap_rejected(self):
        r1 = synth_receipt("r1", 1, 0, 6)
        r2 = synth_receipt("r2", 1, 5, 10)
        with self.assertRaises(LedgerViolation):
            self.ledger.merge_receipts(1, [r1, r2])

    def test_duplicate_receipt_id_rejected(self):
        r1 = synth_receipt("r1", 1, 0, 5)
        r2 = synth_receipt("r1", 1, 5, 10)
        with self.assertRaises(LedgerViolation):
            self.ledger.merge_receipts(1, [r1, r2])

    def test_sealed_step_cannot_advance_again(self):
        receipts = [synth_receipt("r1", 1, 0, 5), synth_receipt("r2", 1, 5, 10)]
        grad = [0.1 * (i + 1) for i in range(model.D)]
        rec = self.ledger.commit(1, grad, receipts)
        self.assertEqual(self.ledger.map_version, 1)
        w_after = list(self.ledger.w)
        with self.assertRaises(SealedBatchError):
            self.ledger.commit(1, grad, receipts)
        self.assertEqual(self.ledger.w, w_after)
        self.assertEqual(self.ledger.map_version, rec.map_version)
        audit = self.ledger.audit()
        self.assertTrue(audit["ok"], audit["problems"])
        self.assertEqual(audit["trips_consumed"], 10)

    def test_cross_step_no_replay(self):
        plan = [BatchSpec(step=1, start=0, end=4), BatchSpec(step=2, start=4, end=8)]
        led = BatchLedger(plan, [0.0] * model.D)
        led.commit(1, [0.0] * model.D, [synth_receipt("a", 1, 0, 4)])
        led.commit(2, [0.0] * model.D, [synth_receipt("b", 2, 4, 8)])
        audit = led.audit()
        self.assertTrue(audit["ok"], audit["problems"])
        self.assertEqual(audit["unique_trip_indices"], 8)


class TestOpenBatch(unittest.TestCase):
    def test_late_receipt_and_duplicate_delivery(self):
        ob = OpenBatch(step=9, start=1024, end=1152)
        staged = synth_receipt("old0", 9, 1024, 1056)
        staged2 = synth_receipt("old1", 9, 1056, 1088)
        late = synth_receipt("old2", 9, 1088, 1120)
        self.assertTrue(ob.add_receipt(staged))
        self.assertTrue(ob.add_receipt(staged2))
        self.assertTrue(ob.add_receipt(late))
        # Same delayed receipt delivered again must be ignored, not double count.
        self.assertFalse(ob.add_receipt(late))
        self.assertFalse(ob.is_complete())
        self.assertEqual(ob.missing_ranges(), [(1120, 1152)])
        fresh = synth_receipt("new0", 9, 1120, 1152)
        self.assertTrue(ob.add_receipt(fresh))
        self.assertTrue(ob.is_complete())
        # Overlap with a staged range is impossible.
        overlap = synth_receipt("bad", 9, 1140, 1160)
        with self.assertRaises(LedgerViolation):
            ob.add_receipt(overlap)


class TestHalfCheckpointContract(unittest.TestCase):
    """The persisted half-batch must keep late receipts injectable."""

    def test_example_half_late_receipt_first_injection_accepted(self):
        from commute_console import scenarios
        scenarios.build_example_base()
        ckpt = scenarios.build_half_checkpoint()
        ob, late, remaining = open_batch_from_dict(ckpt["open"])
        self.assertEqual(len(late), 1)
        late_r = late[0]
        # The delayed receipt is pending in late_receipts, not pre-seen.
        self.assertNotIn(late_r.receipt_id, ob.seen_receipt_ids)
        self.assertEqual(remaining, [(1120, 1152)])
        self.assertTrue(ob.add_receipt(late_r))
        self.assertFalse(ob.add_receipt(late_r))  # redelivery idempotent
        self.assertEqual(ob.missing_ranges(), [(1120, 1152)])
        self.assertIn((1088, 1120), ob.covered)

    def test_stress_half_late_receipt_contract(self):
        from commute_console import scenarios
        ckpt = scenarios.build_stress_half_checkpoint()
        ob, late, remaining = open_batch_from_dict(ckpt["open"])
        self.assertEqual(len(late), 1)
        self.assertEqual(remaining, [(15000, 20000)])
        self.assertNotIn(late[0].receipt_id, ob.seen_receipt_ids)
        self.assertTrue(ob.add_receipt(late[0]))
        self.assertFalse(ob.add_receipt(late[0]))
        self.assertEqual(ob.missing_ranges(), [(15000, 20000)])


class TestDistributedEquivalence(unittest.TestCase):
    def test_seat_partitions_match_centralized(self):
        trips = make_trips(128)
        plan = [BatchSpec(step=1, start=0, end=128, trip_ids=tuple(t[1] for t in trips))]
        w0 = [0.01 * (i - 3) for i in range(model.D)]

        # Centralized canonical accumulation.
        spec = plan[0]
        records = [(t[0], t[2], t[4], t[5]) for t in trips]
        g_ref = model.accumulate_gradient(list(w0), records)
        w_ref = model.sgd_step(list(w0), g_ref, spec.size)
        p_ref = model.predictions(w_ref)

        for seats in (2, 3, 4):
            pool = SeatPool(seats)
            try:
                receipts, stats = run_seat_step_records(
                    pool, 1, spec, list(w0), trips, generation="test")
            finally:
                pool.close()
            ledger = BatchLedger(plan, list(w0))
            g_merged = ledger.merge_receipts(1, receipts)
            w_dist = model.sgd_step(list(w0), g_merged, spec.size)
            p_dist = model.predictions(w_dist)
            err = model.max_abs_diff(p_ref, p_dist)
            self.assertLess(err, 1e-10, f"seats={seats} pred diff {err}")
            self.assertTrue(all(s["trips"] > 0 and s["busy"] for s in stats))
            self.assertEqual(sum(r.n for r in receipts), 128)


class TestDataDeterminism(unittest.TestCase):
    def test_example_generation_is_deterministic(self):
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.jsonl"
            p2 = Path(td) / "b.jsonl"
            generate_example(p1, n=64)
            generate_example(p2, n=64)
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

    def test_bin_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "t.bin"
            generate_stress_bin(p, n=200)
            recs = list(read_bin_records(p, 10, 40))
            self.assertEqual(len(recs), 30)
            self.assertEqual(recs[0][0], 10)
            self.assertTrue(all(0 <= o < 32 for _i, o, _h, _w in recs))


class TestNetwork(unittest.TestCase):
    def test_32_blind_stations(self):
        self.assertEqual(len(model.STATIONS), 32)
        self.assertEqual(len(model.BLIND_STATIONS), 32)
        self.assertEqual(len(model.EDGES), 32)
        ids = [s.sid for s in model.STATIONS]
        self.assertEqual(sorted(ids), list(range(32)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
