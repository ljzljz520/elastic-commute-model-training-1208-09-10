"""路巡派单助手测试（stdlib unittest）。

Run from /workspace:  python3 -m unittest discover -s tests -v
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from commute_console import model
from commute_console.patrol import schema as S
from commute_console.patrol.dataset import (
    generate_arrivals, generate_field_signatures, load_field_signatures,
    verify_field_signature, read_arrival_record,
)
from commute_console.patrol.engine import PatrolEngine, load_patrol_checkpoint
from commute_console.patrol.feed import VersionGate, build_switch_feed
from commute_console.patrol.review import (
    PatrolBoard, ClosedCaseError, read_dispatch_inbox, STATUS_ALREADY_CLOSED,
)
from commute_console.patrol.scenario import check_signatures, run_patrol_acceptance, server_state
from commute_console.checkpoint import save_json_atomic


def small_plan(**kw):
    kw.setdefault("n", 8000)
    kw.setdefault("seed", 20261212)
    kw.setdefault("planted_n", 6)
    kw.setdefault("signed_n", 3)
    kw.setdefault("closed_n", 2)
    return S.ArrivalPlan.create(**kw)


def build_small_fixture(tmp: Path, plan=None, w=None):
    plan = plan or small_plan()
    w = list(w or model.W_TRUE)
    binp = tmp / "arrivals.bin"
    signp = tmp / "field_signatures.jsonl"
    generate_arrivals(binp, plan, w, map_version=9)
    signs = generate_field_signatures(signp, plan, w, map_version=9,
                                      records_path=binp)
    engine = PatrolEngine(w, map_version=9, checkpoint_path=tmp / "ck.json",
                          threshold=S.SEVERE_DEVIATION_SEC, top_k=len(plan.planted))
    return plan, w, binp, signp, signs, engine


class TestSchemaHelpers(unittest.TestCase):
    def test_arrival_iso_with_cross_day(self):
        iso = S.arrival_iso(1439, 120)  # 23:59 + 120s -> 次日 00:01
        self.assertTrue(iso.startswith("2026-12-11T00:01:00"), iso)
        self.assertTrue(iso.endswith("+08:00"))
        self.assertEqual(S.arrival_iso(0, 0), "2026-12-10T00:00:00+08:00")

    def test_plan_deterministic_and_subsets(self):
        a = small_plan()
        b = small_plan()
        self.assertEqual(a.to_dict(), b.to_dict())
        self.assertEqual(len(a.planted), 6)
        self.assertEqual(len(set(a.planted)), 6)
        self.assertTrue(set(a.signed) <= set(a.planted))
        self.assertTrue(set(a.closed_seed) <= set(a.planted))
        self.assertTrue(set(a.signed).isdisjoint(a.closed_seed))
        start, end = a.resend_window(width=1024)
        self.assertLess(start, end)
        self.assertTrue(all(not (start <= i < end) for i in a.planted)
                        or (start, end) == (0, 1024))

    def test_delay_table_matches_formula(self):
        w = list(model.W_TRUE)
        table = S.build_delay_table(w)
        self.assertEqual(len(table), model.N_STATIONS * 24 * 2)
        for o in (0, 7, 31):
            for h in (0, 7, 19, 23):
                for we in (0, 1):
                    idx = S.delay_table_index(o, h, we)
                    self.assertAlmostEqual(
                        table[idx], S.predicted_delay_sec(w, o, h, we), places=12)

    def test_ids_stable(self):
        self.assertEqual(S.shift_id(0), "PA-0000001")
        self.assertEqual(S.candidate_id(123), "C-0000124")
        self.assertEqual(S.task_id_for_index(0), "PT-0000001")


class TestDatasetAndSignatures(unittest.TestCase):
    def test_record_roundtrip_and_signature_seals(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plan, w, binp, signp, signs, _ = build_small_fixture(tmp)
            self.assertEqual(binp.stat().st_size, plan.n * S.ARRIVAL_REC_SIZE)
            rec = read_arrival_record(binp, plan.planted[0])
            self.assertEqual(rec["shift_id"], S.shift_id(plan.planted[0]))
            self.assertIn(rec["origin"], range(32))
            self.assertTrue(0 <= rec["hour"] < 24)
            loaded = load_field_signatures(signp)
            self.assertEqual([s["sign_id"] for s in loaded],
                             [s["sign_id"] for s in signs])
            self.assertEqual(len(signs), 3)
            for sign in signs:
                self.assertTrue(verify_field_signature(sign))
                self.assertEqual(sign["prediction_version"], "map-v9")
                self.assertTrue(sign["signature"].startswith("SIG-"))
                self.assertIn(sign["vehicle_id"].split("-")[0], ("BUS",))
                self.assertEqual(sign["onboard_record_id"],
                                 f"OB-ARR-{sign['shift_index'] + 1:07d}")
            tampered = dict(signs[0])
            tampered["field_deviation_sec"] += 1
            self.assertFalse(verify_field_signature(tampered))
            tampered2 = dict(signs[0])
            tampered2["field_officer"] = "冒充者"
            self.assertFalse(verify_field_signature(tampered2))


class TestEngineScan(unittest.TestCase):
    def test_sequential_and_parallel_find_exact_planted(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plan, w, binp, _signp, signs, engine = build_small_fixture(tmp)
            ref = engine.scan(binp, parallel=False)
            self.assertEqual(set(ref.over_limit_ids),
                             {S.shift_id(i) for i in plan.planted})
            self.assertEqual(len(ref.candidates), len(plan.planted))
            self.assertTrue(all(c["prediction_version"] == "map-v9"
                                for c in ref.candidates))
            # evidence completeness
            c0 = ref.candidates[0]
            for key in ("scheduled_arrival_at", "predicted_arrival_at",
                        "actual_arrival_at", "vehicle_id", "onboard_record_id",
                        "shift_id", "rank", "deviation_sec"):
                self.assertIn(key, c0)
            par = engine.scan(binp, parallel=True, cores=2,
                              signatures_by_idx={s["shift_index"]: s for s in signs})
            self.assertEqual([c["shift_id"] for c in par.candidates],
                             [c["shift_id"] for c in ref.candidates])
            signed_cand = next(c for c in par.candidates
                               if c["shift_index"] in {s["shift_index"] for s in signs})
            self.assertIsNotNone(signed_cand["field_sign_id"])
            self.assertIn("field_signature", signed_cand)

    def test_resend_full_range_folds_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plan, _w, binp, _s, _signs, engine = build_small_fixture(tmp)
            rerun = engine.scan(
                binp, parallel=True, cores=4,
                resends=[{"a": 0, "b": plan.n, "target_partition": 3}])
            # every canonical hit is repeated by the full-range resend
            self.assertEqual(rerun.duplicate_folded, len(plan.planted))
            self.assertEqual(len(rerun.candidates), len(plan.planted))
            self.assertEqual(rerun.resend_events[0]["moved_to_partition"], 3)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            w = list(model.W_TRUE)
            ck = tmp / "ck.json"
            save_json_atomic(ck, {
                "format": S.PATROL_FORMAT, "map_version": 9,
                "model": {"w": w},
                "patrol": {"severity_threshold_sec": 120.0, "top_k": 6,
                           "delay_offset_sec": 180.0, "delay_gain_sec": 120.0},
            })
            pc = load_patrol_checkpoint(ck)
            eng = pc.engine()
            self.assertEqual(eng.map_version, 9)
            self.assertEqual(eng.top_k, 6)
            self.assertAlmostEqual(eng.predicted_delay(3, 8, 1),
                                   S.predicted_delay_sec(w, 3, 8, 1), places=12)


class TestVersionGate(unittest.TestCase):
    def test_switch_feed_arbitrates_race(self):
        plan = small_plan()
        w_new = list(model.W_TRUE)
        w_old = [v * 0.9 for v in w_new]
        gate, arb = build_switch_feed(plan, w_old, w_new)
        self.assertEqual(gate.effective_version, 9)
        self.assertEqual(arb["reports_seen"], 2 * len(plan.planted) + 4)
        self.assertEqual(arb["unique_report_ids"], 2 * len(plan.planted))
        self.assertEqual(arb["admitted_count"], len(plan.planted))
        self.assertEqual(arb["stale_count"], len(plan.planted))
        self.assertEqual(arb["duplicate_ignored"], 4)
        self.assertEqual({r["model_version"] for r in arb["admitted"]}, {9})
        self.assertEqual({r["model_version"] for r in arb["stale"]}, {8})
        self.assertEqual(arb["race_shape"]["late_old_after_new"],
                         len(plan.signed[::3]))
        # every admitted shift carries exactly the v9 report
        self.assertEqual(len(arb["by_shift"]), len(plan.planted))
        self.assertTrue(all(d["model_version"] == 9 for d in arb["by_shift"].values()))

    def test_gate_quarantines_late_old_report_directly(self):
        gate = VersionGate(effective_version=9)
        from commute_console.patrol.feed import PredictionReport
        old = PredictionReport("PR-old", 0, S.shift_id(0), 8, "old-4",
                               200.0, "t", "e", received_seq=0)
        new = PredictionReport("PR-new", 0, S.shift_id(0), 9, "new-seat-4",
                               210.0, "t", "e", received_seq=1)
        arb = gate.arbitrate([new, old])  # old delivered late
        self.assertEqual(arb["admitted_count"], 1)
        self.assertEqual(arb["admitted"][0]["report_id"], "PR-new")
        self.assertEqual(arb["stale"][0]["report_id"], "PR-old")


class TestBoardReviewFlow(unittest.TestCase):
    def _board_with_candidates(self, tmp: Path):
        plan, w, binp, _sp, signs, engine = build_small_fixture(tmp)
        scan = engine.scan(binp, parallel=False,
                           signatures_by_idx={s["shift_index"]: s for s in signs})
        board = PatrolBoard(tmp / "board")
        board.seed_closed([
            {"shift_id": S.shift_id(i), "case_id": f"CASE-OLD-{k + 1:03d}"}
            for k, i in enumerate(plan.closed_seed)])
        counts = board.ingest(scan.candidates)
        return plan, scan.candidates, board, counts

    def test_closed_block_approve_reject_idempotency_inbox(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plan, candidates, board, counts = self._board_with_candidates(tmp)
            self.assertEqual(counts["already_closed"], len(plan.closed_seed))
            self.assertEqual(counts["pending"], len(plan.planted) - len(plan.closed_seed))

            items = sorted(board.state["items"].values(),
                           key=lambda it: it["candidate"]["rank"])
            pending = [it for it in items if it["status"] == "pending"]
            closed_items = [it for it in items if it["status"] == STATUS_ALREADY_CLOSED]
            split = max(1, len(pending) // 2)
            approve_ids = [it["candidate_id"] for it in pending[:split]]
            reject_ids = [it["candidate_id"] for it in pending[split:]]
            n_appr = len(approve_ids)

            bulk = board.decide_many(approve_ids, "approve", by="队长·林岚",
                                     reason="测试批准")
            self.assertEqual(bulk["approved"], n_appr)
            for cid in reject_ids:
                board.decide(cid, "reject", by="队长·林岚", reason="测试拒绝")
            self.assertGreaterEqual(len(reject_ids), 1)

            inbox = read_dispatch_inbox(tmp / "board")
            self.assertEqual(len(inbox), n_appr)
            self.assertEqual(len({t["task_id"] for t in inbox}), n_appr)
            self.assertTrue(all(t["sink"] == "road-patrol-seat" for t in inbox))
            self.assertTrue(all(t["prediction_version"] == "map-v9" for t in inbox))

            # repeated approve is idempotent: no extra inbox line / task
            again = board.decide(approve_ids[0], "approve", by="队长·林岚")
            self.assertTrue(again.get("idempotent"))
            self.assertEqual(len(read_dispatch_inbox(tmp / "board")), n_appr)
            bulk_again = board.decide_many(approve_ids, "approve", by="队长·林岚")
            self.assertEqual(bulk_again["idempotent"], n_appr)
            self.assertEqual(len(read_dispatch_inbox(tmp / "board")), n_appr)

            # closed shift can never be approved, even via direct call
            with self.assertRaises(ClosedCaseError):
                board.decide(closed_items[0]["candidate_id"], "approve")
            inbox_ids = {t["shift_id"] for t in read_dispatch_inbox(tmp / "board")}
            self.assertTrue(all(S.shift_id(i) not in inbox_ids
                                for i in plan.closed_seed))

            snap = board.snapshot()
            self.assertEqual(snap["counts"]["approved"], n_appr)
            self.assertEqual(snap["counts"]["rejected"], len(reject_ids))
            self.assertEqual(snap["counts"][STATUS_ALREADY_CLOSED],
                             len(plan.closed_seed))
            # rejected candidates carry no task
            self.assertFalse(any(it.get("task_id")
                                 for it in snap["items"] if it["status"] == "rejected"))

            board.reset()
            self.assertFalse((tmp / "board" / S.BOARD_STATE_PATH.name).exists())
            self.assertFalse((tmp / "board" / S.INBOX_PATH.name).exists())

    def test_unknown_candidate_raises_keyerror(self):
        with tempfile.TemporaryDirectory() as td:
            board = PatrolBoard(Path(td) / "b")
            with self.assertRaises(KeyError):
                board.decide("C-9999999", "approve")


class TestSignatureReconcile(unittest.TestCase):
    def test_check_signatures_reports_missing(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            plan, _w, _b, _sp, signs, engine = build_small_fixture(tmp)
            scan = engine.scan(tmp / "arrivals.bin", parallel=False)
            ok = check_signatures(signs, scan.candidates)
            self.assertTrue(ok["ok"], ok)
            # drop one signed candidate from the review list
            reduced = [c for c in scan.candidates
                       if c["shift_index"] != signs[0]["shift_index"]]
            bad = check_signatures(signs, reduced)
            self.assertFalse(bad["ok"])
            self.assertIn(signs[0]["sign_id"], bad["missing"])


class TestPatrolAcceptanceReal(unittest.TestCase):
    """完整真实链路（300 万记录库 + 真实 var/ 台账），与 run.sh verify 同源。"""

    @classmethod
    def setUpClass(cls):
        cls.result = run_patrol_acceptance()

    def test_all_nine_checks_pass(self):
        r = self.result
        self.assertTrue(r["ok"], msg=json.dumps(
            [c for c in r["checks"] if not c["ok"]], ensure_ascii=False))
        self.assertEqual(r["summary"], {"total": 9, "passed": 9, "failed": 0})
        self.assertEqual(len(r["checks"]), 9)

    def test_performance_budget_and_candidates(self):
        p = self.result["performance"]
        self.assertEqual(p["records"], S.ARRIVAL_N)
        self.assertEqual(p["candidates"], S.TOP_K)
        self.assertLessEqual(p["elapsed_sec"], S.FILTER_BUDGET_SEC)
        self.assertTrue(p["within_budget"])

    def test_24_signatures_zero_miss(self):
        sg = self.result["signatures"]
        self.assertEqual(sg["total"], S.SIGNATURE_N)
        self.assertEqual(sg["matched"], S.SIGNATURE_N)
        self.assertEqual(sg["missing"], [])
        self.assertEqual(sg["mismatches"], [])
        self.assertEqual(sg["bad_seals"], [])

    def test_consistency_within_tolerance(self):
        c1 = self.result["consistency_step1"]
        self.assertTrue(c1["ok"])
        self.assertLessEqual(c1["max_delay_diff_sec"], S.CONSISTENCY_TOL_SEC)

    def test_partition_resend_set_equality(self):
        pr = self.result["partition_rerun"]
        self.assertTrue(pr["identical"])
        self.assertTrue(pr["all_in_reference_over_limit"])
        self.assertEqual(pr["out_of_reference"], [])
        self.assertEqual(pr["rerun_count"], S.TOP_K)
        self.assertEqual(pr["moved_to_partition"], S.RESEND_TARGET_PARTITION)

    def test_version_gate_only_effective(self):
        a = self.result["feed"]["arbitration"]
        self.assertEqual(a["effective_version"], S.EFFECTIVE_MAP_VERSION)
        self.assertEqual(a["admitted_versions"], [S.EFFECTIVE_MAP_VERSION])
        self.assertEqual(a["stale_versions"], [S.BASE_MAP_VERSION])
        self.assertEqual(a["admitted_count"], S.PLANTED_N)
        self.assertEqual(a["stale_count"], S.PLANTED_N)

    def test_review_dispatch_counts_and_no_closed_leak(self):
        r = self.result
        self.assertEqual(r["decision_counts"]["approved"], 80)
        self.assertEqual(r["decision_counts"]["rejected"], 17)
        self.assertEqual(r["decision_counts"]["already_closed"], 3)
        d = r["dispatch"]
        self.assertEqual(d["inbox_lines"], 80)
        self.assertEqual(d["unique_task_shifts"], 80)
        self.assertEqual(d["closed_leaked"], [])
        self.assertTrue(d["closed_guard_raised"])
        self.assertTrue(d["idempotent_recheck_tasks_unchanged"])
        self.assertTrue(d["rejected_created_no_task"])
        self.assertTrue(d["all_tasks_approved_version"])

    def test_acceptance_artifact_and_server_state(self):
        self.assertTrue(S.ACCEPTANCE_PATH.exists())
        saved = json.loads(S.ACCEPTANCE_PATH.read_text(encoding="utf-8"))
        self.assertTrue(saved["ok"])
        st = server_state()
        self.assertTrue(st["artifacts"]["acceptance"])
        self.assertTrue(st["artifacts"]["board"])
        self.assertEqual(st["signatures_total"], S.SIGNATURE_N)
        self.assertIsNotNone(st["board"])
        self.assertEqual(st["board"]["counts"].get("approved"), 80)
        self.assertEqual(st["board"]["counts"].get("rejected"), 17)
        self.assertEqual(st["board"]["counts"].get(STATUS_ALREADY_CLOSED), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
