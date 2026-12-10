"""Acceptance verification for every requirement in the task brief.

Writes ``var/report.json`` and returns the report dict.  Exit code is 0 only
when every check passes.
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

from . import model, scenarios, data
from .checkpoint import save_json_atomic, load_json
from .data import VAR_DIR


TOL_PRED = 5e-4
TOL_ROUTE = 1e-8
RECOVERY_BUDGET_SEC = 2.5


class Check:
    def __init__(self, cid, title, ok, detail=None, metric=None):
        self.id = cid
        self.title = title
        self.ok = bool(ok)
        self.detail = detail or ""
        self.metric = metric or {}

    def to_dict(self):
        return {"id": self.id, "title": self.title, "ok": self.ok,
                "detail": self.detail, "metric": self.metric}


def _step_by_name(run: dict, step: int) -> dict | None:
    for s in run["steps"]:
        if s["step"] == step:
            return s
    return None


def _route_by_step(run: dict, step: int) -> dict | None:
    for r in run.get("routes", []):
        if r["step"] == step:
            return r
    return None


def _pred_vector(step: dict) -> list[float]:
    return step.get("predictions_raw") or step["predictions"]


def _pair_predictions(ref: dict, run: dict, steps) -> tuple[float, list[dict]]:
    worst = 0.0
    rows = []
    for step in steps:
        rs = _step_by_name(ref, step)
        ms = _step_by_name(run, step)
        if rs is None or ms is None:
            rows.append({"step": step, "error": None, "missing": True})
            continue
        err = model.max_abs_diff(_pred_vector(rs), _pred_vector(ms))
        worst = max(worst, err)
        rows.append({"step": step, "max_abs_error": err})
    return worst, rows


def _pair_sequence(ref: dict, run: dict, steps) -> tuple[bool, list[dict]]:
    ok = True
    rows = []
    for step in steps:
        rs = _step_by_name(ref, step)
        ms = _step_by_name(run, step)
        a = rs.get("trip_ids", []) if rs else []
        b = ms.get("trip_ids", []) if ms else []
        same = a == b
        # Also verify the set equality in case ordering differs.
        set_same = set(a) == set(b) and len(a) == len(b)
        ok = ok and same and set_same
        rows.append({"step": step, "ref_count": len(a), "run_count": len(b),
                      "ordered_match": same, "set_match": set_same})
    return ok, rows


def _pair_routes(ref: dict, run: dict, steps) -> tuple[float, bool, list[dict]]:
    worst = 0.0
    top_ok = True
    rows = []
    for step in steps:
        rr = _route_by_step(ref, step)
        mr = _route_by_step(run, step)
        if rr is None or mr is None:
            rows.append({"step": step, "missing": True})
            top_ok = False
            continue
        err = model.max_abs_diff(rr["scores"], mr["scores"])
        worst = max(worst, err)
        same_top = rr["top5"] == mr["top5"]
        same_actions = [r["action"] for r in rr["rows"]] == \
                       [r["action"] for r in mr["rows"]]
        top_ok = top_ok and same_top and same_actions
        rows.append({"step": step, "max_score_error": err,
                     "top5_match": same_top, "actions_match": same_actions,
                     "ref_top5": rr["top5"], "run_top5": mr["top5"]})
    return worst, top_ok, rows


def run_all() -> dict:
    checks: list[Check] = []
    timings = {}

    def add(cid, title, ok, detail="", metric=None):
        checks.append(Check(cid, title, ok, detail, metric))
        return checks[-1]

    # 0. Data + network -----------------------------------------------------
    try:
        data.ensure_artifacts()
        trips = data.load_example()
        add("data-example", "示例行程齐备且可复现",
            len(trips) == data.EXAMPLE_N,
            f"{data.EXAMPLE_PATH.name}: {len(trips)} 条；"
            f"压力库 {data.STRESS_N} 条 / {data.STRESS_PATH.stat().st_size} bytes",
            {"example_trips": len(trips), "stress_trips": data.STRESS_N,
             "stations": model.N_STATIONS, "edges": len(model.EDGES)})
        add("blind-32", "地图包含 32 个盲站",
            len(model.STATIONS) == 32 and len(model.BLIND_STATIONS) == 32,
            f"stations={len(model.STATIONS)}, blind={len(model.BLIND_STATIONS)}")
    except Exception:
        add("data-example", "示例行程齐备且可复现", False, traceback.format_exc(limit=3))

    # 1. Build base checkpoint + centralized reference ---------------------
    ref = None
    try:
        scenarios.build_example_base()
        add("base-checkpoint", "示例行程训出基础存档点（8 步封存）",
            data.CKPT_BASE.exists(), str(data.CKPT_BASE))
    except Exception:
        add("base-checkpoint", "示例行程训出基础存档点（8 步封存）", False,
            traceback.format_exc(limit=4))

    try:
        ref = scenarios.run_centralized_reference()
        add("centralized-ref", "持续集中训练参考（13 步）完成",
            ref["audit"]["ok"] and len(ref["steps"]) == 13,
            f"audit problems={ref['audit']['problems']}")
    except Exception:
        add("centralized-ref", "持续集中训练参考（13 步）完成", False,
            traceback.format_exc(limit=4))

    # 2. Clean 3-seat and 2-seat continuation ------------------------------
    seat_runs = {}
    for seats in (3, 2):
        try:
            run = scenarios.run_seat_continuation(seats)
            seat_runs[seats] = run
            seq_ok, seq_rows = _pair_sequence(ref, run, range(9, 14)) if ref else (False, [])
            pred_err, pred_rows = _pair_predictions(ref, run, range(9, 14)) if ref else (None, [])
            route_err, route_top, route_rows = _pair_routes(ref, run, (10, 12)) if ref else (None, False, [])
            audit_ok = run["audit"]["ok"]
            exactly_once = (run["audit"]["trips_consumed"] == data.EXAMPLE_N
                            and run["audit"]["unique_trip_indices"] == data.EXAMPLE_N)
            add(
                f"seat{seats}-exactly-once",
                f"{seats} 席续跑：每条行程只归属唯一一步（无重算/漏算）",
                audit_ok and exactly_once and seq_ok,
                f"audit_ok={audit_ok}; 覆盖行程={run['audit']['trips_consumed']}/"
                f"{data.EXAMPLE_N}; 消费序列逐步一致={seq_ok}",
                {"sequence": seq_rows, "audit_problems": run["audit"]["problems"]})
            add(
                f"seat{seats}-pred-tol",
                f"{seats} 席：32 盲站预测 vs 集中参考最大误差 < {TOL_PRED}",
                pred_err is not None and pred_err < TOL_PRED,
                f"max_abs_error={pred_err:.3e}" if pred_err is not None else "reference missing",
                {"max_abs_error": pred_err, "per_step": pred_rows,
                 "tolerance": TOL_PRED})
            add(
                f"seat{seats}-routes",
                f"{seats} 席：第 10/12 步路线建议与集中训练配对一致",
                route_err is not None and route_err < TOL_ROUTE and route_top,
                f"max_score_error={route_err:.3e}; top5/actions 一致={route_top}",
                {"max_score_error": route_err, "pairs": route_rows,
                 "tolerance": TOL_ROUTE})
        except Exception:
            add(f"seat{seats}-run", f"{seats} 席读档续跑 5 步", False,
                traceback.format_exc(limit=5))

    # 3. Half-batch checkpoint recovery under 2 and 3 seats ----------------
    try:
        scenarios.build_half_checkpoint()
        add("half-checkpoint", "半批未归并存点（含迁移暂存 + 迟交回执）已生成",
            data.CKPT_HALF.exists(), str(data.CKPT_HALF))
    except Exception:
        add("half-checkpoint", "半批未归并存点（含迁移暂存 + 迟交回执）已生成", False,
            traceback.format_exc(limit=4))

    half_runs = {}
    for seats in (2, 3):
        try:
            run = scenarios.run_half_recovery(seats)
            half_runs[seats] = run
            rec = run["recovery"]
            seq_ok, seq_rows = _pair_sequence(ref, run, range(9, 14)) if ref else (False, [])
            pred_err, pred_rows = _pair_predictions(ref, run, range(9, 14)) if ref else (None, [])
            route_err, route_top, route_rows = _pair_routes(ref, run, (10, 12)) if ref else (None, False, [])
            # Deep late-receipt reconciliation: the persisted late receipt must
            # be accepted on first injection and be part of sealed step 9; the
            # new seats may only compute the genuinely missing tail.
            late_events = [e for e in rec["events"] if e.get("type") == "late_receipt"]
            late_id = rec["late_receipt_ids"][0] if rec["late_receipt_ids"] else None
            s9 = _step_by_name(run, 9)
            s9_ids = s9["receipt_ids"] if s9 else []
            fresh_receipts = [r for r in (s9["receipts"] if s9 else [])
                              if r["receipt_id"].startswith("R-REC")]
            fresh_ranges = sorted((r["start"], r["end"]) for r in fresh_receipts)
            expected_tail = data.partition_range(1120, 1152, seats)
            late_accepted_first = (
                bool(late_events)
                and all(e.get("accepted") is True for e in late_events)
                and rec.get("late_accepted_ids") == [late_id])
            late_in_sealed_step = late_id in s9_ids and late_id in run["audit"]["steps"][9]["receipts"]
            fresh_only_tail = fresh_ranges == expected_tail
            mech_ok = (
                late_accepted_first and late_in_sealed_step
                and rec["duplicate_deliveries_ignored"] == 1
                and bool(rec["fresh_receipt_ids"]) and fresh_only_tail
                and run["audit"]["ok"])
            add(
                f"half{seats}-recovery",
                f"半批恢复（{seats} 席）：补余样 + 注入迟交回执 + 重复投递幂等",
                mech_ok,
                f"late={rec['late_receipt_ids']} 首次接受={late_accepted_first}; "
                f"late 进入 step9 封存序列={late_in_sealed_step}; "
                f"重复忽略={rec['duplicate_deliveries_ignored']}; "
                f"新席位补样区间={fresh_ranges}（应为余样 {expected_tail}）; "
                f"audit_ok={run['audit']['ok']}",
                {"events": rec["events"], "fresh_ranges": fresh_ranges,
                 "expected_tail": expected_tail, "audit": run["audit"]})
            add(
                f"half{seats}-sealed-immutable",
                f"半批恢复（{seats} 席）：已封存 1-8 步的优化器/地图版本未被再次推进",
                rec["sealed_prefix_unchanged"] and rec["routes_prefix_unchanged"]
                and rec["reseal_guard_ok"],
                f"sealed_prefix_unchanged={rec['sealed_prefix_unchanged']}; "
                f"routes_prefix_unchanged={rec['routes_prefix_unchanged']}; "
                f"重复封存被守卫拒绝={rec['reseal_guard_ok']}")
            add(
                f"half{seats}-sequence",
                f"半批恢复（{seats} 席）：恢复后消费序列与持续集中训练配对",
                seq_ok, "逐步 (step, 数量, 有序一致, 集合一致) 见 metric",
                {"sequence": seq_rows})
            add(
                f"half{seats}-pred-tol",
                f"半批恢复（{seats} 席）：32 盲站预测误差 < {TOL_PRED}",
                pred_err is not None and pred_err < TOL_PRED,
                f"max_abs_error={pred_err:.3e}",
                {"max_abs_error": pred_err, "per_step": pred_rows,
                 "tolerance": TOL_PRED})
            add(
                f"half{seats}-routes",
                f"半批恢复（{seats} 席）：每两步路线建议与集中训练配对",
                route_err is not None and route_err < TOL_ROUTE and route_top,
                f"max_score_error={route_err:.3e}; top5/actions 一致={route_top}",
                {"max_score_error": route_err, "pairs": route_rows})
        except Exception:
            add(f"half{seats}-run", f"半批恢复（{seats} 席）", False,
                traceback.format_exc(limit=6))

    # 4. Stress: 200k trips, recovery latency, 10 rounds, busy seats -------
    stress = None
    try:
        stress = scenarios.run_stress_campaign(seats=4, cores=4)
        rec = stress["recovery"]
        timings["stress_recovery_sec"] = rec["elapsed_sec"]
        add(
            "stress-recovery-latency",
            "4 核 / 20 万条：触发恢复读档到首份全站预测 ≤ 2.5s",
            rec["within_budget"] and rec["elapsed_sec"] < RECOVERY_BUDGET_SEC,
            f"recovery={rec['elapsed_sec']:.3f}s (其中归并计算 {rec.get('reconcile_sec'):.3f}s；"
            f"预算 {RECOVERY_BUDGET_SEC}s，固定到 {stress['cores_emulated']} 个 CPU)；"
            f"staged={rec['staged_trips']} late={rec['late_trips']} fresh={rec['fresh_trips']}",
            {"elapsed_sec": rec["elapsed_sec"], "reconcile_sec": rec.get("reconcile_sec"),
             "budget_sec": RECOVERY_BUDGET_SEC,
             "predictions_n": len(rec["predictions"]),
             "staged_trips": rec["staged_trips"], "late_trips": rec["late_trips"],
             "fresh_trips": rec["fresh_trips"]})
        add(
            "stress-200k-exactly-once",
            "压力战役 20 万条行程恰好一次入账（恢复轮 + 10 后续轮）",
            stress["audit"]["ok"] and stress["total_trips_accounted"] == data.STRESS_N,
            f"accounted={stress['total_trips_accounted']}; problems={stress['audit']['problems']}",
            {"audit": stress["audit"]})
        s1 = stress["audit"]["steps"][1]
        stress_late_id = "R-step1-genold-4-seat2-2"
        fresh_stats = rec.get("recovery_seat_stats", [])
        fresh_trips_total = sum(s["trips"] for s in fresh_stats)
        fresh_per_seat = rec["fresh_trips"] // 4
        stress_recon_ok = (
            rec.get("late_accepted_ids") == [stress_late_id]
            and rec.get("duplicate_deliveries_ignored", 0) >= 1
            and stress_late_id in s1["receipts"]
            and len(fresh_stats) == 4
            and all(s["trips"] == fresh_per_seat and s["busy"]
                     for s in fresh_stats)
            and fresh_trips_total == rec["fresh_trips"] == 5000
            and len(rec.get("receipts", [])) == 7)
        add(
            "stress-recovery-reconcile",
            "压力恢复轮：旧 4 席迟交回执真实注入并幂等重投，新 4 席只补 5000 余样",
            stress_recon_ok,
            f"late_accepted={rec.get('late_accepted_ids')}; "
            f"重复忽略={rec.get('duplicate_deliveries_ignored')}; "
            f"step1 封存回执数={len(s1['receipts'])}（含迟交={stress_late_id in s1['receipts']}）; "
            f"新席补样={[(s['seat'], s['trips']) for s in fresh_stats]}",
            {"recovery_receipts": rec.get("receipts"),
             "fresh_seat_stats": fresh_stats,
             "step1_audit": s1})
        add(
            "stress-ten-rounds-busy",
            "后续 10 轮：4 个选中席位每轮全部真正干活，无挂机空转",
            stress["all_seats_busy_every_round"],
            f"all_seats_busy_every_round={stress['all_seats_busy_every_round']}; "
            f"per-seat totals={stress['per_seat_totals']}",
            {"rounds": stress["follow_rounds"], "per_seat_totals": stress["per_seat_totals"]})
    except Exception:
        add("stress-campaign", "20 万条压力战役（计时 + 10 轮负载）", False,
            traceback.format_exc(limit=6))

    for seats in (2, 3):
        try:
            bal = scenarios.run_balance_check(seats=seats, rounds=10)
            add(
                f"balance-seats{seats}",
                f"负载均衡探针：{seats} 席 × 10 轮，每席每轮均有行程与计算",
                bal["all_seats_busy_every_round"] and bal["audit_ok"]
                and bal["trips"] == data.STRESS_N,
                f"all_busy={bal['all_seats_busy_every_round']}; trips={bal['trips']}; "
                f"per_seat={bal['per_seat_totals']}",
                {"rounds_detail": bal["rounds_detail"], "per_seat_totals": bal["per_seat_totals"]})
        except Exception:
            add(f"balance-seats{seats}", f"负载均衡探针（{seats} 席）", False,
                traceback.format_exc(limit=5))

    # 6. Road patrol dispatch assistant --------------------------------------
    patrol_result = None
    try:
        from .patrol.scenario import run_patrol_acceptance
        patrol_result = run_patrol_acceptance()
        timings["patrol_acceptance_total_sec"] = patrol_result["elapsed_total_sec"]
        timings["patrol_filter_sec"] = patrol_result["performance"]["elapsed_sec"]
        for pc in patrol_result["checks"]:
            add(pc["id"], pc["title"], pc["ok"], pc["detail"], pc.get("metric"))
    except Exception:
        add("patrol-acceptance-run",
            "路巡派单助手端到端验收（3M 筛选 / 24 现场签 / 版本闸门 / 复核派单）",
            False, traceback.format_exc(limit=8))

    # 5. Summary -----------------------------------------------------------
    passed = sum(1 for c in checks if c.ok)
    failed = len(checks) - passed
    report = {
        "ok": failed == 0,
        "generated_at": time_now(),
        "summary": {"total": len(checks), "passed": passed, "failed": failed},
        "thresholds": {"pred_tolerance": TOL_PRED, "route_tolerance": TOL_ROUTE,
                       "recovery_budget_sec": RECOVERY_BUDGET_SEC,
                       "stress_trips": data.STRESS_N,
                       "patrol_records": 3_000_000,
                       "patrol_signatures": 24,
                       "patrol_filter_budget_sec": 1.6,
                       "patrol_consistency_tol_sec": 0.15},
        "timings": timings,
        "checks": [c.to_dict() for c in checks],
        "artifacts": {
            "base_checkpoint": str(data.CKPT_BASE),
            "half_checkpoint": str(data.CKPT_HALF),
            "stress_checkpoint": str(data.CKPT_STRESS_HALF),
            "runs_dir": str(data.RUNS_DIR),
            "patrol_checkpoint": str(VAR_DIR / "ckpt_patrol.json"),
            "patrol_arrivals": str(VAR_DIR / "arrivals_3m.bin"),
            "patrol_signatures": str(data.DATA_DIR / "field_signatures.jsonl"),
            "patrol_acceptance": str(VAR_DIR / "patrol" / "acceptance.json"),
            "patrol_board": str(VAR_DIR / "patrol" / "board_state.json"),
            "patrol_inbox": str(VAR_DIR / "patrol" / "road_patrol_inbox.jsonl"),
        },
    }
    save_json_atomic(VAR_DIR / "report.json", report)
    return report


def time_now() -> str:
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def format_report(report: dict) -> str:
    lines = []
    lines.append("=" * 78)
    lines.append("通勤模型控制台 · 验收报告")
    lines.append("=" * 78)
    for c in report["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        lines.append(f"[{mark}] {c['id']:<28} {c['title']}")
        if c["detail"]:
            lines.append(f"        {c['detail']}")
    lines.append("-" * 78)
    s = report["summary"]
    lines.append(f"合计 {s['total']} 项：通过 {s['passed']}，失败 {s['failed']}")
    if "stress_recovery_sec" in report.get("timings", {}):
        lines.append(f"恢复→首份全站预测耗时: {report['timings']['stress_recovery_sec']:.3f}s "
                     f"(预算 {RECOVERY_BUDGET_SEC}s)")
    if "patrol_filter_sec" in report.get("timings", {}):
        lines.append(f"路巡 300 万条→100 候选筛选耗时: "
                     f"{report['timings']['patrol_filter_sec']:.3f}s (预算 1.600s)")
    lines.append("=" * 78)
    return "\n".join(lines)


if __name__ == "__main__":
    rep = run_all()
    print(format_report(rep))
    raise SystemExit(0 if rep["ok"] else 1)
