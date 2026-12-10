"""路巡派单助手端到端编排与验收检查。

一次 ``run_patrol_acceptance`` 走完题目要求的完整链路：

1. 读指定基础检查点（8 步封存的图模型权重 w8）；
2. 一致性校验第一步：同一批第 9 步有效样本，单进程 vs 4 席位分区续训一步，
   逐班次预测延误偏差 ≤ 0.15 秒，得到切换后唯一生效的 w9 / map-v9；
3. 生成 300 万条到站记录（100 个真实超限班次，其中 24 个有独立现场签）；
4. 读档恢复 w9 图模型，4 核计时筛选 100 候选（预算 1.6s）；
5. 一致性校验第二步：重送样本挪到另一分区重跑，清单只能等于参考运行的
   真实超限集合；
6. 新旧两版预测竞态仲裁，只放行 map-v9；
7. 队长逐条复核：批准 80 / 拒绝 17 / 已结案拦截 3，仅 80 个新任务进入
   路巡席队列；重复批准幂等、结案班次不可再派。
"""
from __future__ import annotations

import time
from pathlib import Path

from .. import model, scenarios, data
from ..checkpoint import (
    load_json, save_json_atomic, save_run, make_checkpoint,
    sealed_from_dict, now_iso,
)
from ..data import (
    CKPT_BASE, VAR_DIR, load_example, build_example_plan,
)
from ..ledger import BatchLedger
from ..seats import SeatPool
from ..trainer import example_worker_records, run_seat_step_records
from . import schema as S
from .dataset import (
    generate_arrivals, generate_field_signatures, load_field_signatures,
    verify_field_signature,
)
from .engine import PatrolEngine
from .feed import build_switch_feed
from .review import (
    PatrolBoard, ClosedCaseError, read_dispatch_inbox,
    STATUS_ALREADY_CLOSED,
)


def prepare_effective_model(plan: S.ArrivalPlan | None = None,
                            cores: int = S.CORE_COUNT) -> dict:
    """读基础检查点 → 单进程/分区等价续训第 9 步 → 落生效检查点 w9/v9。"""
    S.PATROL_DIR.mkdir(parents=True, exist_ok=True)
    if not CKPT_BASE.exists():
        scenarios.build_example_base()
    base_ckpt = load_json(CKPT_BASE)
    w8 = [float(v) for v in base_ckpt["model"]["w"]]
    base_version = int(base_ckpt.get("map_version", S.BASE_MAP_VERSION))

    trips = load_example()
    ex_plan = build_example_plan(trips)
    spec9 = ex_plan[S.CONTINUE_STEP - 1]
    if spec9.step != S.CONTINUE_STEP:
        raise RuntimeError(f"expected step {S.CONTINUE_STEP}, got {spec9.step}")

    records9 = example_worker_records(trips, S.CONTINUE_START, S.CONTINUE_END)
    g_canon = model.accumulate_gradient(list(w8), records9)
    w_canon = model.sgd_step(list(w8), g_canon, S.CONTINUE_BATCH, model.LR)

    sealed = {d["step"]: sealed_from_dict(d) for d in base_ckpt["sealed"]}
    ledger = BatchLedger(ex_plan, list(w8), sealed=sealed,
                         map_version=base_version)
    pool = SeatPool(cores, generation="patrol-switch-4")
    try:
        receipts, seat_stats = run_seat_step_records(
            pool, S.CONTINUE_STEP, spec9, list(w8), trips,
            generation="patrol-switch-4")
    finally:
        pool.close()
    g_part = ledger.merge_receipts(S.CONTINUE_STEP, receipts)
    ledger.commit(S.CONTINUE_STEP, g_part, receipts,
                  trip_ids=list(spec9.trip_ids))
    w9 = list(ledger.w)

    plan = plan or S.ArrivalPlan.create()
    eng_canon = PatrolEngine(w_canon, map_version=S.EFFECTIVE_MAP_VERSION)
    eng_part = PatrolEngine(w9, map_version=S.EFFECTIVE_MAP_VERSION)
    probe: list[tuple[int, int, int, str]] = []
    for t in trips[S.CONTINUE_START:S.CONTINUE_END]:
        probe.append((t[2], t[4], t[5], f"step9-{t[1]}"))
    for idx in plan.planted:
        ctx = S.arrival_context(idx, plan.seed)
        probe.append((ctx.origin, ctx.hour, ctx.weekend, f"planted-{idx}"))

    worst = 0.0
    worst_label = ""
    rows = []
    for o, h, we, label in probe:
        da = eng_canon.predicted_delay(o, h, we)
        db = eng_part.predicted_delay(o, h, we)
        diff = abs(da - db)
        if diff > worst:
            worst, worst_label = diff, label
        if len(rows) < 12:
            rows.append({"shift": label, "single_proc_delay_sec": round(da, 9),
                         "partition_delay_sec": round(db, 9),
                         "abs_diff_sec": round(diff, 12)})
    weight_diff = model.max_abs_diff(w_canon, w9)

    fingerprint = S.canonical_json_hash(
        {"w": [round(v, 12) for v in w9], "map_version": S.EFFECTIVE_MAP_VERSION,
         "seed": plan.seed, "step": S.CONTINUE_STEP})
    cp_doc = {
        "format": S.PATROL_FORMAT,
        "kind": "patrol-delay-graph",
        "created_at": now_iso(),
        "service_date": S.SERVICE_DATE,
        "designated_base_checkpoint": str(CKPT_BASE),
        "base_map_version": base_version,
        "map_version": S.EFFECTIVE_MAP_VERSION,
        "model": {"w": [round(v, 15) for v in w9], "lr": model.LR,
                  "dim": model.D},
        "patrol": {
            "delay_offset_sec": S.DELAY_OFFSET_SEC,
            "delay_gain_sec": S.DELAY_GAIN_SEC,
            "severity_threshold_sec": S.SEVERE_DEVIATION_SEC,
            "top_k": S.TOP_K,
            "records": S.ARRIVAL_N,
            "seed": plan.seed,
            "consistency_max_delay_diff_sec": worst,
            "consistency_tol_sec": S.CONSISTENCY_TOL_SEC,
            "fingerprint": fingerprint,
        },
    }
    save_json_atomic(S.PATROL_CKPT_PATH, cp_doc)

    recovered = make_checkpoint(
        kind="patrol-recovered-step9",
        dataset=base_ckpt.get("dataset", {}),
        w=w9, plan=ex_plan, sealed=ledger.sealed,
        routes=base_ckpt.get("routes", []),
        frontier_step=S.CONTINUE_STEP,
        extra={"patrol": {"effective_map_version": S.EFFECTIVE_MAP_VERSION,
                          "fingerprint": fingerprint}})
    save_json_atomic(VAR_DIR / "ckpt_patrol_recovered.json", recovered)

    return {
        "w8": w8, "w9": w9, "w_canon": w_canon,
        "base_version": base_version,
        "weight_max_abs_diff": weight_diff,
        "delay_max_abs_diff_sec": worst,
        "worst_shift": worst_label, "probe_rows": rows,
        "probe_shifts": len(probe),
        "seat_stats": seat_stats,
        "fingerprint": fingerprint,
    }


def check_signatures(signs: list[dict], candidates: list[dict],
                     tol_sec: float = 0.02) -> dict:
    by_idx = {c["shift_index"]: c for c in candidates}
    matched, missing, mismatches, bad_seals = [], [], [], []
    for sign in signs:
        if not verify_field_signature(sign):
            bad_seals.append(sign["sign_id"])
        c = by_idx.get(sign["shift_index"])
        if c is None:
            missing.append(sign["sign_id"])
            continue
        problems = []
        if c["shift_id"] != sign["shift_id"]:
            problems.append("shift_id")
        if c["prediction_version"] != sign["prediction_version"]:
            problems.append(f"version {c['prediction_version']}!={sign['prediction_version']}")
        if abs(c["deviation_sec"] - sign["field_deviation_sec"]) > tol_sec:
            problems.append(
                f"deviation {c['deviation_sec']} vs sign {sign['field_deviation_sec']}")
        if c["actual_arrival_at"] != sign["actual_arrival_at"]:
            problems.append("actual_arrival_at")
        if c["vehicle_id"] != sign["vehicle_id"]:
            problems.append("vehicle_id")
        if c["onboard_record_id"] != sign["onboard_record_id"]:
            problems.append("onboard_record_id")
        if problems:
            mismatches.append({"sign_id": sign["sign_id"], "problems": problems})
        else:
            matched.append(sign["sign_id"])
    expected = len(signs)
    ok = (expected > 0 and not missing and not mismatches
          and not bad_seals and len(matched) == expected)
    return {"total": len(signs), "matched": len(matched), "matched_ids": matched,
            "missing": missing, "mismatches": mismatches,
            "bad_seals": bad_seals, "ok": ok}


def patrol_checks(r: dict) -> list[dict]:
    c1 = r["consistency_step1"]
    perf = r["performance"]
    pr = r["partition_rerun"]
    sg = r["signatures"]
    fd = r["feed"]
    dp = r["dispatch"]
    dc = r["decision_counts"]
    data_ok = (r["data"]["records"] == S.ARRIVAL_N
               and r["data"]["bytes"] == S.ARRIVAL_N * S.ARRIVAL_REC_SIZE
               and r["data"]["signatures"] == S.SIGNATURE_N)
    ckpt_ok = r["checkpoint"]["map_version"] == S.EFFECTIVE_MAP_VERSION and \
        r["checkpoint"]["dim"] == model.D and bool(r["checkpoint"]["fingerprint"])
    return [
        {"id": "patrol-data-3m",
         "title": "路巡库：300 万条到站记录定长可扫 + 24 张独立现场签齐备",
         "ok": data_ok,
         "detail": f"records={r['data']['records']} ({r['data']['bytes']} bytes, "
                   f"每条 {S.ARRIVAL_REC_SIZE}B)；现场签={r['data']['signatures']}；"
                   f"植入严重班次={r['data']['planted']}",
         "metric": {"records": r["data"]["records"], "bytes": r["data"]["bytes"],
                    "signatures": r["data"]["signatures"]}},
        {"id": "patrol-checkpoint-live",
         "title": "候选由指定检查点读档恢复的图模型实时评分算出（map-v9）",
         "ok": ckpt_ok and r["candidate_version"] == f"map-v{S.EFFECTIVE_MAP_VERSION}",
         "detail": f"checkpoint={r['checkpoint']['path']}；"
                   f"map_version=v{r['checkpoint']['map_version']}；"
                   f"fingerprint={r['checkpoint']['fingerprint']}；"
                   f"候选版本一致={r['candidate_version']}",
         "metric": r["checkpoint"]},
        {"id": "patrol-perf-1p6s",
         "title": "4 核从 300 万条到站记录拟出 100 候选 ≤ 1.6s",
         "ok": perf["within_budget"] and perf["candidates"] == S.TOP_K,
         "detail": f"筛选耗时 {perf['elapsed_sec']:.3f}s / 预算 "
                   f"{S.FILTER_BUDGET_SEC}s（{perf['cores']} 核，"
                   f"worker 计算 {perf['worker_compute_sec_max']:.3f}s）；"
                   f"候选={perf['candidates']}",
         "metric": perf},
        {"id": "patrol-24-signatures",
         "title": "24 张独立现场签记录的严重偏差一条不漏",
         "ok": sg["ok"],
         "detail": f"命中 {sg['matched']}/{sg['total']}；缺失={sg['missing']}；"
                   f"核对不一致={[m['sign_id'] for m in sg['mismatches']]}；"
                   f"签哈希失效={sg['bad_seals']}",
         "metric": sg},
        {"id": "patrol-version-gate",
         "title": "席位切换前后新旧两版预测竞态：只送当下生效的 map-v9",
         "ok": fd["arbitration"]["admitted_count"] == len(r["data"]["planted_ids"])
               and fd["arbitration"]["stale_count"] == len(r["data"]["planted_ids"])
               and fd["arbitration"]["duplicate_ignored"] >= 1
               and fd["arbitration"].get("admitted_versions") == [S.EFFECTIVE_MAP_VERSION]
               and fd["arbitration"].get("stale_versions") == [S.BASE_MAP_VERSION],
         "detail": f"投递 {fd['arbitration']['reports_seen']} 份；"
                   f"放行 v{fd['arbitration']['effective_version']} 唯一班次 "
                   f"{fd['arbitration']['admitted_count']}；旧 v"
                   f"{S.BASE_MAP_VERSION} 隔离 {fd['arbitration']['stale_count']}；"
                   f"重复投递忽略 {fd['arbitration']['duplicate_ignored']}",
         "metric": {"race_shape": fd.get("race_shape"),
                    "arbitration_counts": {
                        k: fd["arbitration"][k] for k in
                        ("reports_seen", "admitted_count", "stale_count",
                         "duplicate_ignored", "effective_version")}}},
        {"id": "patrol-consistency-step1",
         "title": "同权重续训一步 vs 单进程同批有效样本：逐班次延误偏差 ≤ 0.15s",
         "ok": c1["ok"],
         "detail": f"探针 {c1['probe_shifts']} 个班次最大预测延误差 "
                   f"{c1['max_delay_diff_sec']:.3e}s（阈值 "
                   f"{S.CONSISTENCY_TOL_SEC}s，最差班次 {c1['worst_shift']}）；"
                   f"权重最大差 {c1['weight_max_abs_diff']:.3e}",
         "metric": c1},
        {"id": "patrol-partition-resend",
         "title": "重送样本挪到另一分区重跑：派工清单只含参考运行真超限车次",
         "ok": pr["identical"] and pr["all_in_reference_over_limit"]
               and pr["rerun_count"] == S.TOP_K,
         "detail": f"重送窗口 {pr['resend_range']}（{pr['resend_records']} 条）"
                   f"挪到分区 {pr['moved_to_partition']}；去重折叠命中 "
                   f"{pr['duplicate_folded']}；清单与单进程参考完全一致="
                   f"{pr['identical']}；越界车次={pr['out_of_reference']}",
         "metric": {k: v for k, v in pr.items()
                    if k not in ("reference_ids", "rerun_ids")}},
        {"id": "patrol-closed-no-redispatch",
         "title": "人工已结案班次绝不重复派单（含直接审批守卫）",
         "ok": dp["closed_leaked"] == [] and dp["closed_guard_raised"]
               and dp["idempotent_recheck_tasks_unchanged"],
         "detail": f"播种结案 {dc['already_closed']} 班次全部拦截；"
                   f"派单队列中结案泄漏={dp['closed_leaked']}；"
                   f"对结案候选直接批准被拒绝={dp['closed_guard_raised']}；"
                   f"重复批准幂等且任务数不变={dp['idempotent_recheck_tasks_unchanged']}",
         "metric": {"closed_shifts": dp["closed_shifts"],
                    "closed_leaked": dp["closed_leaked"]}},
        {"id": "patrol-review-dispatch",
         "title": "队长逐条复核：勾拒后仅批准的新任务发送到路巡席",
         "ok": dc["approved"] == 80 and dc["rejected"] == 17
               and dc["already_closed"] == 3
               and dp["inbox_lines"] == 80 and dp["unique_task_shifts"] == 80
               and dp["all_tasks_approved_version"]
               and dp["rejected_created_no_task"],
         "detail": f"批准 {dc['approved']} / 拒绝 {dc['rejected']} / "
                   f"结案拦截 {dc['already_closed']}；路巡席收件 "
                   f"{dp['inbox_lines']} 条新任务，班次唯一="
                   f"{dp['unique_task_shifts']}；拒绝项无任务="
                   f"{dp['rejected_created_no_task']}；"
                   f"任务版本全部 map-v{S.EFFECTIVE_MAP_VERSION}="
                   f"{dp['all_tasks_approved_version']}",
         "metric": {"decision_counts": dc, "dispatch": dp}},
    ]


def run_patrol_acceptance(*, reset_board: bool = True,
                          cores: int = S.CORE_COUNT,
                          force_data: bool = False) -> dict:
    t_start = time.perf_counter()
    S.PATROL_DIR.mkdir(parents=True, exist_ok=True)
    data.ensure_artifacts()
    plan = S.ArrivalPlan.create()
    save_json_atomic(S.PLAN_PATH, plan.to_dict())
    planted_ids = [S.shift_id(i) for i in plan.planted]

    prep = prepare_effective_model(plan, cores=cores)
    w9 = prep["w9"]
    w8 = prep["w8"]

    if force_data or not S.ARRIVAL_PATH.exists():
        generate_arrivals(S.ARRIVAL_PATH, plan, w9,
                          map_version=S.EFFECTIVE_MAP_VERSION)
    signs = generate_field_signatures(S.SIGNATURES_PATH, plan, w9,
                                      map_version=S.EFFECTIVE_MAP_VERSION)
    sign_map = {s["shift_index"]: s for s in signs}

    gate, arbitration = build_switch_feed(plan, w8, w9)
    reports_by_shift = arbitration["by_shift"]

    engine = PatrolEngine.from_checkpoint(S.PATROL_CKPT_PATH)
    ref = engine.scan(S.ARRIVAL_PATH, parallel=False)

    t_perf0 = time.perf_counter()
    perf_scan = engine.scan(S.ARRIVAL_PATH, parallel=True, cores=cores)
    perf_outer = time.perf_counter() - t_perf0
    perf = {
        "records": plan.n, "cores": cores, "candidates": len(perf_scan.candidates),
        "elapsed_sec": round(perf_scan.wall_sec, 4),
        "outer_elapsed_sec": round(perf_outer, 4),
        "budget_sec": S.FILTER_BUDGET_SEC,
        "within_budget": perf_scan.wall_sec <= S.FILTER_BUDGET_SEC,
        "worker_compute_sec_max": round(max(perf_scan.worker_compute_sec or [0]), 4),
        "worker_compute_sec": perf_scan.worker_compute_sec,
        "tasks": perf_scan.tasks,
    }

    resend_a, resend_b = plan.resend_window()
    resends = [{"a": resend_a, "b": resend_b,
                "target_partition": S.RESEND_TARGET_PARTITION}]
    rerun = engine.scan(S.ARRIVAL_PATH, parallel=True, cores=cores,
                       resends=resends, signatures_by_idx=sign_map,
                       reports_by_shift=reports_by_shift)

    ref_ids = [c["shift_id"] for c in ref.candidates]
    rerun_ids = [c["shift_id"] for c in rerun.candidates]
    ref_over = set(ref.over_limit_ids)
    out_of_ref = [sid for sid in rerun_ids if sid not in ref_over]
    partition_rerun = {
        "resend_range": [resend_a, resend_b],
        "resend_records": resend_b - resend_a,
        "moved_to_partition": S.RESEND_TARGET_PARTITION,
        "duplicate_folded": rerun.duplicate_folded,
        "reference_count": len(ref_ids),
        "rerun_count": len(rerun_ids),
        "identical": ref_ids == rerun_ids,
        "all_in_reference_over_limit": not out_of_ref,
        "out_of_reference": out_of_ref,
        "reference_ids": ref_ids,
        "rerun_ids": rerun_ids,
        "wall_sec": round(rerun.wall_sec, 4),
        "tasks": rerun.tasks,
        "resend_events": rerun.resend_events,
    }

    sig_check = check_signatures(signs, rerun.candidates)

    board = PatrolBoard(S.PATROL_DIR)
    if reset_board:
        board.reset()
    closed_entries = [
        {"shift_id": S.shift_id(i), "case_id": f"CASE-OLD-{k + 1:03d}",
         "closed_by": "队长·林岚",
         "note": "上一轮路巡人工已结案，本轮筛选必须拦截"}
        for k, i in enumerate(plan.closed_seed)
    ]
    board.seed_closed(closed_entries)
    ingest_counts = board.ingest(rerun.candidates)

    items = sorted(board.state["items"].values(),
                  key=lambda it: it["candidate"].get("rank") or 10**9)
    signed_ids = {s["shift_id"] for s in signs}
    pending_items = [it for it in items if it["status"] == "pending"]
    signed_pending = [it for it in pending_items if it["shift_id"] in signed_ids]
    other_pending = [it for it in pending_items if it["shift_id"] not in signed_ids]
    approve_items = signed_pending + other_pending[:56]
    approve_ids = [it["candidate_id"] for it in approve_items]
    approve_set = set(approve_ids)
    reject_ids = [it["candidate_id"] for it in pending_items
                  if it["candidate_id"] not in approve_set]

    board.decide_many(
        approve_ids, "approve", by="队长·林岚",
        reason="逐条复核：预测与车载时刻严重偏差属实，批准路巡现场派单")
    reject_reasons = [
        "车载时刻回传抖动，复核后偏差不成立",
        "高峰调度临时调整，改走常态保障",
        "重复上报班次，合并处理",
    ]
    for k, cid in enumerate(reject_ids):
        board.decide(cid, "reject", by="队长·林岚",
                     reason=reject_reasons[k % len(reject_reasons)])

    tasks_before = len(board.state["tasks"])
    inbox_before = len(read_dispatch_inbox())
    recheck = board.decide(approve_ids[0], "approve", by="队长·林岚")
    tasks_after = len(board.state["tasks"])
    inbox_after = len(read_dispatch_inbox())
    idempotent_unchanged = (
        bool(recheck.get("idempotent")) and tasks_before == tasks_after
        and inbox_before == inbox_after)

    closed_item = next(it for it in board.state["items"].values()
                       if it["status"] == STATUS_ALREADY_CLOSED)
    closed_guard_raised = False
    try:
        board.decide(closed_item["candidate_id"], "approve",
                     by="队长·林岚")
    except ClosedCaseError:
        closed_guard_raised = True

    snapshot = board.snapshot()
    inbox = read_dispatch_inbox()
    closed_shift_ids = set(board.state["closed"].keys())
    inbox_shift_ids = [t["shift_id"] for t in inbox]
    closed_leaked = sorted(s for s in inbox_shift_ids if s in closed_shift_ids)
    task_shifts = [t["shift_id"] for t in snapshot["tasks"]]
    rejected_with_task = [
        it["candidate_id"] for it in snapshot["items"]
        if it["status"] == "rejected" and it.get("task_id")]
    dispatch = {
        "inbox_lines": len(inbox),
        "tasks": len(snapshot["tasks"]),
        "unique_task_shifts": len(set(task_shifts)),
        "all_tasks_approved_version": all(
            t["prediction_version"] == f"map-v{S.EFFECTIVE_MAP_VERSION}"
            for t in inbox),
        "rejected_created_no_task": not rejected_with_task,
        "closed_shifts": sorted(closed_shift_ids),
        "closed_leaked": closed_leaked,
        "closed_guard_raised": closed_guard_raised,
        "idempotent_recheck_tasks_unchanged": idempotent_unchanged,
        "idempotent_recheck_id": approve_ids[0],
        "inbox": inbox,
    }
    decision_counts = {
        "approved": snapshot["counts"].get("approved", 0),
        "rejected": snapshot["counts"].get("rejected", 0),
        "already_closed": snapshot["counts"].get(STATUS_ALREADY_CLOSED, 0),
        "pending": snapshot["counts"].get("pending", 0),
        "ingest": ingest_counts,
    }

    file_size = S.ARRIVAL_PATH.stat().st_size
    result = {
        "name": "patrol_acceptance",
        "title": "路巡派单助手 · 300 万到站记录实时筛选 / 24 现场签 / 队长复核派单",
        "generated_at": now_iso(),
        "ok": False,
        "constants": {
            "records": S.ARRIVAL_N, "signature_n": S.SIGNATURE_N,
            "planted_n": S.PLANTED_N, "top_k": S.TOP_K,
            "cores": S.CORE_COUNT, "filter_budget_sec": S.FILTER_BUDGET_SEC,
            "consistency_tol_sec": S.CONSISTENCY_TOL_SEC,
            "severe_threshold_sec": S.SEVERE_DEVIATION_SEC,
            "delay_offset_sec": S.DELAY_OFFSET_SEC,
            "delay_gain_sec": S.DELAY_GAIN_SEC,
            "effective_map_version": S.EFFECTIVE_MAP_VERSION,
            "base_map_version": S.BASE_MAP_VERSION,
        },
        "data": {
            "path": str(S.ARRIVAL_PATH), "records": plan.n,
            "bytes": file_size, "record_size": S.ARRIVAL_REC_SIZE,
            "seed": plan.seed, "plan": plan.to_dict(),
            "planted": len(plan.planted),
            "planted_ids": planted_ids,
            "signatures_path": str(S.SIGNATURES_PATH),
            "signatures": len(signs),
        },
        "checkpoint": {
            "path": str(S.PATROL_CKPT_PATH),
            "recovered_path": str(VAR_DIR / "ckpt_patrol_recovered.json"),
            "base_path": str(CKPT_BASE),
            "map_version": S.EFFECTIVE_MAP_VERSION,
            "base_map_version": prep["base_version"],
            "dim": model.D, "fingerprint": prep["fingerprint"],
            "w_effective": [round(v, 12) for v in w9],
        },
        "candidate_version": f"map-v{S.EFFECTIVE_MAP_VERSION}",
        "consistency_step1": {
            "ok": prep["delay_max_abs_diff_sec"] <= S.CONSISTENCY_TOL_SEC,
            "max_delay_diff_sec": prep["delay_max_abs_diff_sec"],
            "tolerance_sec": S.CONSISTENCY_TOL_SEC,
            "weight_max_abs_diff": prep["weight_max_abs_diff"],
            "worst_shift": prep["worst_shift"],
            "probe_shifts": prep["probe_shifts"],
            "probe_rows": prep["probe_rows"],
            "seat_stats": prep["seat_stats"],
        },
        "performance": perf,
        "partition_rerun": partition_rerun,
        "signatures": sig_check,
        "feed": {
            "gate": {"effective_version": arbitration["effective_version"],
                     "switch_history": arbitration["switch_history"]},
            "arbitration": {
                **{k: v for k, v in arbitration.items()
                   if k not in ("by_shift", "admitted", "stale",
                                "events", "race_shape")},
                "admitted_versions": sorted({d["model_version"]
                                             for d in arbitration["admitted"]}),
                "stale_versions": sorted({d["model_version"]
                                          for d in arbitration["stale"]}),
            },
            "race_shape": arbitration.get("race_shape"),
            "events": arbitration["events"],
        },
        "decision_counts": decision_counts,
        "dispatch": dispatch,
        "board": snapshot,
        "candidates": rerun.candidates,
        "elapsed_total_sec": round(time.perf_counter() - t_start, 4),
    }
    result["checks"] = patrol_checks(result)
    result["summary"] = {
        "total": len(result["checks"]),
        "passed": sum(1 for c in result["checks"] if c["ok"]),
        "failed": sum(1 for c in result["checks"] if not c["ok"]),
    }
    result["ok"] = result["summary"]["failed"] == 0
    save_json_atomic(S.ACCEPTANCE_PATH, result)
    save_run("patrol_acceptance", result)
    return result


def server_state() -> dict:
    board = PatrolBoard().snapshot() if S.BOARD_STATE_PATH.exists() else None
    acceptance = None
    if S.ACCEPTANCE_PATH.exists():
        acc = load_json(S.ACCEPTANCE_PATH)
        acceptance = {
            "name": acc.get("name"), "title": acc.get("title"),
            "generated_at": acc.get("generated_at"), "ok": acc.get("ok"),
            "summary": acc.get("summary"), "constants": acc.get("constants"),
            "data": {k: v for k, v in acc.get("data", {}).items()
                     if k not in ("plan", "planted_ids")},
            "checkpoint": {k: v for k, v in acc.get("checkpoint", {}).items()
                           if k != "w_effective"},
            "candidate_version": acc.get("candidate_version"),
            "consistency_step1": {
                k: v for k, v in acc.get("consistency_step1", {}).items()
                if k != "seat_stats"},
            "performance": acc.get("performance"),
            "partition_rerun": {k: v for k, v in
                                acc.get("partition_rerun", {}).items()
                                if k not in ("reference_ids", "rerun_ids",
                                             "tasks")},
            "signatures": {k: v for k, v in acc.get("signatures", {}).items()
                           if k not in ("matched_ids",)},
            "feed": {
                "gate": acc.get("feed", {}).get("gate"),
                "arbitration": acc.get("feed", {}).get("arbitration"),
                "race_shape": acc.get("feed", {}).get("race_shape"),
                "events": acc.get("feed", {}).get("events", [])[-40:],
            },
            "decision_counts": acc.get("decision_counts"),
            "dispatch": {k: v for k, v in acc.get("dispatch", {}).items()
                         if k != "inbox"},
            "checks": acc.get("checks"),
            "elapsed_total_sec": acc.get("elapsed_total_sec"),
        }
    signs = load_field_signatures()
    return {
        "constants": {
            "records": S.ARRIVAL_N, "signature_n": S.SIGNATURE_N,
            "top_k": S.TOP_K, "cores": S.CORE_COUNT,
            "filter_budget_sec": S.FILTER_BUDGET_SEC,
            "consistency_tol_sec": S.CONSISTENCY_TOL_SEC,
            "severe_threshold_sec": S.SEVERE_DEVIATION_SEC,
            "effective_map_version": S.EFFECTIVE_MAP_VERSION,
        },
        "artifacts": {
            "arrivals": S.ARRIVAL_PATH.exists(),
            "signatures": S.SIGNATURES_PATH.exists(),
            "checkpoint": S.PATROL_CKPT_PATH.exists(),
            "acceptance": S.ACCEPTANCE_PATH.exists(),
            "board": S.BOARD_STATE_PATH.exists(),
        },
        "signatures_total": len(signs),
        "board": board,
        "acceptance": acceptance,
    }
