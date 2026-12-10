"""End-to-end scenario orchestration for the commute console.

Scenarios
--------
* ``build_example_base``      : train 8 global steps on example trips, save
                                the base checkpoint.
* ``run_centralized``         : continuous centralized training, steps 1..13
                                (the numerical reference).
* ``run_seat_continuation``   : read the base checkpoint with K seats and
                                continue the same global batches for 5 steps.
* ``build_half_checkpoint``   : checkpoint with a half-merged batch (step 9),
                                staged old-generation receipts + one late
                                receipt + one unprocessed shard.
* ``run_half_recovery``       : recover under K seats, inject the late
                                receipt, finish remaining samples, seal step 9
                                and continue steps 10..13.
* ``run_stress_campaign``     : 200k trips on 4 pinned cores; timed
                                recovery->first prediction (<2.5s) plus ten
                                follow-up rounds with per-seat busy proof.
* ``run_balance_check``       : 10-round seat-balance probe for any K.
"""
from __future__ import annotations

import time

from . import model
from . import data
from .checkpoint import (
    save_json_atomic, load_json, save_run, make_checkpoint,
    immutable_view, open_batch_from_dict,
    spec_from_dict, sealed_from_dict, sealed_to_dict,
)
from .data import (
    EXAMPLE_PATH, CKPT_BASE, CKPT_HALF, CKPT_STRESS_HALF, STRESS_PATH,
    load_example, build_example_plan, build_stress_campaign_plan,
    build_stress_round_plan, ensure_artifacts, partition_range,
)
from .ledger import BatchLedger, SealedBatchError, OpenBatch
from .seats import SeatPool, Receipt, seat_work_summary
from .trainer import (
    example_worker_records, run_centralized_step,
    run_seat_step_records, run_seat_step_bin,
)

BASE_STEPS = 8
CONTINUE_STEPS = 5
TOTAL_STEPS = BASE_STEPS + CONTINUE_STEPS  # 13
HALF_STEP = BASE_STEPS + 1                # 9


def _zero_w():
    return [0.0] * model.D


def _central_receipt(step, spec, grad, elapsed):
    return Receipt(
        receipt_id=f"CENTRAL-step{step:02d}", step=step, seat=-1,
        generation="central", shard_id=f"central-step{step:02d}",
        start=spec.start, end=spec.end, n=spec.size, grad=grad,
        compute_sec=elapsed, cpu_sec=elapsed)


def _step_output(step, w_after, receipts, seat_stats, elapsed, routes=None,
                 trip_ids=None, extra=None):
    out = {
        "step": step,
        "map_version": step,
        "status": "sealed",
        "n": sum(r.n for r in receipts) if receipts else None,
        "ranges": [[r.start, r.end] for r in sorted(receipts, key=lambda r: r.start)],
        "receipt_ids": [r.receipt_id for r in receipts],
        "receipts": [r.to_dict() for r in receipts],
        "seat_stats": seat_stats,
        "compute_elapsed_sec": round(elapsed, 6),
        "w_after": [round(v, 15) for v in w_after],
        "predictions": [round(v, 12) for v in model.predictions(w_after)],
        "predictions_raw": model.predictions(w_after),
        "routes": routes,
    }
    if trip_ids is not None:
        out["trip_ids"] = trip_ids
    if extra:
        out.update(extra)
    return out


def _result_meta(name, title, mode, seats, ckpt_path, extra=None):
    meta = {
        "name": name,
        "title": title,
        "mode": mode,
        "seats": seats,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    if extra:
        meta.update(extra)
    return meta


# ----------------------------------------------------------------- example

def build_example_base(trips=None, plan=None, save=True):
    ensure_artifacts()
    if trips is None:
        trips = load_example()
    if plan is None:
        plan = build_example_plan(trips)
    w = _zero_w()
    ledger = BatchLedger(plan, w)
    routes = []
    step_outputs = []
    t0 = time.perf_counter()
    for step in range(1, BASE_STEPS + 1):
        spec = ledger.plan[step]
        records = example_worker_records(trips, spec.start, spec.end)
        grad, elapsed = run_centralized_step(ledger.w, spec, records)
        rcpt = _central_receipt(step, spec, grad, elapsed)
        ledger.commit(step, grad, [rcpt], trip_ids=list(spec.trip_ids))
        rsnap = model.route_snapshot(ledger.w, step) if step % 2 == 0 else None
        if rsnap:
            routes.append(rsnap)
        step_outputs.append(_step_output(
            step, ledger.w, [rcpt], [], elapsed, routes=rsnap,
            trip_ids=list(spec.trip_ids)))
    elapsed_total = time.perf_counter() - t0
    ckpt = make_checkpoint(
        kind="example-base",
        dataset={"kind": "jsonl", "path": str(EXAMPLE_PATH), "n": len(trips),
                 "batch_size": data.EXAMPLE_BATCH, "id_scheme": "EX"},
        w=ledger.w, plan=plan, sealed=ledger.sealed, routes=routes,
        frontier_step=BASE_STEPS)
    if save:
        save_json_atomic(CKPT_BASE, ckpt)
    return ckpt, ledger, step_outputs, routes, elapsed_total


def run_centralized_reference():
    trips = load_example()
    plan = build_example_plan(trips)
    w = _zero_w()
    ledger = BatchLedger(plan, w)
    routes = []
    steps = []
    t0 = time.perf_counter()
    for step in range(1, TOTAL_STEPS + 1):
        spec = ledger.plan[step]
        records = example_worker_records(trips, spec.start, spec.end)
        grad, elapsed = run_centralized_step(ledger.w, spec, records)
        rcpt = _central_receipt(step, spec, grad, elapsed)
        ledger.commit(step, grad, [rcpt], trip_ids=list(spec.trip_ids))
        rsnap = model.route_snapshot(ledger.w, step) if step % 2 == 0 else None
        if rsnap:
            routes.append(rsnap)
        steps.append(_step_output(
            step, ledger.w, [rcpt], [], elapsed, routes=rsnap,
            trip_ids=list(spec.trip_ids)))
    elapsed_total = time.perf_counter() - t0
    audit = ledger.audit(sorted(ledger.sealed))
    result = _result_meta(
        "centralized", "集中训练参考（持续 13 步）", "centralized", 1, EXAMPLE_PATH,
        {"total_elapsed_sec": round(elapsed_total, 4),
         "initial_predictions": [round(v, 12) for v in model.predictions(_zero_w())]})
    result.update({"steps": steps, "routes": routes, "audit": audit,
                   "final_predictions": steps[-1]["predictions"]})
    save_run("centralized", result)
    return result


def _load_base_ledger():
    ckpt = load_json(CKPT_BASE)
    plan = [spec_from_dict(d) for d in ckpt["plan"]]
    sealed = {d["step"]: sealed_from_dict(d) for d in ckpt["sealed"]}
    ledger = BatchLedger(plan, list(ckpt["model"]["w"]), sealed=sealed,
                         map_version=ckpt["map_version"])
    return ckpt, plan, ledger


def run_seat_continuation(seats: int):
    ckpt, plan, ledger = _load_base_ledger()
    trips = load_example()
    initial_pred = [round(v, 12) for v in model.predictions(ledger.w)]
    pool = SeatPool(seats, generation=f"clean-switch-{seats}")
    steps_out = []
    routes = []
    t0 = time.perf_counter()
    try:
        for step in range(BASE_STEPS + 1, TOTAL_STEPS + 1):
            spec = ledger.plan[step]
            receipts, stats = run_seat_step_records(
                pool, step, spec, ledger.w, trips,
                generation=f"seat{seats}-gen")
            grad_total = ledger.merge_receipts(step, receipts)
            ledger.commit(step, grad_total, receipts, trip_ids=list(spec.trip_ids))
            rsnap = model.route_snapshot(ledger.w, step) if step % 2 == 0 else None
            if rsnap:
                routes.append(rsnap)
            steps_out.append(_step_output(
                step, ledger.w, receipts, stats,
                sum(r.compute_sec for r in receipts), routes=rsnap,
                trip_ids=list(spec.trip_ids)))
    finally:
        pool.close()
    elapsed_total = time.perf_counter() - t0
    audit = ledger.audit(sorted(ledger.sealed))
    result = _result_meta(
        f"seat{seats}", f"{seats} 席位读档续跑 5 步", "seat-continuation", seats,
        CKPT_BASE,
        {"total_elapsed_sec": round(elapsed_total, 4),
         "initial_predictions": initial_pred,
         "checkpoint_fingerprint": immutable_view(ckpt)["fingerprint"]})
    result.update({"steps": steps_out, "routes": routes, "audit": audit,
                   "final_predictions": steps_out[-1]["predictions"]})
    save_run(f"seat{seats}", result)
    return result


# ---------------------------------------------------------------- half batch

def build_half_checkpoint():
    ckpt, plan, ledger = _load_base_ledger()
    trips = load_example()
    spec = ledger.plan[HALF_STEP]
    assert spec.size == data.EXAMPLE_BATCH == 128
    # Genuine old-generation 4-seat dispatch before the scale change.
    old_pool = SeatPool(4, generation="old-4-migration")
    try:
        receipts, _stats = run_seat_step_records(
            old_pool, HALF_STEP, spec, ledger.w, trips,
            generation="old-4")
    finally:
        old_pool.close()
    receipts = sorted(receipts, key=lambda r: r.start)
    staged = receipts[0:2]   # 64 trips merged & persisted during migration
    late = receipts[2]        # old seat-2 receipt arrives after teardown
    remaining = (receipts[3].start, receipts[3].end)  # 32 trips never acknowledged

    partial = [0.0] * model.D
    covered = []
    seen = []
    staged_ids = []
    for r in staged:
        for j in range(model.D):
            partial[j] += r.grad[j]
        covered.append([r.start, r.end])
        seen.append(r.receipt_id)
        staged_ids.append(r.receipt_id)

    open_batch = {
        "step": HALF_STEP,
        "start": spec.start,
        "end": spec.end,
        "partial_grad": partial,
        "receipts": [r.to_dict() for r in staged],
        "covered": covered,
        # Only folded (staged) receipts are known-seen. The delayed receipt is
        # persisted separately in late_receipts and must be accepted on first
        # injection during recovery; pre-seeding its id would swallow it.
        "seen_receipt_ids": list(seen),
        "staged_receipt_ids": staged_ids,
        "late_receipts": [late.to_dict()],
        "late_receipt_ids": [late.receipt_id],
        "remaining": [[remaining[0], remaining[1]]],
        "old_seats": 4,
        "old_generation": "old-4",
        "note": "Half-merged batch at seat-scale change; staged receipts persisted "
                "in migration state; one old-generation receipt is delayed.",
    }
    half = dict(ckpt)
    half["kind"] = "example-half"
    half["created_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")
    half["open"] = open_batch
    half["migration"] = {
        "old_seats": 4, "new_seats_planned": [2, 3],
        "staged_trips": sum(r.n for r in staged),
        "late_trips": late.n,
        "remaining_trips": remaining[1] - remaining[0],
        "state_included_in_recovery_budget": True,
    }
    save_json_atomic(CKPT_HALF, half)
    return half


def _dispatch_missing_bin_or_records(pool, ob: OpenBatch, kind: str, trips,
                                     store_path, w, generation, step):
    """Dispatch every still-missing range across the current seats."""
    tasks = []
    fresh_receipts = []
    for range_index, (a, b) in enumerate(ob.missing_ranges()):
        sub_ranges = partition_range(a, b, pool.seats)
        for i, (sa, sb) in enumerate(sub_ranges):
            seat = i
            rid = f"R-REC-step{step}-{generation}-range{range_index}-seat{seat}-[{sa},{sb})"
            if kind == "records":
                recs = example_worker_records(trips, sa, sb)
                from .seats import make_record_task
                task = make_record_task(step, seat, generation,
                                        f"miss{range_index}-shard{i}", sa, sb,
                                        recs, w, receipt_id=rid)
            else:
                from .seats import make_bin_task
                task = make_bin_task(step, seat, generation,
                                     f"miss{range_index}-shard{i}", sa, sb,
                                     store_path, w, receipt_id=rid)
            tasks.append(task)
    if not tasks:
        return []
    return pool.compute_shards(tasks)


def run_half_recovery(seats: int, inject_duplicate: bool = True):
    ckpt = load_json(CKPT_HALF)
    sealed_prefix_before = [dict(s) for s in ckpt["sealed"][:BASE_STEPS]]
    routes_before = [dict(r) for r in ckpt["routes"]]
    plan = [spec_from_dict(d) for d in ckpt["plan"]]
    sealed = {d["step"]: sealed_from_dict(d) for d in ckpt["sealed"]}
    ledger = BatchLedger(plan, list(ckpt["model"]["w"]), sealed=sealed,
                         map_version=ckpt["map_version"])
    trips = load_example()
    ob, late_receipts, _remaining = open_batch_from_dict(ckpt["open"])

    events = []
    t0 = time.perf_counter()
    pool = SeatPool(seats, generation=f"half-recovery-{seats}")
    late_injected = []
    late_accepted = []
    duplicate_ignored = 0
    try:
        # 1) Inject late receipts from the pre-change worker generation.
        for lr in late_receipts:
            accepted = ob.add_receipt(lr)
            events.append({"type": "late_receipt", "receipt_id": lr.receipt_id,
                           "range": [lr.start, lr.end], "accepted": accepted,
                           "generation": lr.generation})
            late_injected.append(lr.receipt_id)
            if accepted:
                late_accepted.append(lr.receipt_id)
            if inject_duplicate:
                # Re-delivery of the same delayed receipt must be idempotent.
                again = ob.add_receipt(lr)
                if again is False:
                    duplicate_ignored += 1
                    events.append({"type": "duplicate_receipt_ignored",
                                   "receipt_id": lr.receipt_id})
        # 2) Complete the genuinely missing samples with the new seat count.
        fresh = _dispatch_missing_bin_or_records(
            pool, ob, "records", trips, None, ledger.w,
            generation=f"new-{seats}", step=HALF_STEP)
        fresh_added = []
        for r in fresh:
            assert ob.add_receipt(r), f"fresh receipt {r.receipt_id} rejected"
            fresh_added.append(r.receipt_id)
            events.append({"type": "fresh_shard", "receipt_id": r.receipt_id,
                           "seat": r.seat, "range": [r.start, r.end], "trips": r.n})
        if not ob.is_complete():
            raise RuntimeError(f"half batch {HALF_STEP} still incomplete: {ob.missing_ranges()}")
        # 3) Merge + seal the half batch exactly once (optimizer + map version).
        grad_total = ledger.merge_receipts(HALF_STEP, ob.receipts)
        rec9 = ledger.commit(HALF_STEP, grad_total, ob.receipts,
                             trip_ids=list(ledger.plan[HALF_STEP].trip_ids))
        events.append({"type": "sealed", "step": HALF_STEP,
                       "map_version": ledger.map_version,
                       "receipts": [r.receipt_id for r in ob.receipts]})
        step_outputs = [_step_output(
            HALF_STEP, ledger.w, ob.receipts,
            seat_work_summary(ob.receipts),
            sum(r.compute_sec for r in ob.receipts),
            trip_ids=list(ledger.plan[HALF_STEP].trip_ids),
            extra={"recovery_role": "half-batch-merge"})]
        routes = []
        # 4) Continue the same global sequence for steps 10..13 under K seats.
        for step in range(HALF_STEP + 1, TOTAL_STEPS + 1):
            spec = ledger.plan[step]
            receipts, stats = run_seat_step_records(
                pool, step, spec, ledger.w, trips,
                generation=f"half-new-{seats}")
            grad_total = ledger.merge_receipts(step, receipts)
            ledger.commit(step, grad_total, receipts, trip_ids=list(spec.trip_ids))
            rsnap = model.route_snapshot(ledger.w, step) if step % 2 == 0 else None
            if rsnap:
                routes.append(rsnap)
            step_outputs.append(_step_output(
                step, ledger.w, receipts, stats,
                sum(r.compute_sec for r in receipts), routes=rsnap,
                trip_ids=list(spec.trip_ids)))
    finally:
        pool.close()
    elapsed_total = time.perf_counter() - t0
    audit = ledger.audit(sorted(ledger.sealed))

    # 5) Persist the advanced checkpoint and prove the sealed prefix is intact.
    recovered_ckpt = make_checkpoint(
        kind=f"example-half-recovered-{seats}",
        dataset=ckpt["dataset"], w=ledger.w, plan=plan, sealed=ledger.sealed,
        routes=ckpt["routes"] + routes, frontier_step=TOTAL_STEPS)
    recovered_path = data.VAR_DIR / f"ckpt_half_recovered_seats{seats}.json"
    save_json_atomic(recovered_path, recovered_ckpt)
    sealed_prefix_after = [sealed_to_dict(ledger.sealed[s]) for s in range(1, BASE_STEPS + 1)]
    sealed_prefix_unchanged = sealed_prefix_after == sealed_prefix_before
    routes_prefix_unchanged = recovered_ckpt["routes"][:len(routes_before)] == routes_before

    # 6) The sealed frontier must reject another optimizer/map advance.
    reseal_guard_ok = False
    try:
        ledger.commit(BASE_STEPS, [0.0] * model.D, [], trip_ids=[])
    except SealedBatchError:
        reseal_guard_ok = True

    result = _result_meta(
        f"half{seats}", f"半批存点恢复（{seats} 席，含迟交回执）",
        "half-recovery", seats, CKPT_HALF,
        {"total_elapsed_sec": round(elapsed_total, 4),
         "recovery": {
             "late_receipt_ids": late_injected,
             "late_accepted_ids": late_accepted,
             "duplicate_deliveries_ignored": duplicate_ignored,
             "staged_receipt_ids": ckpt["open"]["staged_receipt_ids"],
             "fresh_receipt_ids": fresh_added,
             "sealed_prefix_unchanged": sealed_prefix_unchanged,
             "routes_prefix_unchanged": routes_prefix_unchanged,
             "reseal_guard_ok": reseal_guard_ok,
             "recovered_checkpoint": str(recovered_path),
             "events": events,
         }})
    result.update({"steps": step_outputs, "routes": routes, "audit": audit,
                   "final_predictions": step_outputs[-1]["predictions"]})
    save_run(f"half{seats}", result)
    return result


# ---------------------------------------------------------------- stress

def build_stress_half_checkpoint():
    ensure_artifacts()
    if not STRESS_PATH.exists():
        data.generate_stress_bin()
    plan = build_stress_campaign_plan()
    spec = plan[0]  # step 1: [0, 20000)
    w = _zero_w()
    old_pool = SeatPool(4, generation="stress-old-4")
    try:
        receipts, _stats = run_seat_step_bin(
            old_pool, 1, spec, w, STRESS_PATH, generation="old-4")
    finally:
        old_pool.close()
    receipts = sorted(receipts, key=lambda r: r.start)
    assert len(receipts) == 4 and all(r.n == 5000 for r in receipts)
    staged = receipts[0:2]
    late = receipts[2]
    remaining = (receipts[3].start, receipts[3].end)
    partial = [0.0] * model.D
    covered, seen, staged_ids = [], [], []
    for r in staged:
        for j in range(model.D):
            partial[j] += r.grad[j]
        covered.append([r.start, r.end])
        seen.append(r.receipt_id)
        staged_ids.append(r.receipt_id)
    open_batch = {
        "step": 1, "start": spec.start, "end": spec.end,
        "partial_grad": partial,
        "receipts": [r.to_dict() for r in staged],
        "covered": covered,
        # Only folded (staged) receipts are known-seen. The delayed receipt is
        # persisted separately in late_receipts and must be accepted on first
        # injection during recovery; pre-seeding its id would swallow it.
        "seen_receipt_ids": list(seen),
        "staged_receipt_ids": staged_ids,
        "late_receipts": [late.to_dict()],
        "late_receipt_ids": [late.receipt_id],
        "remaining": [[remaining[0], remaining[1]]],
        "old_seats": 4, "old_generation": "old-4",
        "note": "200k stress migration checkpoint: half of round 1 merged.",
    }
    ckpt = make_checkpoint(
        kind="stress-half",
        dataset={"kind": "bin", "path": str(STRESS_PATH), "n": data.STRESS_N,
                 "record": "<BBBB", "record_size": data.STRESS_REC_SIZE},
        w=w, plan=plan, sealed={}, routes=[], frontier_step=0,
        open_batch=open_batch,
        extra={"migration": {"old_seats": 4, "staged_trips": 10000,
                             "late_trips": 5000, "remaining_trips": 5000,
                             "state_included_in_recovery_budget": True}})
    save_json_atomic(CKPT_STRESS_HALF, ckpt)
    return ckpt


def _recover_stress_round(ckpt, seats, affinity_cpus=None, pool=None):
    """Reconcile the half stress batch and emit the first prediction.

    The caller owns the timing boundary (which includes checkpoint read and
    pool startup) and the pool lifecycle.
    """
    t0 = time.perf_counter()
    plan = [spec_from_dict(d) for d in ckpt["plan"]]
    ledger = BatchLedger(plan, list(ckpt["model"]["w"]))
    ob, late_receipts, _rem = open_batch_from_dict(ckpt["open"])
    own_pool = None
    if pool is None:
        pool = SeatPool(seats, affinity_cpus=affinity_cpus,
                        generation=f"stress-recovery-{seats}")
        own_pool = pool
    late_accepted: list[str] = []
    duplicate_ignored = 0
    try:
        for lr in late_receipts:
            if ob.add_receipt(lr):
                late_accepted.append(lr.receipt_id)
            # Re-delivery of the same pre-change receipt must be idempotent.
            if not ob.add_receipt(lr):
                duplicate_ignored += 1
        fresh = _dispatch_missing_bin_or_records(
            pool, ob, "bin", None, STRESS_PATH, ledger.w,
            generation=f"new-{seats}", step=1)
        for r in fresh:
            assert ob.add_receipt(r), f"fresh receipt {r.receipt_id} rejected"
        complete = ob.is_complete()
        grad_total = ledger.merge_receipts(1, ob.receipts)
        ledger.commit(1, grad_total, ob.receipts)
        predictions = model.predictions(ledger.w)
    finally:
        if own_pool is not None:
            own_pool.close()
    reconcile_sec = time.perf_counter() - t0
    return {
        "reconcile_sec": reconcile_sec,
        "complete": complete,
        "predictions": [round(v, 12) for v in predictions],
        "w_after": [round(v, 15) for v in ledger.w],
        "receipts": ob.receipts,
        "ledger": ledger,
        "fresh": fresh,
        "late": late_receipts,
        "late_accepted": late_accepted,
        "duplicate_ignored": duplicate_ignored,
    }


def run_stress_recovery_only(seats: int = 4, cores: int | None = 4):
    """Standalone timed recovery command: trigger -> first full prediction."""
    ensure_artifacts()
    if not CKPT_STRESS_HALF.exists():
        build_stress_half_checkpoint()
    t_start = time.perf_counter()
    ckpt = load_json(CKPT_STRESS_HALF)
    cpus = list(range(cores)) if cores else None
    pool = SeatPool(seats, affinity_cpus=cpus,
                    generation=f"stress-recovery-only-{seats}")
    try:
        rec = _recover_stress_round(ckpt, seats, pool=pool)
    finally:
        pool.close()
    elapsed = time.perf_counter() - t_start
    result = {
        "name": "stress_recovery", "seats": seats, "cores_emulated": cores,
        "elapsed_sec": round(elapsed, 4),
        "reconcile_sec": round(rec["reconcile_sec"], 4),
        "budget_sec": 2.5, "within_budget": elapsed < 2.5,
        "complete": rec["complete"],
        "predictions": rec["predictions"],
        "recovery_seat_stats": seat_work_summary(rec["fresh"]),
        "receipts": [r.to_dict() for r in rec["receipts"]],
        "late_receipt_ids": [r.receipt_id for r in rec["late"]],
        "late_accepted_ids": rec["late_accepted"],
        "duplicate_deliveries_ignored": rec["duplicate_ignored"],
        "staged_receipt_count": len(ckpt["open"].get("staged_receipt_ids", [])),
        "audit": rec["ledger"].audit(sorted(rec["ledger"].sealed)),
    }
    save_run("stress_recovery", result)
    return result


def run_stress_campaign(seats: int = 4, cores: int | None = 4):
    ensure_artifacts()
    if not CKPT_STRESS_HALF.exists():
        build_stress_half_checkpoint()
    cpus = list(range(cores)) if cores else None
    # Timed boundary: trigger recovery -> checkpoint read -> pool startup ->
    # staged/late reconciliation -> seal -> first 32-station prediction.
    t_rec = time.perf_counter()
    ckpt = load_json(CKPT_STRESS_HALF)
    pool = SeatPool(seats, affinity_cpus=cpus, generation=f"stress-campaign-{seats}")
    try:
        rec = _recover_stress_round(ckpt, seats, pool=pool)
    except BaseException:
        pool.close()
        raise
    recovery_sec = time.perf_counter() - t_rec

    plan = rec["ledger"].plan
    ledger = rec["ledger"]
    round_reports = []
    t_rounds = time.perf_counter()
    try:
        for step in range(2, data.STRESS_FOLLOW_ROUNDS + 2):  # steps 2..11 = 10 rounds
            spec = plan[step]
            receipts, stats = run_seat_step_bin(
                pool, step, spec, ledger.w, STRESS_PATH,
                generation=f"stress-round-{step}")
            grad_total = ledger.merge_receipts(step, receipts)
            ledger.commit(step, grad_total, receipts)
            round_reports.append({
                "round": step - 1, "step": step,
                "start": spec.start, "end": spec.end, "trips": spec.size,
                "seat_stats": stats,
                "all_seats_busy": all(s["busy"] for s in stats) and len(stats) == seats,
                "max_min_trips_ratio": round(
                    max(s["trips"] for s in stats) / max(1, min(s["trips"] for s in stats)), 4),
                "elapsed_sec": round(sum(r.compute_sec for r in receipts), 6),
            })
    finally:
        pool.close()
    rounds_elapsed = time.perf_counter() - t_rounds
    audit = ledger.audit(sorted(ledger.sealed))

    all_busy = all(r["all_seats_busy"] for r in round_reports)
    per_seat_totals = {}
    for r in round_reports:
        for s in r["seat_stats"]:
            t = per_seat_totals.setdefault(s["seat"], {"trips": 0, "compute_sec": 0.0, "rounds": 0})
            t["trips"] += s["trips"]
            t["compute_sec"] += s["compute_sec"]
            t["rounds"] += 1
    recovery_seat_stats = seat_work_summary(rec["fresh"])
    migration = ckpt.get("migration", {})
    staged_count = len(ckpt["open"].get("staged_receipt_ids", []))
    result = _result_meta(
        "stress", "20 万条行程 / 4 核恢复计时 + 10 轮席位负载",
        "stress-campaign", seats, CKPT_STRESS_HALF,
        {"cores_emulated": cores,
         "recovery": {
             "elapsed_sec": round(recovery_sec, 4),
             "reconcile_sec": round(rec["reconcile_sec"], 4),
             "budget_sec": 2.5,
             "within_budget": recovery_sec < 2.5,
             "complete": rec["complete"],
             "predictions": rec["predictions"],
             # New-seat work only: the genuinely missing tail shards.
             "recovery_seat_stats": recovery_seat_stats,
             # Full reconciled step-1 receipt chain (staged + late + fresh).
             "receipts": [r.to_dict() for r in rec["receipts"]],
             "staged_receipt_count": staged_count,
             "late_receipt_ids": [r.receipt_id for r in rec["late"]],
             "late_accepted_ids": rec["late_accepted"],
             "duplicate_deliveries_ignored": rec["duplicate_ignored"],
             "fresh_receipt_ids": [r.receipt_id for r in rec["fresh"]],
             "staged_trips": migration.get("staged_trips", 10000),
             "late_trips": migration.get("late_trips", 5000),
             "fresh_trips": migration.get("remaining_trips", 5000),
         },
         "follow_rounds": round_reports,
         "follow_rounds_elapsed_sec": round(rounds_elapsed, 4),
         "all_seats_busy_every_round": all_busy,
         "per_seat_totals": {str(k): v for k, v in sorted(per_seat_totals.items())},
         "audit": audit,
         "total_trips_accounted": audit["trips_consumed"]})
    save_run("stress", result)
    return result


def run_balance_check(seats: int, rounds: int = 10):
    """Independent 10-round probe over the natural 10x20k plan."""
    ensure_artifacts()
    plan = build_stress_round_plan(rounds=rounds, size=data.STRESS_N // rounds)
    w = _zero_w()
    ledger = BatchLedger(plan, w)
    pool = SeatPool(seats, generation=f"balance-{seats}")
    reports = []
    try:
        for spec in plan:
            receipts, stats = run_seat_step_bin(
                pool, spec.step, spec, ledger.w, STRESS_PATH,
                generation=f"balance-{seats}")
            grad_total = ledger.merge_receipts(spec.step, receipts)
            ledger.commit(spec.step, grad_total, receipts)
            reports.append({
                "round": spec.step, "trips": spec.size,
                "seat_stats": stats,
                "all_seats_busy": all(s["busy"] for s in stats) and len(stats) == seats,
                "max_min_trips_ratio": round(
                    max(s["trips"] for s in stats) / max(1, min(s["trips"] for s in stats)), 4),
            })
    finally:
        pool.close()
    audit = ledger.audit(sorted(ledger.sealed))
    result = {
        "name": f"balance{seats}", "seats": seats, "rounds": rounds,
        "rounds_detail": reports,
        "all_seats_busy_every_round": all(r["all_seats_busy"] for r in reports),
        "audit_ok": audit["ok"], "trips": audit["trips_consumed"],
        "per_seat_totals": {},
    }
    totals = {}
    for r in reports:
        for s in r["seat_stats"]:
            t = totals.setdefault(s["seat"], {"trips": 0, "compute_sec": 0.0})
            t["trips"] += s["trips"]
            t["compute_sec"] = round(t["compute_sec"] + s["compute_sec"], 6)
    result["per_seat_totals"] = {str(k): v for k, v in sorted(totals.items())}
    save_run(f"balance{seats}", result)
    return result


# ------------------------------------------------------- interactive live run

class LiveCampaign:
    """Server-side stateful 10-round campaign with resizable seat pool."""

    def __init__(self):
        self.plan = build_stress_round_plan()
        self.w = _zero_w()
        self.ledger = BatchLedger(self.plan, self.w)
        self.pool: SeatPool | None = None
        self.seats = 0
        self.rounds_done = 0
        self.rounds: list[dict] = []
        self.running = False

    def start(self, seats: int):
        self.close()
        self.seats = seats
        self.pool = SeatPool(seats, generation=f"live-{seats}")
        self.rounds_done = 0
        self.rounds = []
        self.w = _zero_w()
        self.ledger = BatchLedger(self.plan, self.w)
        return self.status()

    def resize(self, seats: int):
        if seats == self.seats and self.pool is not None:
            return self.status()
        if self.pool is not None:
            self.pool.close()
        self.seats = seats
        self.pool = SeatPool(seats, generation=f"live-{seats}-resize")
        return self.status()

    def run_round(self, seats: int | None = None):
        if seats is not None and seats != self.seats:
            self.resize(seats)
        if self.pool is None:
            self.start(seats or 4)
        spec = self.plan[self.rounds_done]
        receipts, stats = run_seat_step_bin(
            self.pool, spec.step, spec, self.ledger.w, STRESS_PATH,
            generation=f"live-round-{spec.step}")
        grad_total = self.ledger.merge_receipts(spec.step, receipts)
        self.ledger.commit(spec.step, grad_total, receipts)
        self.rounds_done += 1
        report = {
            "round": spec.step, "start": spec.start, "end": spec.end,
            "trips": spec.size, "seat_stats": stats,
            "all_seats_busy": all(s["busy"] for s in stats) and len(stats) == self.seats,
            "predictions": [round(v, 12) for v in model.predictions(self.ledger.w)],
        }
        self.rounds.append(report)
        return report

    def run_all(self, seats: int | None = None):
        if seats is not None:
            self.start(seats)
        out = []
        while self.rounds_done < len(self.plan):
            out.append(self.run_round())
        return out

    def status(self):
        return {
            "seats": self.seats, "rounds_done": self.rounds_done,
            "total_rounds": len(self.plan), "rounds": self.rounds,
            "all_busy": all(r["all_seats_busy"] for r in self.rounds),
            "audit": self.ledger.audit(sorted(self.ledger.sealed)) if self.rounds_done else None,
        }

    def close(self):
        if self.pool is not None:
            self.pool.close()
            self.pool = None


LIVE = LiveCampaign()
