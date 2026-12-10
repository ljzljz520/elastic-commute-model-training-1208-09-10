"""Step runners shared by centralized reference and seat-parallel runs."""
from __future__ import annotations

import time

from . import model
from .data import BatchSpec, partition_range
from .seats import SeatPool, make_record_task, make_bin_task, seat_work_summary
from .ledger import BatchLedger


def example_worker_records(trips, a: int, b: int):
    """Convert example trip tuples to worker ``(idx, origin, hour, weekend)``."""
    return [(t[0], t[2], t[4], t[5]) for t in trips[a:b]]


def run_centralized_step(w, spec: BatchSpec, records) -> tuple[list[float], float]:
    t0 = time.perf_counter()
    grad = model.accumulate_gradient(w, records)
    return grad, time.perf_counter() - t0


def run_seat_step_records(pool: SeatPool, step: int, spec: BatchSpec, w,
                          trips, generation: str):
    """Dispatch one global step over example trips; return receipts + stats."""
    ranges = partition_range(spec.start, spec.end, pool.seats)
    tasks = []
    for i, (a, b) in enumerate(ranges):
        recs = example_worker_records(trips, a, b)
        tasks.append(make_record_task(
            step=step, seat=i, generation=generation, shard_index=i,
            start=a, end=b, records=recs, w=w))
    receipts = pool.compute_shards(tasks)
    return receipts, seat_work_summary(receipts)


def run_seat_step_bin(pool: SeatPool, step: int, spec: BatchSpec, w,
                      store_path, generation: str):
    """Dispatch one global step over the compact binary store."""
    ranges = partition_range(spec.start, spec.end, pool.seats)
    tasks = []
    for i, (a, b) in enumerate(ranges):
        tasks.append(make_bin_task(
            step=step, seat=i, generation=generation, shard_index=i,
            start=a, end=b, store_path=store_path, w=w))
    receipts = pool.compute_shards(tasks)
    return receipts, seat_work_summary(receipts)


def trip_ids_for_spec(spec: BatchSpec, trips=None) -> list[str]:
    if spec.trip_ids:
        return list(spec.trip_ids)
    if trips is not None:
        return [trips[i][1] for i in range(spec.start, spec.end)]
    from .data import stress_trip_id
    return [stress_trip_id(i) for i in range(spec.start, spec.end)]


def snapshot_step(ledger: BatchLedger, step: int, w_after: list[float],
                 receipts, seat_stats, elapsed: float,
                 trip_ids=None, routes=None, extra=None) -> dict:
    pred = model.predictions(w_after)
    out = {
        "step": step,
        "map_version": step,
        "status": "sealed",
        "n": ledger.plan[step].size,
        "ranges": [[r.start, r.end] for r in sorted(receipts, key=lambda r: r.start)]
        if receipts else [[ledger.plan[step].start, ledger.plan[step].end]],
        "receipt_ids": [r.receipt_id for r in receipts],
        "receipts": [r.to_dict() for r in receipts],
        "seat_stats": seat_stats,
        "compute_elapsed_sec": round(elapsed, 6),
        "w_after": [round(v, 15) for v in w_after],
        "predictions": [round(v, 12) for v in pred],
        "routes": routes,
    }
    if trip_ids is not None:
        out["trip_ids"] = trip_ids
    if extra:
        out.update(extra)
    return out
