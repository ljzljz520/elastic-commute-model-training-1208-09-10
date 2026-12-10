"""Seat (worker-process) pool with shard dispatch and receipt accounting.

A "seat" is one OS worker process.  Each global batch is split into contiguous
shards — one per selected seat — and every shard returns a signed receipt
containing its exact index range, trip count, partial gradient and real busy
timings.  Receipts are the unit used by the ledger for exactly-once merge.
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field

from . import model


@dataclass
class Receipt:
    receipt_id: str
    step: int
    seat: int
    generation: str
    shard_id: str
    start: int
    end: int
    n: int
    grad: list[float]
    compute_sec: float = 0.0
    cpu_sec: float = 0.0
    duplicate_of: str | None = None

    def to_dict(self) -> dict:
        return {
            "receipt_id": self.receipt_id,
            "step": self.step,
            "seat": self.seat,
            "generation": self.generation,
            "shard_id": self.shard_id,
            "start": self.start,
            "end": self.end,
            "n": self.n,
            "grad": [round(v, 12) for v in self.grad],
            "compute_sec": round(self.compute_sec, 6),
            "cpu_sec": round(self.cpu_sec, 6),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Receipt":
        return cls(
            receipt_id=d["receipt_id"], step=d["step"], seat=d["seat"],
            generation=d["generation"], shard_id=d["shard_id"],
            start=d["start"], end=d["end"], n=d["n"], grad=list(d["grad"]),
            compute_sec=d.get("compute_sec", 0.0), cpu_sec=d.get("cpu_sec", 0.0),
        )


def _worker_compute(payload: dict) -> dict:
    """Top-level worker entry point (must be picklable for fork pools)."""
    w = payload["w"]
    start = payload["start"]
    end = payload["end"]
    if payload["kind"] == "records":
        records = payload["records"]  # list of (idx, origin, hour, weekend)
        stream = iter(records)
    elif payload["kind"] == "bin":
        from .data import read_bin_records
        stream = read_bin_records(str(payload["store_path"]), start, end)
    else:
        raise ValueError(f"unknown payload kind {payload['kind']!r}")

    t0 = time.perf_counter()
    c0 = time.process_time()
    grad = model.accumulate_gradient(w, stream)
    compute_sec = time.perf_counter() - t0
    cpu_sec = time.process_time() - c0
    return {
        "receipt_id": payload["receipt_id"],
        "step": payload["step"],
        "seat": payload["seat"],
        "generation": payload["generation"],
        "shard_id": payload["shard_id"],
        "start": start,
        "end": end,
        "n": end - start if payload["kind"] == "bin" else len(payload["records"]),
        "grad": grad,
        "compute_sec": compute_sec,
        "cpu_sec": cpu_sec,
    }


class SeatPool:
    """Fixed-size process pool representing the currently selected seats."""

    def __init__(self, seats: int, affinity_cpus=None, generation: str = "live"):
        if seats < 1:
            raise ValueError("seat count must be >= 1")
        self.seats = seats
        self.generation = generation
        if affinity_cpus is not None:
            allowed = sorted(os.sched_getaffinity(0))
            cpus = [c for c in affinity_cpus if c in allowed]
            if not cpus:
                cpus = allowed[: max(1, min(seats, len(allowed)))]
            os.sched_setaffinity(0, set(cpus))
        ctx = mp.get_context("fork")
        self._pool = ctx.Pool(processes=seats)

    def compute_shards(self, tasks: list[dict]) -> list[Receipt]:
        if not tasks:
            return []
        raw = self._pool.map(_worker_compute, tasks)
        return [Receipt(
            receipt_id=r["receipt_id"], step=r["step"], seat=r["seat"],
            generation=r["generation"], shard_id=r["shard_id"],
            start=r["start"], end=r["end"], n=r["n"], grad=r["grad"],
            compute_sec=r["compute_sec"], cpu_sec=r["cpu_sec"],
        ) for r in raw]

    def close(self):
        try:
            self._pool.close()
            self._pool.join()
        except Exception:
            self._pool.terminate()

    def terminate(self):
        self._pool.terminate()
        self._pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def make_record_task(step, seat, generation, shard_index, start, end,
                     records, w, receipt_id=None) -> dict:
    return {
        "kind": "records",
        "w": list(w),
        "step": step,
        "seat": seat,
        "generation": generation,
        "shard_id": f"step{step}-shard{shard_index}-seat{seat}",
        "start": start,
        "end": end,
        "records": records,
        "receipt_id": receipt_id or f"R-step{step}-gen{generation}-seat{seat}-{shard_index}",
    }


def make_bin_task(step, seat, generation, shard_index, start, end,
                  store_path, w, receipt_id=None) -> dict:
    return {
        "kind": "bin",
        "w": list(w),
        "step": step,
        "seat": seat,
        "generation": generation,
        "shard_id": f"step{step}-shard{shard_index}-seat{seat}",
        "start": start,
        "end": end,
        "store_path": str(store_path),
        "receipt_id": receipt_id or f"R-step{step}-gen{generation}-seat{seat}-{shard_index}",
    }


def seat_work_summary(receipts: list[Receipt]) -> list[dict]:
    """Per-seat busy accounting for one round."""
    by_seat: dict[int, dict] = {}
    for r in receipts:
        s = by_seat.setdefault(r.seat, {
            "seat": r.seat, "receipts": 0, "trips": 0,
            "compute_sec": 0.0, "cpu_sec": 0.0, "ranges": []})
        s["receipts"] += 1
        s["trips"] += r.n
        s["compute_sec"] += r.compute_sec
        s["cpu_sec"] += r.cpu_sec
        s["ranges"].append([r.start, r.end])
    out = []
    for seat in sorted(by_seat):
        s = by_seat[seat]
        s["compute_sec"] = round(s["compute_sec"], 6)
        s["cpu_sec"] = round(s["cpu_sec"], 6)
        s["busy"] = s["trips"] > 0 and s["compute_sec"] > 0.0
        out.append(s)
    return out
