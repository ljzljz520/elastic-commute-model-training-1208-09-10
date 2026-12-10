"""指定检查点读档恢复图模型，并对 300 万条到站记录实时筛选严重偏差班次。

筛选分两层：扫描热循环只用检查点权重派生的延误查找表做
``|预测延误 - 车载实际延误|`` 比较并回收越限命中；父进程按偏差排序、
去重（重送样本可能跨分区重复）、取前 100 并挂齐版本与车载时刻证据。
"""
from __future__ import annotations

import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import model
from ..checkpoint import load_json
from ..data import partition_range
from . import schema as S
from .schema import (
    ARRIVAL_REC, ARRIVAL_REC_SIZE, build_delay_table, delay_table_index,
    predicted_delay_sec, shift_id, candidate_id, route_id_for_origin,
    arrival_iso,
)


@dataclass(frozen=True)
class PatrolCheckpoint:
    path: Path
    w: list[float]
    map_version: int
    fmt: str
    config: dict = field(default_factory=dict)
    doc: dict = field(default_factory=dict)

    def engine(self, **overrides) -> "PatrolEngine":
        cfg = dict(self.config)
        kwargs = {
            "threshold": cfg.get("severity_threshold_sec", S.SEVERE_DEVIATION_SEC),
            "top_k": cfg.get("top_k", S.TOP_K),
            "offset": cfg.get("delay_offset_sec", S.DELAY_OFFSET_SEC),
            "gain": cfg.get("delay_gain_sec", S.DELAY_GAIN_SEC),
        }
        kwargs.update(overrides)
        return PatrolEngine(list(self.w), map_version=self.map_version,
                            checkpoint_path=self.path, **kwargs)


def load_patrol_checkpoint(path: str | Path = S.PATROL_CKPT_PATH) -> PatrolCheckpoint:
    """读取路巡检查点；同时兼容控制台 commute-console-checkpoint/1 存档。"""
    path = Path(path)
    doc = load_json(path)
    fmt = str(doc.get("format", ""))
    if fmt == S.PATROL_FORMAT:
        w = list(doc["model"]["w"])
        map_version = int(doc.get("map_version", doc.get("frontier_step", 0)))
        config = dict(doc.get("patrol", {}))
        return PatrolCheckpoint(path=path, w=w, map_version=map_version,
                                 fmt=fmt, config=config, doc=doc)
    if fmt.startswith("commute-console-checkpoint"):
        w = list(doc["model"]["w"])
        map_version = int(doc.get("map_version", doc.get("frontier_step", 0)))
        return PatrolCheckpoint(path=path, w=w, map_version=map_version,
                                fmt=fmt, config=dict(doc.get("patrol", {})),
                                doc=doc)
    if "w" in doc:
        return PatrolCheckpoint(path=path, w=list(doc["w"]),
                                map_version=int(doc.get("map_version", 0)),
                                fmt=fmt or "raw-weights",
                                config=dict(doc.get("patrol", {})), doc=doc)
    raise ValueError(f"unrecognized patrol checkpoint: {path}")


def _allowed_cpus(cores: int) -> list[int]:
    try:
        allowed = sorted(os.sched_getaffinity(0))
    except AttributeError:
        return []
    return allowed[: max(1, min(cores, len(allowed)))]


def _scan_loop(path: str, a: int, b: int, table: list[float],
               threshold: float) -> list[tuple]:
    """单分区扫描内核；返回命中元组
    ``(idx, dev, o, d, hour, weekend, sched_min, actual_delay)``。"""
    hits: list[tuple] = []
    with open(path, "rb") as fh:
        fh.seek(a * ARRIVAL_REC_SIZE)
        raw = fh.read((b - a) * ARRIVAL_REC_SIZE)
    ti = table
    idx0 = a
    for k, rec in enumerate(ARRIVAL_REC.iter_unpack(raw)):
        o, d, hour, weekend, sched_min, actual_delay = rec
        pred = ti[delay_table_index(o, hour, weekend)]
        dev = pred - actual_delay
        if dev < 0:
            dev = -dev
        if dev > threshold:
            hits.append((idx0 + k, dev, o, d, hour, weekend,
                         sched_min, actual_delay))
    return hits


def _scan_worker(payload: dict) -> dict:
    cpus = payload.get("affinity_cpus")
    if cpus:
        try:
            os.sched_setaffinity(0, set(cpus))
        except OSError:
            pass
    t0 = time.perf_counter()
    hits = _scan_loop(payload["path"], payload["a"], payload["b"],
                      payload["table"], payload["threshold"])
    return {
        "tag": payload.get("tag", ""),
        "seat": payload.get("seat", 0),
        "a": payload["a"], "b": payload["b"],
        "scanned": payload["b"] - payload["a"],
        "hits": hits,
        "compute_sec": time.perf_counter() - t0,
    }


@dataclass
class ScanResult:
    hits: list[dict]
    candidates: list[dict]
    over_limit_ids: list[str]
    wall_sec: float
    parallel: bool
    cores: int
    duplicate_folded: int
    worker_compute_sec: list[float]
    tasks: list[dict]
    resend_events: list[dict] = field(default_factory=list)


class PatrolEngine:
    """读档恢复后的图模型评分器 + 300 万条记录筛选器。"""

    def __init__(self, w: list[float], map_version: int = 0,
                 checkpoint_path: str | Path | None = None,
                 *, threshold: float = S.SEVERE_DEVIATION_SEC,
                 top_k: int = S.TOP_K,
                 offset: float = S.DELAY_OFFSET_SEC,
                 gain: float = S.DELAY_GAIN_SEC):
        self.w = list(w)
        self.map_version = int(map_version)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.threshold = float(threshold)
        self.top_k = int(top_k)
        self.offset = float(offset)
        self.gain = float(gain)
        self.table = build_delay_table(self.w, self.offset, self.gain)

    @classmethod
    def from_checkpoint(cls, path: str | Path = S.PATROL_CKPT_PATH,
                        **overrides) -> "PatrolEngine":
        return load_patrol_checkpoint(path).engine(**overrides)

    def predicted_delay(self, origin: int, hour: int, weekend: int) -> float:
        return predicted_delay_sec(self.w, origin, hour, weekend,
                                   self.offset, self.gain)

    def _hit_to_candidate(self, hit: dict, rank: int,
                          signatures_by_idx: dict | None = None,
                          reports_by_shift: dict | None = None) -> dict:
        idx = hit["idx"]
        o, d = hit["origin"], hit["dest"]
        hour, weekend = hit["hour"], hit["weekend"]
        sched_min, actual_delay = hit["sched_min"], hit["actual_delay"]
        pred = self.table[delay_table_index(o, hour, weekend)]
        sid = shift_id(idx)
        sign = (signatures_by_idx or {}).get(idx)
        route = route_id_for_origin(o)
        cand = {
            "candidate_id": candidate_id(idx),
            "rank": rank,
            "shift_index": idx,
            "shift_id": sid,
            "route_id": route,
            "origin_station": o,
            "dest_station": d,
            "origin_name": model.STATIONS[o].name,
            "dest_name": model.STATIONS[d].name,
            "hour": hour,
            "weekend": weekend,
            "scheduled_arrival_at": arrival_iso(sched_min, 0),
            "predicted_delay_sec": round(pred, 3),
            "predicted_arrival_at": arrival_iso(sched_min, pred),
            "actual_delay_sec": int(actual_delay),
            "actual_arrival_at": arrival_iso(sched_min, actual_delay),
            "deviation_sec": round(hit["dev"], 3),
            "model_version": self.map_version,
            "prediction_version": f"map-v{self.map_version}",
            "checkpoint": str(self.checkpoint_path) if self.checkpoint_path else None,
            "threshold_sec": self.threshold,
            "onboard_source": "车载 GPS/ITS 实车时刻",
            "vehicle_id": sign["vehicle_id"] if sign else
            f"BUS-{route}-{10000 + model.splitmix64(idx * 0x517CC1B727220A95 + S.ARRIVAL_SEED) % 90000}",
            "onboard_record_id": sign["onboard_record_id"] if sign
            else f"OB-ARR-{idx + 1:07d}",
            "field_sign_id": sign["sign_id"] if sign else None,
        }
        if sign is not None:
            cand["field_signature"] = {
                "sign_id": sign["sign_id"],
                "field_officer": sign["field_officer"],
                "signed_at": sign["signed_at"],
                "signature": sign["signature"],
            }
        report = (reports_by_shift or {}).get(sid)
        if report is not None:
            cand["effective_prediction_report"] = {
                "report_id": report.get("report_id"),
                "model_version": report.get("model_version"),
                "generation": report.get("generation"),
                "received_seq": report.get("received_seq"),
                "report_idempotent": True,
            }
        return cand

    def _merge_hits(self, raw_results: list[dict]) -> tuple[list[dict], int]:
        """按班次索引去重（重送样本跨分区重复时只保留一条）。"""
        by_idx: dict[int, dict] = {}
        folded = 0
        for res in raw_results:
            for tup in res["hits"]:
                idx = tup[0]
                if idx in by_idx:
                    folded += 1
                    continue
                by_idx[idx] = {
                    "idx": idx, "dev": float(tup[1]), "origin": tup[2],
                    "dest": tup[3], "hour": tup[4], "weekend": tup[5],
                    "sched_min": tup[6], "actual_delay": tup[7],
                    "source_tag": res.get("tag", ""),
                }
        hits = sorted(by_idx.values(), key=lambda h: (-h["dev"], h["idx"]))
        return hits, folded

    def scan(self, path: str | Path = S.ARRIVAL_PATH, n: int | None = None,
             *, parallel: bool = True, cores: int = S.CORE_COUNT,
             resends: list[dict] | None = None,
             signatures_by_idx: dict | None = None,
             reports_by_shift: dict | None = None) -> ScanResult:
        path = Path(path)
        if n is None:
            n = path.stat().st_size // ARRIVAL_REC_SIZE
        ranges = partition_range(0, n, cores if parallel else 1)
        tasks: list[dict] = []
        for i, (a, b) in enumerate(ranges):
            tasks.append({
                "path": str(path), "a": a, "b": b,
                "table": self.table, "threshold": self.threshold,
                "tag": f"canonical-partition-{i}", "seat": i,
                "affinity_cpus": _allowed_cpus(cores) if parallel else [],
            })
        resend_events: list[dict] = []
        for rc in resends or []:
            a, b = int(rc["a"]), int(rc["b"])
            target = int(rc.get("target_partition", S.RESEND_TARGET_PARTITION))
            tasks.append({
                "path": str(path), "a": a, "b": b,
                "table": self.table, "threshold": self.threshold,
                "tag": f"resend[{a},{b})->partition-{target}",
                "seat": target,
                "affinity_cpus": _allowed_cpus(cores) if parallel else [],
            })
            resend_events.append({"range": [a, b],
                                  "moved_to_partition": target,
                                  "records": b - a})

        t0 = time.perf_counter()
        worker_sec: list[float] = []
        task_stats: list[dict] = []
        if parallel and cores > 1:
            ctx = mp.get_context("fork")
            pool = ctx.Pool(processes=min(cores, len(ranges) if not resends else cores))
            try:
                raw = pool.map(_scan_worker, tasks)
                wall = time.perf_counter() - t0
            finally:
                pool.close()
                pool.join()
        else:
            raw = [_scan_worker(t) for t in tasks]
            wall = time.perf_counter() - t0

        for r in raw:
            worker_sec.append(round(r["compute_sec"], 6))
            task_stats.append({
                "tag": r["tag"], "seat": r["seat"], "range": [r["a"], r["b"]],
                "scanned": r["scanned"], "hits": len(r["hits"]),
                "compute_sec": round(r["compute_sec"], 6),
            })

        hits, folded = self._merge_hits(raw)
        ranked = hits[: self.top_k]
        candidates = [
            self._hit_to_candidate(h, rank=i + 1,
                                   signatures_by_idx=signatures_by_idx,
                                   reports_by_shift=reports_by_shift)
            for i, h in enumerate(ranked)
        ]
        return ScanResult(
            hits=hits, candidates=candidates,
            over_limit_ids=[shift_id(h["idx"]) for h in hits],
            wall_sec=wall, parallel=parallel and cores > 1, cores=cores,
            duplicate_folded=folded, worker_compute_sec=worker_sec,
            tasks=task_stats, resend_events=resend_events,
        )


def select_from_checkpoint(checkpoint: str | Path = S.PATROL_CKPT_PATH,
                           records: str | Path = S.ARRIVAL_PATH,
                           *, cores: int = S.CORE_COUNT,
                           top_k: int = S.TOP_K) -> ScanResult:
    engine = PatrolEngine.from_checkpoint(checkpoint, top_k=top_k)
    return engine.scan(records, parallel=True, cores=cores)
