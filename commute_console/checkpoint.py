"""Checkpoint persistence and reconstruction.

A checkpoint is a versioned JSON document containing the model weights, the
canonical global plan, sealed-step records (immutable), published route
snapshots and optionally an unfinished half-batch with migration staging and
late receipts.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import model
from .data import BatchSpec, VAR_DIR, RUNS_DIR
from .ledger import SealedRecord
from .seats import Receipt

FORMAT = "commute-console-checkpoint/1"


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_json_atomic(path: Path, obj: dict | list) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, separators=(",", ":"))
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_json(path: Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_run(name: str, data: dict) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    return save_json_atomic(RUNS_DIR / f"{name}.json", data)


def load_run(name: str) -> dict:
    return load_json(RUNS_DIR / f"{name}.json")


def spec_from_dict(d: dict) -> BatchSpec:
    return BatchSpec(step=d["step"], start=d["start"], end=d["end"],
                     trip_ids=tuple(d.get("trip_ids", ())))


def sealed_from_dict(d: dict) -> SealedRecord:
    return SealedRecord(
        step=d["step"], theta_after=list(d["theta_after"]),
        map_version=d["map_version"], receipt_ids=list(d["receipt_ids"]),
        ranges=[tuple(r) for r in d["ranges"]],
        trip_ids=list(d.get("trip_ids", [])),
        grad_total=list(d["grad_total"]),
    )


def sealed_to_dict(rec: SealedRecord) -> dict:
    return {
        "step": rec.step,
        "theta_after": rec.theta_after,
        "map_version": rec.map_version,
        "receipt_ids": rec.receipt_ids,
        "ranges": [list(r) for r in rec.ranges],
        "trip_ids": rec.trip_ids,
        "grad_total": rec.grad_total,
    }


def make_checkpoint(*, kind: str, dataset: dict, w: list[float],
                    plan: list[BatchSpec], sealed: dict[int, SealedRecord],
                    routes: list[dict], frontier_step: int,
                    open_batch: dict | None = None,
                    extra: dict | None = None) -> dict:
    ckpt = {
        "format": FORMAT,
        "kind": kind,
        "created_at": now_iso(),
        "dataset": dataset,
        "model": {"w": list(w), "lr": model.LR, "dim": model.D},
        "frontier_step": frontier_step,
        "map_version": frontier_step,
        "plan": [b.to_dict() for b in plan],
        "sealed": [sealed_to_dict(sealed[s]) for s in sorted(sealed)],
        "routes": routes,
        "open": open_batch,
    }
    if extra:
        ckpt.update(extra)
    return ckpt


def fingerprint(ckpt: dict) -> str:
    """Stable hash of everything recovery must not mutate."""
    payload = {
        "model": ckpt["model"],
        "plan": ckpt["plan"],
        "sealed": ckpt["sealed"],
        "routes": ckpt["routes"],
        "frontier_step": ckpt["frontier_step"],
        "map_version": ckpt["map_version"],
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def immutable_view(ckpt: dict) -> dict:
    return {
        "fingerprint": fingerprint(ckpt),
        "frontier_step": ckpt["frontier_step"],
        "map_version": ckpt["map_version"],
        "sealed_steps": [s["step"] for s in ckpt["sealed"]],
        "sealed_theta_last": ckpt["sealed"][-1]["theta_after"] if ckpt["sealed"] else ckpt["model"]["w"],
    }


def open_batch_from_dict(d: dict):
    from .ledger import OpenBatch
    ob = OpenBatch(
        step=d["step"], start=d["start"], end=d["end"],
        partial_grad=list(d["partial_grad"]),
        receipts=[Receipt.from_dict(r) for r in d.get("receipts", [])],
        covered=[tuple(r) for r in d["covered"]],
        seen_receipt_ids=set(d.get("seen_receipt_ids", [])),
        staged_receipt_ids=set(d.get("staged_receipt_ids", [])),
    )
    late = [Receipt.from_dict(r) for r in d.get("late_receipts", [])]
    remaining = [tuple(r) for r in d.get("remaining", [])]
    return ob, late, remaining
