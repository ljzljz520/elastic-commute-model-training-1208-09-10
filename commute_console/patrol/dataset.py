"""300 万条到站记录紧凑库与 24 张独立现场签的确定性生成/读取。"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from ..checkpoint import save_json_atomic
from . import schema as S
from .schema import (
    ARRIVAL_REC, ARRIVAL_PATH, SIGNATURES_PATH, ArrivalPlan,
    arrival_context, anomaly_seconds, predicted_delay_sec, shift_id,
    route_id_for_origin, arrival_iso, canonical_json_hash, OFFICERS,
    SERVICE_DATE, SIGNATURE_N,
)


def generate_arrivals(path: Path = ARRIVAL_PATH,
                      plan: ArrivalPlan | None = None,
                      calib_w: list[float] | None = None,
                      map_version: int = S.EFFECTIVE_MAP_VERSION,
                      ) -> Path:
    """生成定长 8 字节到站库。

    正常班次的车载实际延误围绕恢复图模型的预测加确定性观测噪声；
    ``plan.planted`` 中的 100 个班次额外叠加 300..720 秒的真实严重偏差，
    因而用有效版本评分时恰好只有这 100 条越过严重阈值。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = plan or ArrivalPlan.create()
    if calib_w is None:
        from ..data import CKPT_BASE
        from ..checkpoint import load_json
        if CKPT_BASE.exists():
            calib_w = list(load_json(CKPT_BASE)["model"]["w"])
        else:
            calib_w = list(S.model.W_TRUE)
    planted = set(plan.planted)

    tmp = path.with_suffix(path.suffix + ".tmp")
    buf = bytearray()
    with tmp.open("wb") as fh:
        for idx in range(plan.n):
            ctx = arrival_context(idx, plan.seed)
            pred = predicted_delay_sec(calib_w, ctx.origin, ctx.hour,
                                       ctx.weekend)
            actual = round(pred + ctx.noise_sec)
            if idx in planted:
                actual += anomaly_seconds(idx)
            if not (-32768 <= actual <= 32767):
                raise OverflowError(f"actual_delay {actual} out of i16 at {idx}")
            buf += ARRIVAL_REC.pack(
                ctx.origin, ctx.destination, ctx.hour, ctx.weekend,
                ctx.scheduled_minute, int(actual))
            if len(buf) >= 1 << 20:
                fh.write(buf)
                buf.clear()
        if buf:
            fh.write(buf)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return path


def read_arrival_record(path: Path, idx: int) -> dict:
    """随机读一条到站记录（现场签核对用）。"""
    path = Path(path)
    with path.open("rb") as fh:
        fh.seek(idx * S.ARRIVAL_REC_SIZE)
        raw = fh.read(S.ARRIVAL_REC_SIZE)
    o, d, hour, weekend, sched_min, actual_delay = ARRIVAL_REC.unpack(raw)
    return {
        "shift_index": idx, "shift_id": shift_id(idx),
        "origin": o, "destination": d, "hour": hour, "weekend": weekend,
        "scheduled_minute": sched_min, "actual_delay_sec": actual_delay,
    }


def iter_arrival_records(path: Path, start: int, end: int):
    """顺序 yield ``(idx, o, d, hour, weekend, sched_min, actual_delay)``。"""
    path = Path(path)
    with path.open("rb") as fh:
        fh.seek(start * S.ARRIVAL_REC_SIZE)
        raw = fh.read((end - start) * S.ARRIVAL_REC_SIZE)
    for k, rec in enumerate(ARRIVAL_REC.iter_unpack(raw)):
        yield start + k, *rec


def _vehicle_id(idx: int, route: str) -> str:
    h = S.model.splitmix64(idx * 0x517CC1B727220A95 + S.ARRIVAL_SEED)
    return f"BUS-{route}-{10000 + h % 90000}"


def build_field_signature(idx: int, seq: int, plan: ArrivalPlan,
                           calib_w: list[float],
                           map_version: int = S.EFFECTIVE_MAP_VERSION,
                           records_path: Path = ARRIVAL_PATH) -> dict:
    rec = read_arrival_record(records_path, idx)
    o, hour, weekend = rec["origin"], rec["hour"], rec["weekend"]
    sched_min, actual_delay = rec["scheduled_minute"], rec["actual_delay_sec"]
    pred = predicted_delay_sec(calib_w, o, hour, weekend)
    deviation = abs(pred - actual_delay)
    route = route_id_for_origin(o)
    officer = OFFICERS[seq % len(OFFICERS)]
    sign = {
        "sign_id": f"FS-{SERVICE_DATE.replace('-', '')}-{seq + 1:03d}",
        "shift_id": shift_id(idx),
        "shift_index": idx,
        "service_date": SERVICE_DATE,
        "route_id": route,
        "origin_station": o,
        "dest_station": rec["destination"],
        "origin_name": S.model.STATIONS[o].name,
        "dest_name": S.model.STATIONS[rec["destination"]].name,
        "vehicle_id": _vehicle_id(idx, route),
        "onboard_record_id": f"OB-ARR-{idx + 1:07d}",
        "scheduled_arrival_at": arrival_iso(sched_min, 0),
        "prediction_version": f"map-v{map_version}",
        "predicted_delay_sec": round(pred, 3),
        "predicted_arrival_at": arrival_iso(sched_min, pred),
        "actual_delay_sec": int(actual_delay),
        "actual_arrival_at": arrival_iso(sched_min, actual_delay),
        "field_deviation_sec": round(deviation, 3),
        "severity": "severe",
        "field_officer": officer,
        "signed_at": (f"{SERVICE_DATE}T{7 + (seq % 3):02d}:"
                      f"{(seq * 17) % 60:02d}:{(seq * 29) % 60:02d}{S.TZ_SUFFIX}"),
        "note": "独立现场签：车载时刻与当时生效预测严重偏差，需路巡复核",
    }
    sign["signature"] = "SIG-" + canonical_json_hash(
        {k: v for k, v in sign.items() if k != "signature"})
    return sign


def generate_field_signatures(path: Path = SIGNATURES_PATH,
                              plan: ArrivalPlan | None = None,
                              calib_w: list[float] | None = None,
                              map_version: int = S.EFFECTIVE_MAP_VERSION,
                              records_path: Path = ARRIVAL_PATH,
                              ) -> list[dict]:
    """写出 24 张相互独立、带防篡改签哈希的现场签（JSONL，确定性字节）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plan = plan or ArrivalPlan.create()
    if calib_w is None:
        from ..data import CKPT_BASE
        from ..checkpoint import load_json
        calib_w = list(load_json(CKPT_BASE)["model"]["w"]) if CKPT_BASE.exists() \
            else list(S.model.W_TRUE)
    signs = [
        build_field_signature(idx, seq, plan, calib_w, map_version,
                              records_path=records_path)
        for seq, idx in enumerate(plan.signed)
    ]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for sign in signs:
            fh.write(json.dumps(sign, ensure_ascii=False,
                                 separators=(",", ":")) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    return signs


def load_field_signatures(path: Path = SIGNATURES_PATH) -> list[dict]:
    path = Path(path)
    if not path.exists():
        json_path = path.with_suffix(".json")
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else data.get("signatures", [])
        return []
    signs = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                signs.append(json.loads(line))
    return signs


def verify_field_signature(sign: dict) -> bool:
    claimed = sign.get("signature", "")
    payload = {k: v for k, v in sign.items() if k != "signature"}
    return claimed == "SIG-" + canonical_json_hash(payload)


def ensure_patrol_data(plan: ArrivalPlan | None = None,
                       calib_w: list[float] | None = None,
                       force: bool = False) -> tuple[ArrivalPlan, list[dict]]:
    S.PATROL_DIR.mkdir(parents=True, exist_ok=True)
    plan = plan or ArrivalPlan.create()
    save_json_atomic(S.PLAN_PATH, plan.to_dict())
    if force or not ARRIVAL_PATH.exists():
        generate_arrivals(ARRIVAL_PATH, plan, calib_w)
    signs = generate_field_signatures(SIGNATURES_PATH, plan, calib_w)
    return plan, signs
