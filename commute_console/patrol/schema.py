"""路巡派单助手 · 基础常量、紧凑到站记录格式与确定性夹具规划。

记录布局（小端定长 8 字节，``struct.Struct("<BBBBHh")``）::

    origin u8 | destination u8 | hour u8 | weekend u8
    scheduled_minute u16 (0..1439) | actual_delay_sec i16

前四个字节与 ``data.STRESS_REC`` 的行程特征布局一致，因此同一套
``model.accumulate_gradient`` 可以直接吃这份到站库做续训等价校验。
"""
from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

from .. import model
from ..data import DATA_DIR, VAR_DIR

PATROL_DIR = VAR_DIR / "patrol"
ARRIVAL_PATH = VAR_DIR / "arrivals_3m.bin"
SIGNATURES_PATH = DATA_DIR / "field_signatures.jsonl"
PATROL_CKPT_PATH = VAR_DIR / "ckpt_patrol.json"
PLAN_PATH = PATROL_DIR / "arrival_plan.json"
BOARD_STATE_PATH = PATROL_DIR / "board_state.json"
INBOX_PATH = PATROL_DIR / "road_patrol_inbox.jsonl"
ACCEPTANCE_PATH = PATROL_DIR / "acceptance.json"

PATROL_FORMAT = "commute-patrol-checkpoint/1"
BOARD_FORMAT = "patrol-board/1"

ARRIVAL_N = 3_000_000
ARRIVAL_SEED = 20261212
SIGNATURE_N = 24
PLANTED_N = 100
CLOSED_SEED_N = 3
TOP_K = 100
CORE_COUNT = 4
FILTER_BUDGET_SEC = 1.6
CONSISTENCY_TOL_SEC = 0.15
SEVERE_DEVIATION_SEC = 120.0

DELAY_OFFSET_SEC = 180.0
DELAY_GAIN_SEC = 120.0
NOISE_AMPLITUDE_SEC = 20.0
ANOMALY_MIN_SEC = 300
ANOMALY_MAX_SEC = 720

SERVICE_DATE = "2026-12-10"
TZ_SUFFIX = "+08:00"
BASE_MAP_VERSION = 8
EFFECTIVE_MAP_VERSION = 9
CONTINUE_STEP = 9
CONTINUE_START = 1024
CONTINUE_END = 1152
CONTINUE_BATCH = CONTINUE_END - CONTINUE_START

RESEND_WINDOW = 4096
RESEND_TARGET_PARTITION = 3

OFFICERS = (
    "路巡员·周磊", "路巡员·陈静", "路巡员·李建国", "路巡员·王敏",
    "路巡员·赵海涛", "路巡员·刘芳", "路巡员·孙志强", "路巡员·周晓燕",
    "路巡员·吴国强", "路巡员·郑雪", "路巡员·冯远征", "路巡员·何丽",
)

ARRIVAL_REC = struct.Struct("<BBBBHh")
ARRIVAL_REC_SIZE = ARRIVAL_REC.size  # 8


def shift_id(idx: int) -> str:
    return f"PA-{idx + 1:07d}"


def candidate_id(idx: int) -> str:
    return f"C-{idx + 1:07d}"


def task_id_for_index(idx: int) -> str:
    return f"PT-{idx + 1:07d}"


def route_id_for_origin(origin: int) -> str:
    return model.STATIONS[origin].lines[0]


def clock_hm(minute: int) -> str:
    minute = int(minute)
    return f"{minute // 60:02d}:{minute % 60:02d}"


def arrival_iso(scheduled_minute: int, delay_sec: float,
                service_date: str = SERVICE_DATE) -> str:
    """把 ``计划分钟 + 延误秒`` 落成带时区的 ISO 时刻（允许跨日）。"""
    total = int(round(scheduled_minute * 60 + float(delay_sec)))
    day_shift, secs = divmod(total, 86400)
    day = (
        int(service_date[0:4]) * 10000 + int(service_date[5:7]) * 100
        + int(service_date[8:10])
    )
    # 只用 datetime 做跨日，避免手写闰年。
    from datetime import date, timedelta
    y, m, d = int(service_date[0:4]), int(service_date[5:7]), int(service_date[8:10])
    day_str = (date(y, m, d) + timedelta(days=day_shift)).isoformat()
    return (f"{day_str}T{secs // 3600:02d}:{(secs % 3600) // 60:02d}:"
            f"{secs % 60:02d}{TZ_SUFFIX}")


@dataclass(frozen=True)
class ArrivalContext:
    origin: int
    destination: int
    hour: int
    weekend: int
    scheduled_minute: int
    noise_sec: float


def arrival_context(idx: int, seed: int = ARRIVAL_SEED) -> ArrivalContext:
    """班次 ``idx`` 的确定性上下文字段（与生成流解耦，便于任意分区复算）。"""
    h_o = model.splitmix64(idx * 0x9E3779B97F4A7C15 + seed)
    origin = h_o % model.N_STATIONS

    h_d = model.splitmix64(idx * 0xBF58476D1CE4E5B9 + (seed ^ 0x1234))
    destination = h_d % 31
    if destination >= origin:
        destination += 1

    h_h = model.splitmix64(idx * 0x94D049BB133111EB + (seed ^ 0x5678))
    peak = tuple(sorted(model.PEAK_HOURS))
    if (h_h % 100) < 62:
        hour = peak[h_h % len(peak)]
    else:
        hour = (h_h >> 8) % 24

    h_w = model.splitmix64(idx * 0x27D4EB2F165667C5 + (seed ^ 0x9ABC))
    weekend = 1 if (h_w % 100) < 22 else 0

    h_m = model.splitmix64(idx * 0x85EBCA77C2B2AE63 + (seed ^ 0xDEF0))
    scheduled_minute = h_m % 1440

    h_n = model.splitmix64(idx * 0xC2B2AE3D27D4EB4F + (seed ^ 0x1111))
    noise_sec = (h_n / (1 << 64) - 0.5) * 2 * NOISE_AMPLITUDE_SEC

    return ArrivalContext(origin, destination, hour, weekend,
                          scheduled_minute, noise_sec)


def anomaly_seconds(idx: int) -> int:
    h = model.splitmix64(idx * 0x1B569C4E9D6A4E3F + ARRIVAL_SEED)
    return ANOMALY_MIN_SEC + h % (ANOMALY_MAX_SEC - ANOMALY_MIN_SEC + 1)


@dataclass(frozen=True)
class ArrivalPlan:
    n: int
    seed: int
    planted: tuple[int, ...]
    signed: tuple[int, ...]
    closed_seed: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "n": self.n, "seed": self.seed,
            "planted": list(self.planted),
            "signed": list(self.signed),
            "closed_seed": list(self.closed_seed),
        }

    @classmethod
    def create(cls, n: int = ARRIVAL_N, seed: int = ARRIVAL_SEED,
               planted_n: int = PLANTED_N, signed_n: int = SIGNATURE_N,
               closed_n: int = CLOSED_SEED_N) -> "ArrivalPlan":
        import random
        rng = random.Random(seed ^ 0xA5A5C3)
        planted = tuple(sorted(rng.sample(range(n), planted_n)))
        signed_set = set(rng.sample(planted, signed_n))
        signed = tuple(i for i in planted if i in signed_set)
        rest = [i for i in planted if i not in signed_set]
        closed = tuple(sorted(rng.sample(rest, closed_n)))
        return cls(n=n, seed=seed, planted=planted, signed=signed,
                   closed_seed=closed)

    def resend_window(self, width: int = RESEND_WINDOW) -> tuple[int, int]:
        """找一个不含任何植入严重班次的干净重送窗口。"""
        planted = set(self.planted)
        for start in range(0, self.n - width, width):
            if not any(start <= i < start + width for i in planted):
                return start, start + width
        return 0, width


def predicted_delay_sec(w: list[float], origin: int, hour: int,
                        weekend: int, offset: float = DELAY_OFFSET_SEC,
                        gain: float = DELAY_GAIN_SEC) -> float:
    """恢复后的图模型权重 → 该班次的预测延误（秒）。

    图模型对始发站上下文的 8 维特征做线性打分，再用路巡标定的
    偏移/增益换算成秒；同一个函数被生成器、扫描表和一致性校验共用。
    """
    x = model.trip_features(origin, hour, weekend)
    return offset + gain * model.dot(w, x)


def delay_table_index(origin: int, hour: int, weekend: int) -> int:
    return ((origin * 24 + hour) << 1) | weekend


def build_delay_table(w: list[float], offset: float = DELAY_OFFSET_SEC,
                      gain: float = DELAY_GAIN_SEC) -> list[float]:
    """把 32×24×2 个上下文的预测延误预先算成查找表。

    扫描热循环里只做一次下标查表，模型评分仍来自读档恢复的权重。
    """
    table = [0.0] * (model.N_STATIONS * 24 * 2)
    for origin in range(model.N_STATIONS):
        for hour in range(24):
            for weekend in (0, 1):
                table[delay_table_index(origin, hour, weekend)] = (
                    predicted_delay_sec(w, origin, hour, weekend, offset, gain))
    return table


def canonical_json_hash(obj: dict) -> str:
    import hashlib
    blob = json_dumps_canonical(obj).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def json_dumps_canonical(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
