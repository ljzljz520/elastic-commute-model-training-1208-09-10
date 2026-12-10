"""Trip datasets and canonical global batch plans.

Two datasets:
* ``data/example_trips.jsonl`` — 1664 deterministic example trips = 13 global
  batches of 128 (8 base steps + 5 continuation), used by the headline
  checkpoint / 3-seat / 2-seat / half-batch scenarios.
* ``var/trips_200k.bin`` — 200,000 compact fixed-width records for the
  four-core performance and seat-balance campaign.

A global batch plan is the single source of truth for trip ownership: every
trip index belongs to exactly one step, and seat shards are only partitions
inside a step.
"""
from __future__ import annotations

import json
import os
import random
import struct
from dataclasses import dataclass, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
VAR_DIR = ROOT / "var"
RUNS_DIR = VAR_DIR / "runs"
EXAMPLE_PATH = DATA_DIR / "example_trips.jsonl"
STRESS_PATH = VAR_DIR / "trips_200k.bin"
CKPT_BASE = VAR_DIR / "ckpt_example_base.json"
CKPT_HALF = VAR_DIR / "ckpt_example_half.json"
CKPT_STRESS_HALF = VAR_DIR / "ckpt_stress_half.json"

EXAMPLE_N = 1664  # exactly 13 global batches of 128 = 8 base steps + 5 continuation
EXAMPLE_BATCH = 128
EXAMPLE_SEED = 20261210

STRESS_N = 200_000
STRESS_SEED = 20261211
# Fixed record: origin u8, destination u8, hour u8, weekend u8 (4 bytes).
STRESS_REC = struct.Struct("<BBBB")
STRESS_REC_SIZE = STRESS_REC.size

# Stress campaign layout (totals exactly 200,000 trips):
#   step 1  : recovery half-batch round, 20,000 trips (migration staged + late
#             receipt + fresh seats settle it during the timed recovery)
#   steps 2..11 : ten follow-up rounds of 18,000 trips each = 180,000.
STRESS_RECOVERY_SIZE = 20_000
STRESS_FOLLOW_ROUNDS = 10
STRESS_FOLLOW_SIZE = 18_000

PEAK_HOURS = (7, 8, 9, 17, 18, 19)


@dataclass(frozen=True)
class BatchSpec:
    step: int          # 1-based global step / batch number
    start: int         # inclusive global trip index
    end: int           # exclusive
    trip_ids: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return self.end - self.start

    def to_dict(self) -> dict:
        return {"step": self.step, "start": self.start, "end": self.end,
                "size": self.size, "trip_ids": list(self.trip_ids)}


def _sample_trip(rng: random.Random, idx: int, id_prefix: str) -> dict:
    origin = rng.randrange(32)
    dest = rng.randrange(31)
    if dest >= origin:
        dest += 1  # keep origin != destination
    if rng.random() < 0.62:
        hour = rng.choice(PEAK_HOURS)
    else:
        hour = rng.randrange(24)
    weekend = 1 if rng.random() < 0.22 else 0
    return {
        "id": f"{id_prefix}-{idx + 1:07d}",
        "o": origin,
        "d": dest,
        "hour": hour,
        "weekend": weekend,
    }


def generate_example(path: Path = EXAMPLE_PATH, n: int = EXAMPLE_N) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(EXAMPLE_SEED)
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for i in range(n):
            fh.write(json.dumps(_sample_trip(rng, i, "EX"), ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def load_example(path: Path = EXAMPLE_PATH):
    """Return list of ``(idx, trip_id, origin, dest, hour, weekend)``."""
    trips = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)
            trips.append((idx, t["id"], int(t["o"]), int(t["d"]),
                          int(t["hour"]), int(t.get("weekend", 0))))
    return trips


def generate_stress_bin(path: Path = STRESS_PATH, n: int = STRESS_N) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(STRESS_SEED)
    tmp = path.with_suffix(".bin.tmp")
    buf = bytearray()
    with tmp.open("wb") as fh:
        for i in range(n):
            origin = rng.randrange(32)
            dest = rng.randrange(31)
            if dest >= origin:
                dest += 1
            if rng.random() < 0.62:
                hour = rng.choice(PEAK_HOURS)
            else:
                hour = rng.randrange(24)
            weekend = 1 if rng.random() < 0.22 else 0
            buf += STRESS_REC.pack(origin, dest, hour, weekend)
            if len(buf) >= 1 << 20:
                fh.write(buf)
                buf.clear()
        if buf:
            fh.write(buf)
    os.replace(tmp, path)
    return path


def read_bin_records(path, start: int, end: int):
    """Yield ``(idx, origin, hour, weekend)`` for index range [start, end).

    This is the gradient-stream contract consumed by ``model.accumulate_gradient``.
    """
    path = Path(path)
    size = STRESS_REC_SIZE
    with path.open("rb") as fh:
        fh.seek(start * size)
        raw = fh.read((end - start) * size)
    for k, (o, d, hour, weekend) in enumerate(STRESS_REC.iter_unpack(raw)):
        yield start + k, o, hour, weekend


def read_bin_trip_records(path, start: int, end: int):
    """Yield full ``(idx, origin, destination, hour, weekend)`` for lineage UI."""
    path = Path(path)
    size = STRESS_REC_SIZE
    with path.open("rb") as fh:
        fh.seek(start * size)
        raw = fh.read((end - start) * size)
    for k, rec in enumerate(STRESS_REC.iter_unpack(raw)):
        yield (start + k, *rec)


def stress_trip_id(idx: int) -> str:
    return f"ST-{idx + 1:07d}"


def build_even_plan(n: int, batch_size: int, id_prefix: str = "EX") -> list[BatchSpec]:
    """Contiguous canonical plan with fixed batch size (last batch may be short)."""
    plan = []
    step = 1
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        ids = tuple(f"{id_prefix}-{i + 1:07d}" for i in range(start, end))
        plan.append(BatchSpec(step=step, start=start, end=end, trip_ids=ids))
        step += 1
    return plan


def build_example_plan(trips) -> list[BatchSpec]:
    ids = [t[1] for t in trips]
    plan = []
    step = 1
    for start in range(0, len(trips), EXAMPLE_BATCH):
        end = min(len(trips), start + EXAMPLE_BATCH)
        plan.append(BatchSpec(step=step, start=start, end=end,
                              trip_ids=tuple(ids[start:end])))
        step += 1
    return plan


def build_stress_campaign_plan() -> list[BatchSpec]:
    """The official 200k campaign: recovery round + ten 18k follow-up rounds.

    Trip ids are resolved from the index via ``stress_trip_id`` rather than
    embedded, to keep the checkpoint small.
    """
    specs = [BatchSpec(step=1, start=0, end=STRESS_RECOVERY_SIZE)]
    cursor = STRESS_RECOVERY_SIZE
    for r in range(STRESS_FOLLOW_ROUNDS):
        end = cursor + STRESS_FOLLOW_SIZE
        specs.append(BatchSpec(step=2 + r, start=cursor, end=end))
        cursor = end
    assert cursor == STRESS_N
    return specs


def build_stress_round_plan(rounds: int = 10, size: int | None = None) -> list[BatchSpec]:
    """Natural even plan used by the interactive live seat-balance campaign."""
    if size is None:
        size = STRESS_N // rounds
    assert rounds * size == STRESS_N
    return [
        BatchSpec(step=r + 1, start=r * size, end=(r + 1) * size)
        for r in range(rounds)
    ]


def partition_range(start: int, end: int, seats: int):
    """Split [start, end) into ``seats`` contiguous non-empty ranges."""
    assert seats >= 1 and end > start
    width = end - start
    seats = min(seats, width)
    base, rem = divmod(width, seats)
    ranges = []
    cur = start
    for i in range(seats):
        length = base + (1 if i < rem else 0)
        ranges.append((cur, cur + length))
        cur += length
    assert cur == end
    return ranges


def ensure_artifacts() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VAR_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if not EXAMPLE_PATH.exists():
        generate_example()
    if not STRESS_PATH.exists():
        generate_stress_bin()


if __name__ == "__main__":
    ensure_artifacts()
    print(f"example trips: {EXAMPLE_PATH} ({EXAMPLE_PATH.stat().st_size} bytes)")
    print(f"stress store:  {STRESS_PATH} ({STRESS_PATH.stat().st_size} bytes)")
