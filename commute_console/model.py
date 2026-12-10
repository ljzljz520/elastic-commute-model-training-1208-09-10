"""Commute-model core: deterministic network, features, linear model, routes.

Everything here is pure Python + the standard library so the same numerical
trajectory is reproducible on any machine and can be reduced across seat
processes without floating-point library differences.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

N_STATIONS = 32
D = 8
LR = 0.20
BLIND_STATIONS = tuple(range(N_STATIONS))

# Fixed "ground-truth" weights used only to synthesize trip targets.  The
# console never trains against these directly; centralized and seat runs both
# learn from the same generated trips.
W_TRUE = (0.35, 1.10, -0.80, 0.45, 0.70, 0.55, -0.25, 0.30)

PEAK_HOURS = frozenset({7, 8, 9, 17, 18, 19})
CANVAS_W = 1000.0
CANVAS_H = 680.0

MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def deterministic_noise(idx: int, salt: int = 0xC0FFEE) -> float:
    """Deterministic +/-0.02 observation noise for trip index ``idx``."""
    h = splitmix64(idx * 0x9E3779B1 + salt)
    return (h / (1 << 64) - 0.5) * 0.04


# ---------------------------------------------------------------- network

# Each line is an ordered chain of (x, y) coordinates.  Shared coordinates
# become interchange stations with one stable id.
LINE_SPECS = [
    ("L1", "东西干线", [
        (70, 200), (150, 200), (230, 200), (310, 200), (390, 200),
        (470, 200), (550, 200), (630, 200), (710, 200), (790, 200),
        (870, 200),
    ]),
    ("L2", "南北干线", [
        (470, 60), (470, 120), (470, 200), (470, 270), (470, 340),
        (470, 410), (470, 480), (470, 550), (470, 610), (470, 650),
    ]),
    ("L3", "环山快线", [
        (90, 560), (170, 520), (250, 470), (310, 420), (310, 340),
        (310, 200), (390, 120), (510, 100), (630, 120), (710, 200),
        (770, 300), (830, 390), (900, 470), (920, 560),
    ]),
]


@dataclass(frozen=True)
class Station:
    sid: int
    name: str
    x: float
    y: float
    lines: tuple[str, ...]
    degree: int
    hub: bool


@dataclass(frozen=True)
class Edge:
    eid: int
    a: int
    b: int
    line: str


def build_network():
    coord_to_sid: dict[tuple[int, int], int] = {}
    coords: list[tuple[int, int]] = []
    station_lines: list[list[str]] = []
    line_edges: list[tuple[str, tuple[int, int], tuple[int, int]]] = []

    def sid_for(xy):
        if xy not in coord_to_sid:
            coord_to_sid[xy] = len(coords)
            coords.append(xy)
            station_lines.append([])
        sid = coord_to_sid[xy]
        return sid

    for line_id, _line_name, points in LINE_SPECS:
        sids = [sid_for(p) for p in points]
        for s in sids:
            if line_id not in station_lines[s]:
                station_lines[s].append(line_id)
        for a, b in zip(sids, sids[1:]):
            line_edges.append((line_id, coords[a], coords[b]))

    degree = [0] * len(coords)
    edge_keys: dict[tuple[int, int], Edge] = {}
    edges: list[Edge] = []
    for line_id, pa, pb in line_edges:
        a = coord_to_sid[pa]
        b = coord_to_sid[pb]
        key = (min(a, b), max(a, b))
        if key in edge_keys:
            continue
        eid = len(edges)
        edge = Edge(eid=eid, a=key[0], b=key[1], line=line_id)
        edges.append(edge)
        edge_keys[key] = edge
        degree[a] += 1
        degree[b] += 1

    stations = [
        Station(
            sid=i,
            name=f"站点{i + 1:02d}",
            x=float(coords[i][0]),
            y=float(coords[i][1]),
            lines=tuple(station_lines[i]),
            degree=degree[i],
            hub=len(station_lines[i]) >= 2,
        )
        for i in range(len(coords))
    ]
    assert len(stations) == N_STATIONS, f"expected {N_STATIONS} stations, got {len(stations)}"
    return stations, edges


STATIONS, EDGES = build_network()
STATION_BY_ID = {s.sid: s for s in STATIONS}

# Precomputed evaluation feature rows (typical morning-peak context).
EVAL_FEATURES: tuple[tuple[float, ...], ...] = tuple(
    (
        1.0,
        STATIONS[s].x / CANVAS_W,
        STATIONS[s].y / CANVAS_H,
        STATIONS[s].degree / 4.0,
        1.0 if STATIONS[s].hub else 0.0,
        1.0,  # peak context
        0.0,  # weekday context
        len(STATIONS[s].lines) / 3.0,
    )
    for s in range(N_STATIONS)
)


def trip_features(origin: int, hour: int, weekend: int) -> list[float]:
    s = STATIONS[origin]
    return [
        1.0,
        s.x / CANVAS_W,
        s.y / CANVAS_H,
        s.degree / 4.0,
        1.0 if s.hub else 0.0,
        1.0 if hour in PEAK_HOURS else 0.0,
        float(weekend),
        len(s.lines) / 3.0,
    ]


def trip_target(idx: int, origin: int, hour: int, weekend: int) -> float:
    x = trip_features(origin, hour, weekend)
    y = sum(w * xi for w, xi in zip(W_TRUE, x))
    return y + deterministic_noise(idx)


def dot(a, b) -> float:
    return sum(x * y for x, y in zip(a, b))


def accumulate_gradient(w, records) -> list[float]:
    """Sum MSE gradients ``(w.x - y) * x`` over records in stream order.

    ``records`` yields ``(idx, origin, hour, weekend)``.  This is the single
    canonical accumulation loop used by both the centralized trainer and the
    seat workers (workers run the same function), so partition boundaries never
    change the per-trip math.
    """
    grad = [0.0] * D
    for idx, origin, hour, weekend in records:
        x = trip_features(origin, hour, weekend)
        y = trip_target(idx, origin, hour, weekend)
        err = dot(w, x) - y
        for j in range(D):
            grad[j] += err * x[j]
    return grad


def sgd_step(w, grad_total: list[float], batch_size: int, lr: float = LR):
    scale = lr / batch_size
    return [w[j] - scale * grad_total[j] for j in range(D)]


def predictions(w) -> list[float]:
    return [dot(w, EVAL_FEATURES[s]) for s in range(N_STATIONS)]


def route_snapshot(w, step: int) -> dict:
    """Published route suggestions for map version ``step``.

    Deterministic function of the model weights; every two committed steps a
    new snapshot is published and paired against the centralized reference.
    """
    pred = predictions(w)
    rows = []
    for e in EDGES:
        pa, pb = pred[e.a], pred[e.b]
        corridor = 0.5 * (pa + pb)
        score = corridor + 0.01 * (STATIONS[e.a].degree + STATIONS[e.b].degree)
        if score >= 0.95:
            action = "加密班次"
        elif score >= 0.70:
            action = "常态保障"
        elif score >= 0.45:
            action = "平峰观察"
        else:
            action = "限流引导"
        rows.append({
            "edge_id": e.eid,
            "line": e.line,
            "a": e.a,
            "b": e.b,
            "a_name": STATIONS[e.a].name,
            "b_name": STATIONS[e.b].name,
            "score": score,
            "action": action,
        })
    ordered = sorted(rows, key=lambda r: (-r["score"], r["edge_id"]))
    top5 = [r["edge_id"] for r in ordered[:5]]
    return {
        "step": step,
        "map_version": step,
        "scores": [round(r["score"], 12) for r in rows],
        "rows": rows,
        "top5": top5,
    }


def network_payload() -> dict:
    return {
        "width": CANVAS_W,
        "height": CANVAS_H,
        "stations": [
            {
                "sid": s.sid,
                "name": s.name,
                "x": s.x,
                "y": s.y,
                "lines": list(s.lines),
                "degree": s.degree,
                "hub": s.hub,
            }
            for s in STATIONS
        ],
        "edges": [
            {"eid": e.eid, "a": e.a, "b": e.b, "line": e.line}
            for e in EDGES
        ],
        "lines": [{"id": lid, "name": name} for lid, name, _ in LINE_SPECS],
        "blind": list(BLIND_STATIONS),
    }


def max_abs_diff(a, b) -> float:
    return max(abs(x - y) for x, y in zip(a, b))
