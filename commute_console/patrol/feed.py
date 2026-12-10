"""训练席位切换前后，同一趟车新旧两版预测的投递仲裁。

规则：审核只接收**当下生效版本**（``VersionGate.effective_version``）的预测；
旧世代（如改席前 old-4 产出的 map-v8）即使晚到、与新版前后脚到达，也一律
隔离留痕；同一 report_id 的重复投递按幂等忽略。
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from . import schema as S
from .schema import arrival_context, predicted_delay_sec, arrival_iso, shift_id


@dataclass(frozen=True)
class PredictionReport:
    report_id: str
    shift_index: int
    shift_id: str
    model_version: int
    generation: str
    predicted_delay_sec: float
    predicted_arrival_at: str
    emitted_at: str
    received_seq: int = 0
    source: str = "arrival-prediction-feed"

    def to_dict(self) -> dict:
        return {
            "report_id": self.report_id,
            "shift_index": self.shift_index,
            "shift_id": self.shift_id,
            "model_version": self.model_version,
            "generation": self.generation,
            "predicted_delay_sec": self.predicted_delay_sec,
            "predicted_arrival_at": self.predicted_arrival_at,
            "emitted_at": self.emitted_at,
            "received_seq": self.received_seq,
            "source": self.source,
        }


class VersionGate:
    """当下生效预测版本的单一事实闸门。"""

    def __init__(self, effective_version: int = S.EFFECTIVE_MAP_VERSION):
        self.effective_version = int(effective_version)
        self.switch_history: list[dict] = [
            {"to_version": self.effective_version, "from_version": S.BASE_MAP_VERSION,
             "note": "训练席位切换并封存续训一步后，新版成为唯一生效版本"}
        ]

    def switch(self, new_version: int, note: str = "") -> dict:
        old = self.effective_version
        self.effective_version = int(new_version)
        event = {"from_version": old, "to_version": new_version, "note": note}
        self.switch_history.append(event)
        return event

    def is_effective(self, report: PredictionReport) -> bool:
        return report.model_version == self.effective_version

    def arbitrate(self, reports: Iterable[PredictionReport]) -> dict:
        ordered = sorted(reports, key=lambda r: (r.received_seq, r.report_id))
        by_shift: dict[str, dict] = {}
        admitted: list[dict] = []
        stale: list[dict] = []
        duplicate_ignored = 0
        seen_report_ids: set[str] = set()
        events: list[dict] = []

        for r in ordered:
            d = r.to_dict()
            if r.report_id in seen_report_ids:
                duplicate_ignored += 1
                events.append({"type": "duplicate_report_ignored",
                               "report_id": r.report_id, "shift_id": r.shift_id,
                               "model_version": r.model_version})
                continue
            seen_report_ids.add(r.report_id)
            if not self.is_effective(r):
                stale.append(d)
                events.append({
                    "type": "stale_version_quarantined",
                    "report_id": r.report_id, "shift_id": r.shift_id,
                    "model_version": r.model_version,
                    "effective_version": self.effective_version,
                    "generation": r.generation,
                    "received_seq": r.received_seq,
                })
                continue
            prev = by_shift.get(r.shift_id)
            if prev is not None and prev["received_seq"] >= r.received_seq:
                events.append({"type": "effective_report_kept",
                               "shift_id": r.shift_id,
                               "kept_report_id": prev["report_id"]})
                continue
            by_shift[r.shift_id] = d
            admitted.append(d)
            events.append({"type": "effective_admitted",
                           "report_id": r.report_id, "shift_id": r.shift_id,
                           "model_version": r.model_version,
                           "generation": r.generation})

        return {
            "effective_version": self.effective_version,
            "switch_history": list(self.switch_history),
            "reports_seen": len(ordered),
            "unique_report_ids": len(seen_report_ids),
            "admitted_count": len(admitted),
            "stale_count": len(stale),
            "duplicate_ignored": duplicate_ignored,
            "by_shift": by_shift,
            "admitted": admitted,
            "stale": stale,
            "events": events,
        }


def _make_report(idx: int, version: int, w: list[float],
                 generation: str, seq: int, emitted_clock: str) -> PredictionReport:
    ctx = arrival_context(idx)
    pred = predicted_delay_sec(w, ctx.origin, ctx.hour, ctx.weekend)
    return PredictionReport(
        report_id=f"PR-v{version}-{idx + 1:07d}-{generation}",
        shift_index=idx, shift_id=shift_id(idx),
        model_version=version, generation=generation,
        predicted_delay_sec=round(pred, 3),
        predicted_arrival_at=arrival_iso(ctx.scheduled_minute, pred),
        emitted_at=f"{S.SERVICE_DATE}T{emitted_clock}{S.TZ_SUFFIX}",
        received_seq=seq,
    )


def build_switch_feed(plan: S.ArrivalPlan, w_old: list[float], w_new: list[float],
                      *, effective_version: int = S.EFFECTIVE_MAP_VERSION,
                      duplicate_shifts: int = 4) -> tuple[VersionGate, dict]:
    """构造席位切换竞态投递并完成仲裁。

    绝大多数班次按「旧 v8 → 新 v9」前后脚到达；``late_old`` 子集刻意让
    旧版在新版之后才送到；另有 ``duplicate_shifts`` 条新版报告重复投递。
    """
    gate = VersionGate(effective_version)
    late_old = set(plan.signed[::3])
    delivery: list[PredictionReport] = []
    clock = 7 * 3600 + 55 * 60
    for idx in plan.planted:
        clock += 7
        hh, rem = divmod(clock % 86400, 3600)
        mm, ss = divmod(rem, 60)
        old_clock = f"{hh:02d}:{mm:02d}:{ss:02d}"
        new_clock = f"{hh:02d}:{(mm + 1) % 60:02d}:{ss:02d}"
        old = _make_report(idx, S.BASE_MAP_VERSION, w_old,
                           "old-4-migration", 0, old_clock)
        new = _make_report(idx, effective_version, w_new,
                           f"new-seat-{S.CORE_COUNT}", 0, new_clock)
        if idx in late_old:
            delivery.extend([new, old])  # 新版先到，旧版随后（迟交）
        else:
            delivery.extend([old, new])

    for seq, r in enumerate(delivery):
        object.__setattr__(r, "received_seq", seq)

    duplicates: list[PredictionReport] = []
    for j, idx in enumerate(plan.planted[:duplicate_shifts]):
        orig = next(r for r in delivery
                    if r.report_id == f"PR-v{effective_version}-{idx + 1:07d}-new-seat-{S.CORE_COUNT}")
        dup = replace(orig, received_seq=len(delivery) + j)
        duplicates.append(dup)
    all_reports = delivery + duplicates
    for j, r in enumerate(duplicates):
        object.__setattr__(r, "received_seq", len(delivery) + j)

    arbitration = gate.arbitrate(all_reports)
    arbitration["race_shape"] = {
        "paired_shifts": len(plan.planted),
        "late_old_after_new": len(late_old),
        "duplicate_new_redeliveries": duplicate_shifts,
    }
    return gate, arbitration
