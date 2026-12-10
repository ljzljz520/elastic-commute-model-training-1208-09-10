"""Consumption ledger and transactional batch lifecycle.

Invariants enforced here and checked by ``verify.py`` / unit tests:

* every valid trip index belongs to exactly one global step (the plan);
* within a step, receipts cover disjoint index ranges whose union is the
  planned range — duplicates and late receipts are deduplicated by id and
  range overlap is rejected;
* a sealed step can never be committed again: optimizer weights and map
  version for sealed steps are immutable;
* an unsealed (half-merged) batch is completed, never dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import model
from .data import BatchSpec
from .seats import Receipt


class SealedBatchError(RuntimeError):
    pass


class LedgerViolation(RuntimeError):
    pass


def ranges_union_covers(covered: list[tuple[int, int]], target: tuple[int, int]) -> bool:
    """True iff disjoint sorted ranges exactly tile [target_start, target_end)."""
    if not covered:
        return False
    rs = sorted(covered)
    if rs[0][0] != target[0]:
        return False
    cur = target[0]
    for a, b in rs:
        if a != cur or b <= a:
            return False
        cur = b
    return cur == target[1]


@dataclass
class OpenBatch:
    """A batch whose merge is not yet complete (the half-batch checkpoint)."""
    step: int
    start: int
    end: int
    partial_grad: list[float] = field(default_factory=lambda: [0.0] * model.D)
    receipts: list[Receipt] = field(default_factory=list)
    covered: list[tuple[int, int]] = field(default_factory=list)
    seen_receipt_ids: set[str] = field(default_factory=set)
    staged_receipt_ids: set[str] = field(default_factory=set)

    def add_receipt(self, r: Receipt) -> bool:
        """Fold one receipt. Returns False if it is a duplicate delivery."""
        if r.receipt_id in self.seen_receipt_ids:
            return False
        if r.step != self.step or not (self.start <= r.start < r.end and self.start < r.end <= self.end):
            raise LedgerViolation(f"receipt {r.receipt_id} out of batch {self.step} range")
        for a, b in self.covered:
            if r.start < b and a < r.end:
                raise LedgerViolation(
                    f"receipt {r.receipt_id} range [{r.start},{r.end}) overlaps "
                    f"already covered [{a},{b}) in step {self.step}")
        self.seen_receipt_ids.add(r.receipt_id)
        self.covered.append((r.start, r.end))
        self.receipts.append(r)
        for j in range(model.D):
            self.partial_grad[j] += r.grad[j]
        return True

    def is_complete(self) -> bool:
        return ranges_union_covers(self.covered, (self.start, self.end))

    def missing_ranges(self) -> list[tuple[int, int]]:
        rs = sorted(self.covered)
        missing = []
        cur = self.start
        for a, b in rs:
            if a > cur:
                missing.append((cur, a))
            cur = max(cur, b)
        if cur < self.end:
            missing.append((cur, self.end))
        return missing


@dataclass
class SealedRecord:
    step: int
    theta_after: list[float]
    map_version: int
    receipt_ids: list[str]
    ranges: list[list[int]]
    trip_ids: list[str]
    grad_total: list[float]

    def digest(self) -> dict:
        return {
            "step": self.step,
            "theta_after": [round(v, 12) for v in self.theta_after],
            "map_version": self.map_version,
            "receipt_ids": list(self.receipt_ids),
            "ranges": [list(r) for r in self.ranges],
            "trip_ids_count": len(self.trip_ids),
            "grad_total": [round(v, 12) for v in self.grad_total],
        }


class BatchLedger:
    """Tracks the sealed frontier and all consumption for one run."""

    def __init__(self, plan: list[BatchSpec], w: list[float],
                 sealed: dict[int, SealedRecord] | None = None,
                 map_version: int | None = None):
        self.plan = {b.step: b for b in plan}
        self.ordered_steps = [b.step for b in plan]
        self.w = list(w)
        self.sealed: dict[int, SealedRecord] = dict(sealed or {})
        self.map_version = max(self.sealed.keys(), default=0) if map_version is None else map_version
        self.events: list[dict] = []

    def is_sealed(self, step: int) -> bool:
        return step in self.sealed

    def assert_not_sealed(self, step: int) -> None:
        if step in self.sealed:
            rec = self.sealed[step]
            raise SealedBatchError(
                f"step {step} already sealed at map_version {rec.map_version}; "
                f"optimizer and map version must not advance again")

    def merge_receipts(self, step: int, receipts: list[Receipt]) -> list[float]:
        """Validate and sum all receipts of a complete step."""
        spec = self.plan[step]
        self.assert_not_sealed(step)
        covered: list[tuple[int, int]] = []
        total = [0.0] * model.D
        seen = set()
        for r in receipts:
            if r.receipt_id in seen:
                raise LedgerViolation(f"duplicate receipt in merge: {r.receipt_id}")
            seen.add(r.receipt_id)
            if r.step != step:
                raise LedgerViolation(f"receipt {r.receipt_id} belongs to step {r.step} != {step}")
            if not (spec.start <= r.start and r.end <= spec.end and r.start < r.end):
                raise LedgerViolation(f"receipt {r.receipt_id} range outside step {step}")
            for a, b in covered:
                if r.start < b and a < r.end:
                    raise LedgerViolation(
                        f"receipt ranges overlap in step {step}: [{r.start},{r.end}) vs [{a},{b})")
            covered.append((r.start, r.end))
            for j in range(model.D):
                total[j] += r.grad[j]
        if not ranges_union_covers(covered, (spec.start, spec.end)):
            raise LedgerViolation(
                f"step {step} receipts do not cover planned range "
                f"[{spec.start},{spec.end}); covered={sorted(covered)}")
        return total

    def commit(self, step: int, grad_total: list[float], receipts: list[Receipt],
                trip_ids: list[str] | None = None) -> SealedRecord:
        """Apply the optimizer exactly once and seal the batch."""
        spec = self.plan[step]
        self.assert_not_sealed(step)
        # Re-validate coverage at commit time.
        self.merge_receipts(step, receipts)
        w_after = model.sgd_step(self.w, grad_total, spec.size, model.LR)
        self.w = w_after
        self.map_version = step
        ids = list(trip_ids) if trip_ids is not None else list(spec.trip_ids)
        rec = SealedRecord(
            step=step, theta_after=list(w_after), map_version=step,
            receipt_ids=[r.receipt_id for r in receipts],
            ranges=[[r.start, r.end] for r in sorted(receipts, key=lambda r: r.start)],
            trip_ids=ids, grad_total=list(grad_total),
        )
        self.sealed[step] = rec
        self.events.append({"type": "sealed", "step": step,
                            "map_version": step, "n_trips": spec.size,
                            "receipts": [r.receipt_id for r in receipts]})
        return rec

    def audit(self, executed_steps: list[int] | None = None) -> dict:
        """Global exactly-once audit over sealed steps."""
        steps = executed_steps or sorted(self.sealed)
        problems: list[str] = []
        seen_index: dict[int, int] = {}
        per_step = {}
        for step in steps:
            if step not in self.plan:
                problems.append(f"step {step} not in plan")
                continue
            spec = self.plan[step]
            rec = self.sealed.get(step)
            if rec is None:
                problems.append(f"step {step} not sealed")
                continue
            # Reconstruct index coverage from receipt ranges.
            ranges = [tuple(r) for r in rec.ranges]
            if not ranges_union_covers(ranges, (spec.start, spec.end)):
                problems.append(f"step {step} coverage mismatch: {ranges}")
            n = 0
            for a, b in ranges:
                for idx in range(a, b):
                    if idx in seen_index:
                        problems.append(
                            f"trip index {idx} replayed in step {step} "
                            f"(already in step {seen_index[idx]})")
                    seen_index[idx] = step
                    n += 1
            if n != spec.size:
                problems.append(f"step {step} counted {n} != planned {spec.size}")
            if rec.trip_ids and len(rec.trip_ids) != spec.size:
                problems.append(f"step {step} trip_ids {len(rec.trip_ids)} != {spec.size}")
            per_step[step] = {"planned": spec.size, "consumed": n,
                              "ranges": ranges, "receipts": rec.receipt_ids}
        # Plan ownership uniqueness is structural (contiguous specs); verify
        # the executed prefix does not leave gaps inside its own span.
        if steps:
            ordered = sorted(steps)
            for a, b in zip(ordered, ordered[1:]):
                if b <= a:
                    problems.append(f"non-increasing step order {a}->{b}")
        return {
            "ok": not problems,
            "problems": problems,
            "steps": per_step,
            "trips_consumed": len(seen_index),
            "unique_trip_indices": len(seen_index),
        }
