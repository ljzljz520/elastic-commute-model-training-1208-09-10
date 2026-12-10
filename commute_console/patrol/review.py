"""队长逐条复核台账：待审 / 批准派单 / 拒绝 / 已结案拦截。

持久化在 ``var/patrol/board_state.json``；批准的新任务以 JSONL 追加到
路巡席收件队列 ``road_patrol_inbox.jsonl``。已结案班次登记在
``state["closed"]``，任何路径都不能再次为其创建派单任务。
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from ..checkpoint import save_json_atomic, now_iso
from . import schema as S

BOARD_IO_LOCK = threading.Lock()

STATUS_PENDING = "pending"
STATUS_APPROVED = "approved"
STATUS_REJECTED = "rejected"
STATUS_CLOSED = "closed"
STATUS_ALREADY_CLOSED = "already_closed"

TERMINAL_STATUSES = {STATUS_APPROVED, STATUS_REJECTED, STATUS_CLOSED}


class ClosedCaseError(RuntimeError):
    """对人工已结案班次再次派单时抛出。"""


def read_dispatch_inbox(directory: str | Path = S.PATROL_DIR) -> list[dict]:
    path = Path(directory) / S.INBOX_PATH.name
    tasks = []
    if not path.exists():
        return tasks
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


class PatrolBoard:
    """复核队列 + 结案登记 + 路巡席派单 outbox（JSON 原子持久化）。"""

    def __init__(self, directory: str | Path = S.PATROL_DIR):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / S.BOARD_STATE_PATH.name
        self.inbox_path = self.dir / S.INBOX_PATH.name
        self.state = self._load()

    def _fresh_state(self) -> dict:
        return {
            "format": S.BOARD_FORMAT,
            "created_at": now_iso(),
            "items": {},
            "closed": {},
            "tasks": {},
        }

    def _load(self) -> dict:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return self._fresh_state()

    def save(self) -> None:
        save_json_atomic(self.state_path, self.state)

    def reset(self) -> None:
        """清空复核决定与派单队列（结案登记由调用方重新播种）。"""
        with BOARD_IO_LOCK:
            self.state = self._fresh_state()
            for p in (self.state_path, self.inbox_path):
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass

    def seed_closed(self, entries: list[dict]) -> list[str]:
        """登记人工已结案班次（幂等）。entries: shift_id/case_id/..."""
        added = []
        with BOARD_IO_LOCK:
            for e in entries:
                sid = e["shift_id"]
                if sid not in self.state["closed"]:
                    self.state["closed"][sid] = {
                        "shift_id": sid,
                        "case_id": e.get("case_id", f"CASE-{sid[-7:]}"),
                        "closed_by": e.get("closed_by", "队长·林岚"),
                        "closed_at": e.get("closed_at", now_iso()),
                        "note": e.get("note", "人工已结案，禁止重复派单"),
                    }
                    added.append(sid)
            self.save()
        return added

    def ingest(self, candidates: list[dict]) -> dict:
        """把筛选候选挂进复核队列；已结案班次直接落为拦截态。"""
        counts = {"ingested": 0, "pending": 0, "already_closed": 0,
                  "existing": 0}
        with BOARD_IO_LOCK:
            for c in candidates:
                cid = c["candidate_id"]
                sid = c["shift_id"]
                if cid in self.state["items"]:
                    counts["existing"] += 1
                    continue
                if sid in self.state["closed"]:
                    case = self.state["closed"][sid]
                    item = {
                        "candidate_id": cid, "shift_id": sid,
                        "rank": c.get("rank"), "candidate": c,
                        "status": STATUS_ALREADY_CLOSED,
                        "decision": None, "decided_by": None,
                        "decided_at": None, "reason": None, "task_id": None,
                        "events": [
                            {"type": "ingested", "at": now_iso(),
                             "prediction_version": c.get("prediction_version")},
                            {"type": "closed_case_blocked",
                             "case_id": case["case_id"],
                             "closed_by": case["closed_by"]},
                        ],
                    }
                    counts["already_closed"] += 1
                else:
                    item = {
                        "candidate_id": cid, "shift_id": sid,
                        "rank": c.get("rank"), "candidate": c,
                        "status": STATUS_PENDING,
                        "decision": None, "decided_by": None,
                        "decided_at": None, "reason": None, "task_id": None,
                        "events": [
                            {"type": "ingested", "at": now_iso(),
                             "prediction_version": c.get("prediction_version"),
                             "vehicle_id": c.get("vehicle_id"),
                             "actual_arrival_at": c.get("actual_arrival_at")},
                        ],
                    }
                    counts["pending"] += 1
                self.state["items"][cid] = item
                counts["ingested"] += 1
            self.save()
        return counts

    def _append_inbox(self, task: dict) -> None:
        with self.inbox_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(task, ensure_ascii=False,
                                separators=(",", ":")) + "\n")
            fh.flush()

    def _apply_decision(self, cid: str, decision: str, by: str,
                        reason: str | None) -> dict:
        item = self.state["items"].get(cid)
        if item is None:
            raise KeyError(f"unknown candidate {cid}")
        if item["status"] in TERMINAL_STATUSES:
            item["idempotent"] = True
            return item
        if item["shift_id"] in self.state["closed"]:
            item["status"] = STATUS_ALREADY_CLOSED
            item["events"].append({"type": "decision_blocked_closed",
                                   "at": now_iso(), "by": by})
            raise ClosedCaseError(
                f"班次 {item['shift_id']} 已人工结案 "
                f"({self.state['closed'][item['shift_id']]['case_id']})，"
                f"不得重复派单")

        at = now_iso()
        c = item["candidate"]
        if decision == "approve":
            task_id = S.task_id_for_index(c["shift_index"])
            if task_id not in self.state["tasks"]:
                task = {
                    "task_id": task_id,
                    "candidate_id": cid,
                    "shift_id": c["shift_id"],
                    "shift_index": c["shift_index"],
                    "route_id": c["route_id"],
                    "origin_name": c["origin_name"],
                    "dest_name": c["dest_name"],
                    "prediction_version": c["prediction_version"],
                    "model_version": c["model_version"],
                    "predicted_arrival_at": c["predicted_arrival_at"],
                    "actual_arrival_at": c["actual_arrival_at"],
                    "vehicle_id": c["vehicle_id"],
                    "onboard_record_id": c["onboard_record_id"],
                    "deviation_sec": c["deviation_sec"],
                    "field_sign_id": c.get("field_sign_id"),
                    "decided_by": by,
                    "decided_at": at,
                    "dispatched_at": at,
                    "sink": "road-patrol-seat",
                    "status": "dispatched",
                }
                self.state["tasks"][task_id] = task
            item["task_id"] = task_id
            item["status"] = STATUS_APPROVED
            item["decision"] = "approve"
        elif decision == "reject":
            item["status"] = STATUS_REJECTED
            item["decision"] = "reject"
        elif decision == "close":
            case_id = f"CASE-{c['shift_id'][-7:]}"
            self.state["closed"][item["shift_id"]] = {
                "shift_id": item["shift_id"], "case_id": case_id,
                "closed_by": by, "closed_at": at,
                "note": reason or "队长复核后人工结案",
            }
            item["status"] = STATUS_CLOSED
            item["decision"] = "close"
        else:
            raise ValueError(f"unknown decision {decision!r}")
        item["decided_by"] = by
        item["decided_at"] = at
        item["reason"] = reason
        item["events"].append({"type": f"decision_{decision}", "at": at,
                               "by": by, "reason": reason,
                               "task_id": item.get("task_id")})
        return item

    def decide(self, candidate_id: str, decision: str, *,
               by: str = "队长·林岚", reason: str | None = None) -> dict:
        with BOARD_IO_LOCK:
            item = self._apply_decision(candidate_id, decision, by, reason)
            if (decision == "approve" and item.get("task_id")
                    and not item.get("idempotent")):
                task = self.state["tasks"].get(item["task_id"])
                if task is not None:
                    self._append_inbox(task)
            self.save()
            return item

    def decide_many(self, candidate_ids: list[str], decision: str, *,
                     by: str = "队长·林岚", reason: str | None = None
                     ) -> dict:
        results = {"approved": 0, "rejected": 0, "closed": 0,
                   "idempotent": 0, "blocked": 0, "errors": []}
        inbox_batch: list[dict] = []
        with BOARD_IO_LOCK:
            for cid in candidate_ids:
                try:
                    before = self.state["items"].get(cid, {}).get("status")
                    item = self._apply_decision(cid, decision, by, reason)
                    if item.get("idempotent"):
                        results["idempotent"] += 1
                    elif item["status"] == STATUS_APPROVED:
                        results["approved"] += 1
                        tid = item["task_id"]
                        if tid and self.state["tasks"].get(tid):
                            inbox_batch.append(self.state["tasks"][tid])
                    elif item["status"] == STATUS_REJECTED:
                        results["rejected"] += 1
                    elif item["status"] == STATUS_CLOSED:
                        results["closed"] += 1
                    elif before == STATUS_ALREADY_CLOSED:
                        results["blocked"] += 1
                except ClosedCaseError as exc:
                    results["blocked"] += 1
                    results["errors"].append(str(exc))
            if inbox_batch:
                with self.inbox_path.open("a", encoding="utf-8") as fh:
                    for task in inbox_batch:
                        fh.write(json.dumps(task, ensure_ascii=False,
                                             separators=(",", ":")) + "\n")
            self.save()
        return results

    def snapshot(self) -> dict:
        items = sorted(self.state["items"].values(),
                       key=lambda it: (it["candidate"].get("rank") or 10**9,
                                       it["candidate_id"]))
        counts: dict[str, int] = {}
        for it in items:
            counts[it["status"]] = counts.get(it["status"], 0) + 1
        tasks = list(self.state["tasks"].values())
        return {
            "format": S.BOARD_FORMAT,
            "counts": counts,
            "total_items": len(items),
            "items": items,
            "closed": list(self.state["closed"].values()),
            "tasks": tasks,
            "inbox_count": len(tasks),
        }


def reset_review_queue() -> dict:
    """从最近一次验收保存的候选重建待复核队列，保留夹具结案登记。"""
    acc_path = S.ACCEPTANCE_PATH
    if not acc_path.exists():
        raise FileNotFoundError("尚未运行路巡验收，缺少 acceptance.json")
    acc = json.loads(acc_path.read_text(encoding="utf-8"))
    candidates = acc.get("candidates", [])
    plan_dict = acc.get("data", {}).get("plan", {})
    board = PatrolBoard()
    board.reset()
    closed_entries = [
        {"shift_id": S.shift_id(i), "case_id": f"CASE-OLD-{k + 1:03d}",
         "closed_by": "队长·林岚",
         "note": "上一轮路巡人工已结案（重置队列时保留）"}
        for k, i in enumerate(plan_dict.get("closed_seed", []))
    ]
    board.seed_closed(closed_entries)
    board.ingest(candidates)
    return board.snapshot()
