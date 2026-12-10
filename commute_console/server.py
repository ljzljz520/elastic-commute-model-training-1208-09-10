"""Stdlib HTTP server for the commute-model console.

No third-party dependencies: serves the static dashboard under ``web/`` and a
small JSON API over the artifacts produced by ``commute_console.scenarios``
and ``commute_console.verify``.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

from . import model, scenarios, data, verify as verify_mod, patrol
from .checkpoint import load_json, RUNS_DIR, VAR_DIR

WEB_DIR = Path(__file__).resolve().parent / "web"

PATROL_MUTATION_LOCK = threading.Lock()

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}

JOB_LOCK = threading.Lock()
JOB_STATE = {"name": None, "running": False, "ok": None, "error": None,
             "started_at": None, "finished_at": None, "message": ""}
JOB_THREAD = None


def _run_background_job(name: str, fn):
    global JOB_THREAD

    def worker():
        JOB_STATE.update(running=True, ok=None, error=None, name=name,
                         started_at=time.strftime("%H:%M:%S"),
                         finished_at=None, message="运行中…")
        try:
            result = fn()
            JOB_STATE.update(running=False, ok=True,
                             finished_at=time.strftime("%H:%M:%S"),
                             message=f"{name} 完成", result_summary=_safe_summary(name, result))
        except Exception:
            JOB_STATE.update(running=False, ok=False,
                             finished_at=time.strftime("%H:%M:%S"),
                             error=traceback.format_exc(limit=6),
                             message=f"{name} 失败")
        finally:
            with JOB_LOCK:
                JOB_THREAD = None

    with JOB_LOCK:
        if JOB_STATE["running"]:
            return False
        JOB_THREAD = threading.Thread(target=worker, daemon=True, name=f"job-{name}")
        JOB_THREAD.start()
    return True


def _safe_summary(name, result):
    if isinstance(result, dict):
        if name in ("verify", "patrol"):
            return result.get("summary")
        return {"name": result.get("name", name),
                "audit_ok": result.get("audit", {}).get("ok") if isinstance(result.get("audit"), dict) else None,
                "final_predictions": result.get("final_predictions")}
    return None


SCENARIO_FNS = {
    "base": lambda: scenarios.build_example_base()[0],
    "centralized": scenarios.run_centralized_reference,
    "seat3": lambda: scenarios.run_seat_continuation(3),
    "seat2": lambda: scenarios.run_seat_continuation(2),
    "halfbuild": scenarios.build_half_checkpoint,
    "half2": lambda: scenarios.run_half_recovery(2),
    "half3": lambda: scenarios.run_half_recovery(3),
    "stress": lambda: scenarios.run_stress_campaign(4, 4),
    "balance2": lambda: scenarios.run_balance_check(2),
    "balance3": lambda: scenarios.run_balance_check(3),
    "verify": verify_mod.run_all,
    "patrol": patrol.run_patrol_acceptance,
}


def _run_listing():
    items = []
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("*.json")):
            try:
                d = load_json(p)
                items.append({
                    "name": d.get("name", p.stem),
                    "file": p.name,
                    "title": d.get("title", p.stem),
                    "mode": d.get("mode", ""),
                    "seats": d.get("seats"),
                    "generated_at": d.get("generated_at", ""),
                    "audit_ok": d.get("audit", {}).get("ok") if isinstance(d.get("audit"), dict) else None,
                })
            except Exception:
                items.append({"name": p.stem, "file": p.name, "unreadable": True})
    return items


def _example_trip_index():
    idx = {}
    for t in data.load_example():
        idx[t[1]] = {"id": t[1], "o": t[2], "d": t[3], "hour": t[4], "weekend": t[5]}
    return idx


class Handler(BaseHTTPRequestHandler):
    server_version = "CommuteConsole/1.0"

    def log_message(self, fmt, *args):
        pass  # quiet; failures still visible via API job state

    # ---------------------------------------------------------- helpers
    def _send_json(self, obj, status=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path):
        if not path.is_file():
            self.send_error(404, "not found")
            return
        body = path.read_bytes()
        ctype = CONTENT_TYPES.get(path.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", 0) or 0)
        if not length:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            return {}

    # ---------------------------------------------------------- routing
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        q = parse_qs(parsed.query)
        try:
            if path == "/" or path == "/index.html":
                return self._send_file(WEB_DIR / "index.html")
            if path in ("/app.js", "/styles.css", "/patrol.js"):
                return self._send_file(WEB_DIR / path.lstrip("/"))
            if path == "/api/patrol/state":
                return self._send_json(patrol.server_state())
            if path == "/api/patrol/inbox":
                return self._send_json({"tasks": patrol.read_dispatch_inbox()})
            if path == "/api/network":
                return self._send_json(model.network_payload())
            if path == "/api/state":
                return self._send_json({
                    "report_exists": (VAR_DIR / "report.json").exists(),
                    "runs": _run_listing(),
                    "job": dict(JOB_STATE),
                    "live": scenarios.LIVE.status(),
                    "checkpoints": {
                        "base": data.CKPT_BASE.exists(),
                        "half": data.CKPT_HALF.exists(),
                        "stress": data.CKPT_STRESS_HALF.exists(),
                    },
                })
            if path == "/api/report":
                rp = VAR_DIR / "report.json"
                if rp.exists():
                    return self._send_json(load_json(rp))
                return self._send_json({"available": False}, status=404)
            if path == "/api/runs":
                return self._send_json({"runs": _run_listing()})
            if path.startswith("/api/run/"):
                name = Path(path[len("/api/run/"):]).name
                fp = RUNS_DIR / f"{name}.json"
                if fp.exists():
                    return self._send_json(load_json(fp))
                return self._send_json({"error": "run not found", "name": name}, status=404)
            if path == "/api/job":
                return self._send_json(dict(JOB_STATE))
            if path == "/api/live":
                return self._send_json(scenarios.LIVE.status())
            if path == "/api/lineage":
                return self._handle_lineage(q)
            self.send_error(404, "unknown route")
        except Exception:
            self._send_json({"error": traceback.format_exc(limit=4)}, status=500)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/api/verify":
                started = _run_background_job("verify", SCENARIO_FNS["verify"])
                return self._send_json({"started": started, "job": dict(JOB_STATE)})
            if path == "/api/scenario":
                name = body.get("name")
                if name not in SCENARIO_FNS:
                    return self._send_json({"error": f"unknown scenario {name}"}, status=400)
                started = _run_background_job(name, SCENARIO_FNS[name])
                return self._send_json({"started": started, "job": dict(JOB_STATE)})
            if path == "/api/live/start":
                st = scenarios.LIVE.start(int(body.get("seats", 4)))
                return self._send_json(st)
            if path == "/api/live/resize":
                st = scenarios.LIVE.resize(int(body.get("seats", 2)))
                return self._send_json(st)
            if path == "/api/live/round":
                r = scenarios.LIVE.run_round(body.get("seats"))
                return self._send_json({"round": r, "status": scenarios.LIVE.status()})
            if path == "/api/live/all":
                rounds = scenarios.LIVE.run_all(body.get("seats"))
                return self._send_json({"rounds": rounds, "status": scenarios.LIVE.status()})
            if path == "/api/patrol/decide":
                return self._patrol_decide(body, batch=False)
            if path == "/api/patrol/decide-batch":
                return self._patrol_decide(body, batch=True)
            if path == "/api/patrol/reset-queue":
                with PATROL_MUTATION_LOCK:
                    snap = patrol.reset_review_queue()
                return self._send_json({"reset": True, "counts": snap["counts"],
                                        "total_items": snap["total_items"]})
            self.send_error(404, "unknown route")
        except Exception:
            self._send_json({"error": traceback.format_exc(limit=5)}, status=500)

    def _patrol_decide(self, body: dict, *, batch: bool):
        decision = str(body.get("decision", "")).strip()
        by = str(body.get("by", "队长·林岚")).strip() or "队长·林岚"
        reason = body.get("reason")
        if decision not in ("approve", "reject", "close"):
            return self._send_json({"error": f"invalid decision {decision!r}"}, status=400)
        with PATROL_MUTATION_LOCK:
            board = patrol.PatrolBoard()
            if batch:
                ids = body.get("candidate_ids") or []
                if not isinstance(ids, list) or not ids:
                    return self._send_json({"error": "candidate_ids must be a non-empty list"},
                                          status=400)
                counts = board.decide_many([str(x) for x in ids], decision,
                                           by=by, reason=reason)
                return self._send_json({"ok": True, "counts": counts,
                                        "snapshot_counts": board.snapshot()["counts"]})
            cid = str(body.get("candidate_id", ""))
            if not cid:
                return self._send_json({"error": "candidate_id required"}, status=400)
            try:
                item = board.decide(cid, decision, by=by, reason=reason)
            except patrol.ClosedCaseError as exc:
                return self._send_json({"error": "closed_case_blocked",
                                        "detail": str(exc)}, status=409)
            except KeyError:
                return self._send_json({"error": f"unknown candidate {cid}"}, status=404)
            return self._send_json({"ok": True, "item": {
                "candidate_id": item["candidate_id"], "status": item["status"],
                "decision": item.get("decision"), "task_id": item.get("task_id"),
                "idempotent": bool(item.get("idempotent"))}})

    # ---------------------------------------------------------- lineage
    def _handle_lineage(self, q):
        run_name = q.get("run", ["centralized"])[0]
        step = int(q.get("step", ["1"])[0])
        page = max(1, int(q.get("page", ["1"])[0]))
        page_size = min(200, max(10, int(q.get("page_size", ["50"])[0])))

        if run_name == "stress":
            plan = data.build_stress_campaign_plan()
            spec = next((b for b in plan if b.step == step), None)
            if spec is None:
                return self._send_json({"error": f"stress step {step} unknown"}, status=404)
            total = spec.size
            start_i = spec.start + (page - 1) * page_size
            end_i = min(spec.end, start_i + page_size)
            records = list(data.read_bin_trip_records(data.STRESS_PATH, start_i, end_i))
            trips = [{
                "id": data.stress_trip_id(idx), "o": o, "d": d,
                "hour": hour, "weekend": weekend,
            } for idx, o, d, hour, weekend in records]
            return self._send_json({"run": run_name, "step": step, "total": total,
                                    "page": page, "page_size": page_size,
                                    "trips": trips, "range": [spec.start, spec.end]})

        fp = RUNS_DIR / f"{run_name}.json"
        if not fp.exists():
            return self._send_json({"error": f"run {run_name} not found"}, status=404)
        run = load_json(fp)
        step_obj = next((s for s in run.get("steps", []) if s["step"] == step), None)
        if step_obj is None or not step_obj.get("trip_ids"):
            return self._send_json({"error": f"step {step} has no trip lineage in {run_name}",
                                    "available_steps": [s["step"] for s in run.get("steps", [])]},
                                   status=404)
        ids = step_obj["trip_ids"]
        total = len(ids)
        page_ids = ids[(page - 1) * page_size: page * page_size]
        index = _example_trip_index()
        trips = [index.get(tid, {"id": tid}) for tid in page_ids]
        return self._send_json({"run": run_name, "step": step, "total": total,
                                "page": page, "page_size": page_size,
                                "trips": trips,
                                "ranges": step_obj.get("ranges", []),
                                "receipt_ids": step_obj.get("receipt_ids", [])})


def serve(host: str = "127.0.0.1", port: int = 8000):
    data.ensure_artifacts()
    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"通勤模型控制台已启动: http://{host}:{port}")
    print(f"静态目录: {WEB_DIR}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down…")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve()
