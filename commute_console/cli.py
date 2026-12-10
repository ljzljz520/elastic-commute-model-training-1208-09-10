"""Command line entry point for the commute model console.

Examples
--------
python -m commute_console.cli init-data       # generate example + 200k data
python -m commute_console.cli build-base      # train example base checkpoint
python -m commute_console.cli demo            # run every scenario + verification
python -m commute_console.cli verify         # acceptance checks -> var/report.json
python -m commute_console.cli stress-time      # timed recovery -> first prediction
python -m commute_console.cli serve --port 8000
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import data, scenarios, verify as verify_mod
from .checkpoint import save_json_atomic


def cmd_init_data(_args):
    data.ensure_artifacts()
    print(f"example trips -> {data.EXAMPLE_PATH} ({data.EXAMPLE_PATH.stat().st_size} bytes)")
    print(f"stress store  -> {data.STRESS_PATH} ({data.STRESS_PATH.stat().st_size} bytes)")


def cmd_build_base(_args):
    ckpt, ledger, steps, routes, elapsed = scenarios.build_example_base()
    print(f"base checkpoint -> {data.CKPT_BASE}")
    print(f"sealed steps: {sorted(ledger.sealed)}; map_version={ledger.map_version}; "
          f"elapsed={elapsed:.3f}s; routes at {[r['step'] for r in routes]}")


def cmd_demo(_args):
    report = verify_mod.run_all()
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"\nreport -> {data.VAR_DIR / 'report.json'}")
    return 0 if report["ok"] else 1


def cmd_verify(_args):
    report = verify_mod.run_all()
    print(verify_mod.format_report(report))
    return 0 if report["ok"] else 1


def cmd_stress_time(args):
    result = scenarios.run_stress_recovery_only(seats=args.seats, cores=args.cores)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["within_budget"] else 2


def cmd_patrol(args):
    from .patrol import schema as PS
    from .patrol.scenario import run_patrol_acceptance, prepare_effective_model
    from .patrol.dataset import ensure_patrol_data
    from .patrol.engine import PatrolEngine

    if args.stage == "build":
        plan = PS.ArrivalPlan.create()
        prep = prepare_effective_model(plan, cores=args.cores)
        _plan, signs = ensure_patrol_data(plan=plan, calib_w=prep["w9"])
        print(f"effective checkpoint -> {PS.PATROL_CKPT_PATH} "
              f"(map-v{PS.EFFECTIVE_MAP_VERSION}, fingerprint={prep['fingerprint']})")
        print(f"arrival records      -> {PS.ARRIVAL_PATH} "
              f"({PS.ARRIVAL_N} records, {PS.ARRIVAL_REC_SIZE}B each)")
        print(f"field signatures     -> {PS.SIGNATURES_PATH} ({len(signs)} slips)")
        print(f"step1 delay diff     -> {prep['delay_max_abs_diff_sec']:.3e}s "
              f"(tol {PS.CONSISTENCY_TOL_SEC}s)")
        return 0

    if args.stage == "scan":
        if not PS.ARRIVAL_PATH.exists():
            print(f"缺少到站库 {PS.ARRIVAL_PATH}，请先运行: "
                  f"python -m commute_console.cli patrol --stage build", file=sys.stderr)
            return 2
        engine = PatrolEngine.from_checkpoint(PS.PATROL_CKPT_PATH)
        result = engine.scan(PS.ARRIVAL_PATH, parallel=True, cores=args.cores)
        summary = {
            "wall_sec": result.wall_sec,
            "cores": result.cores,
            "candidates": len(result.candidates),
            "over_limit_shifts": len(result.over_limit_ids),
            "duplicate_folded": result.duplicate_folded,
            "budget_sec": PS.FILTER_BUDGET_SEC,
            "within_budget": result.wall_sec <= PS.FILTER_BUDGET_SEC,
            "top10": [{"rank": c["rank"], "shift_id": c["shift_id"],
                       "route_id": c["route_id"],
                       "deviation_sec": c["deviation_sec"],
                       "prediction_version": c["prediction_version"],
                       "vehicle_id": c["vehicle_id"]}
                      for c in result.candidates[:10]],
            "tasks": result.tasks,
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["within_budget"] and len(result.candidates) == PS.TOP_K else 2

    result = run_patrol_acceptance(cores=args.cores)
    for c in result["checks"]:
        mark = "PASS" if c["ok"] else "FAIL"
        print(f"[{mark}] {c['id']:<28} {c['title']}")
        print(f"        {c['detail']}")
    s = result["summary"]
    print("-" * 78)
    print(f"路巡验收合计 {s['total']} 项：通过 {s['passed']}，失败 {s['failed']}；"
          f"总耗时 {result['elapsed_total_sec']}s；"
          f"筛选 {result['performance']['elapsed_sec']}s / "
          f"预算 {PS.FILTER_BUDGET_SEC}s")
    print(f"acceptance -> {PS.ACCEPTANCE_PATH}")
    return 0 if result["ok"] else 1


def cmd_serve(args):
    from .server import serve
    serve(host=args.host, port=args.port)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="commute_console",
                                     description="可切换席位规模的通勤模型控制台")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-data", help="生成示例行程与 20 万条压力数据")
    sub.add_parser("build-base", help="用示例行程训练基础存档点（8 步）")
    sub.add_parser("demo", help="运行全部场景与验收检查")
    sub.add_parser("verify", help="运行全部验收检查并写出 var/report.json")

    p_time = sub.add_parser("stress-time", help="计时：恢复读档到首份全站预测")
    p_time.add_argument("--seats", type=int, default=4)
    p_time.add_argument("--cores", type=int, default=4)

    p_patrol = sub.add_parser("patrol", help="路巡派单助手：build / scan / acceptance")
    p_patrol.add_argument("--stage", choices=("build", "scan", "acceptance"),
                          default="acceptance", help="build=读档续训+造数；scan=仅计时筛选；acceptance=完整验收")
    p_patrol.add_argument("--cores", type=int, default=4)

    p_serve = sub.add_parser("serve", help="启动 Web 控制台")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    handlers = {
        "init-data": cmd_init_data,
        "build-base": cmd_build_base,
        "demo": cmd_demo,
        "verify": cmd_verify,
        "stress-time": cmd_stress_time,
        "patrol": cmd_patrol,
        "serve": cmd_serve,
    }
    rc = handlers[args.cmd](args)
    if rc is not None:
        sys.exit(rc)


if __name__ == "__main__":
    main()
