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
        "serve": cmd_serve,
    }
    rc = handlers[args.cmd](args)
    if rc is not None:
        sys.exit(rc)


if __name__ == "__main__":
    main()
