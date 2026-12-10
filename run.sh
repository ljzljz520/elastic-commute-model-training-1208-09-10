#!/usr/bin/env bash
# One-command entry point for the commute model console.
#   ./run.sh test    -> unit tests
#   ./run.sh verify  -> full acceptance verification (writes var/report.json)
#   ./run.sh serve   -> start the web console on http://127.0.0.1:8000
#   ./run.sh all     -> tests + verification + serve
set -euo pipefail
cd "$(dirname "$0")"

CMD="${1:-all}"
case "$CMD" in
  test)
    python3 -m unittest discover -s tests -v
    ;;
  verify)
    python3 -m commute_console.cli verify
    ;;
  serve)
    python3 -m commute_console.cli serve --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  all)
    python3 -m unittest discover -s tests
    python3 -m commute_console.cli verify
    exec python3 -m commute_console.cli serve --host 0.0.0.0 --port "${PORT:-8000}"
    ;;
  *)
    echo "usage: $0 {test|verify|serve|all}" >&2
    exit 2
    ;;
esac
