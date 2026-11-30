#!/usr/bin/env bash
# Switch cleanly between ClearML (primary) and legacy gpu_queue.py (fallback),
# backed by the single-source-of-truth config `ops/clearml_workers.yaml`.
#
# Usage:
#   ./ops/switch_scheduler.sh status
#   ./ops/switch_scheduler.sh clearml
#   ./ops/switch_scheduler.sh legacy
#   ./ops/switch_scheduler.sh sync
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SYNC="$SCRIPT_DIR/sync_clearml_workers.py"
CMD="${1:-status}"

case "$CMD" in
  status)
    exec python3 "$SYNC" --status
    ;;
  sync)
    python3 "$SYNC"
    echo ""
    exec python3 "$SYNC" --status
    ;;
  clearml)
    python3 "$SYNC" --set-scheduler clearml
    echo ""
    exec python3 "$SYNC" --status
    ;;
  legacy)
    python3 "$SYNC" --set-scheduler legacy
    echo ""
    exec python3 "$SYNC" --status
    ;;
  *)
    echo "Usage: $0 {status|sync|clearml|legacy}" >&2
    exit 2
    ;;
esac
