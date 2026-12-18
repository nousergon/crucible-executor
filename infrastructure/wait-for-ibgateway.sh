#!/bin/bash
# Wait for IB Gateway to accept API connections on port 4002.
# Called by alpha-engine-morning.service before running main.py.
set -euo pipefail

PORT="${1:-4002}"
MAX_WAIT=120
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ARGS=()
if [ -n "${IBC_LOG_DIR:-}" ]; then
    LOG_ARGS=(--log-dir "$IBC_LOG_DIR")
fi

for i in $(seq 1 $MAX_WAIT); do
    if (echo > /dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then
        echo "IB Gateway ready on port $PORT after ${i}s"
        exit 0
    fi
    sleep 1
done

echo "ERROR: IB Gateway not ready on port $PORT after ${MAX_WAIT}s"
# Prefer the managed interpreter. The same stdlib-only module supplies the
# generic fallback when the managed environment cannot run the diagnosis.
module="$REPO_DIR/executor/ibgateway_health.py"
if ! "$REPO_DIR/.venv/bin/python" "$module" --retired-build-action "${LOG_ARGS[@]}"; then
    python3 "$module" --generic-action
fi
exit 1
