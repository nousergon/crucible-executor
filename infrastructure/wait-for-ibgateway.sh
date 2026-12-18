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
# The detector is stdlib-only, so the system interpreter can print the
# same action if the managed interpreter is unavailable.
cd "$REPO_DIR"
if ! .venv/bin/python -m executor.ibgateway_health --retired-build-action "${LOG_ARGS[@]}"; then
    python3 -m executor.ibgateway_health --retired-build-action "${LOG_ARGS[@]}"
fi
exit 1
