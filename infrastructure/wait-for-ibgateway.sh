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
# Use the shared detector. Keep the generic action if the venv is unavailable.
if ! (cd "$REPO_DIR" && .venv/bin/python -m executor.ibgateway_health --retired-build-action "${LOG_ARGS[@]}"); then
    echo "HUMAN ACTION: check ibgateway.service and the IB Gateway login on the trader box"
fi
exit 1
