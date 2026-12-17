#!/bin/bash
# Wait for IB Gateway to accept API connections on port 4002.
# Called by alpha-engine-morning.service before running main.py.
set -euo pipefail

PORT="${1:-4002}"
MAX_WAIT=120
IBC_LOG_DIR="${IBC_LOG_DIR:-/home/ec2-user/ibc/logs}"

for i in $(seq 1 $MAX_WAIT); do
    if (echo > /dev/tcp/127.0.0.1/"$PORT") 2>/dev/null; then
        echo "IB Gateway ready on port $PORT after ${i}s"
        exit 0
    fi
    sleep 1
done

echo "ERROR: IB Gateway not ready on port $PORT after ${MAX_WAIT}s"
# alpha-engine-config-I16299: name the cause when IB has retired the installed
# build (the login dialog says "... is no longer supported"). Best effort: an
# unreadable log falls back to the generic action.
newest_log="$(find "$IBC_LOG_DIR" -maxdepth 1 -type f -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -n 1 | cut -d' ' -f2- || true)"
if [ -n "$newest_log" ] && grep -q "is no longer supported" < <(tail -c 524288 "$newest_log" 2>/dev/null || true); then
    echo "HUMAN ACTION: IB retired this gateway build: run infrastructure/upgrade-ibgateway.sh on the trader box"
else
    echo "HUMAN ACTION: check ibgateway.service and the IB Gateway login on the trader box"
fi
exit 1
