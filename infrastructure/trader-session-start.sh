#!/usr/bin/env bash
# Shared launcher for the live session and the pre-open import check.
set -euo pipefail

mode="${1:-}"
if [[ "$mode" == warmup ]]; then
    # Give a delayed calendar job only the time left before 09:20 ET.
    # Leave five seconds for dispatch and systemd's cgroup cleanup.
    stamp=$(TZ=America/New_York date '+%u %H%M%S %Z')
    read -r weekday clock zone <<< "$stamp"
    if [[ ! "$weekday" =~ ^[1-7]$ || ! "$clock" =~ ^[0-9]{6}$ || ! "$zone" =~ ^(EST|EDT)$ ]]; then
        echo "trader-warmup: could not read the New York clock" >&2
        exit 2
    fi
    elapsed=$((10#${clock:0:2} * 3600 + 10#${clock:2:2} * 60 + 10#${clock:4:2} - 9 * 3600))
    remaining=$((19 * 60 + 55 - elapsed))
    if (( weekday > 5 || elapsed < 0 || remaining <= 0 )); then
        echo "trader-warmup status=skipped outside the 09:00–09:20 ET window"
        exit 0
    fi
    # SIGKILL goes to timeout's entire process group, including the lock holder.
    exec timeout --signal=KILL "${remaining}s" bash "$0" session_warmup
fi

case "$mode" in
    daily_session|session_warmup) ;;
    *) echo "trader-session-start: invalid mode: $mode" >&2; exit 2 ;;
esac

bash "${BASH_SOURCE[0]%/*}/trader-provision.sh"
pinned="$HOME/crucible-trader/scripts/trader_pinned.sh"
if [[ "$mode" == daily_session ]]; then
    exec bash "$pinned" "$mode"
fi
bash "$pinned" "$mode"
echo "trader-warmup status=complete"
