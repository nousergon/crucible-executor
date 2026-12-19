#!/usr/bin/env bash
# Shared launcher for the live session and the pre-open import check.
set -euo pipefail

mode="${1:-}"
if [[ "$mode" == warmup ]]; then
    # The log shipper reads the same completion deadline. Reserve five
    # seconds inside it for dispatch and systemd's cgroup cleanup.
    due=$(<"${BASH_SOURCE[0]%/*}/trader-warmup-deadline")
    if [[ ! "$due" =~ ^([01][0-9]|2[0-3]):[0-5][0-9]$ ]]; then
        echo "trader-warmup: invalid completion deadline" >&2
        exit 2
    fi
    cutoff=$((10#${due:0:2} * 3600 + 10#${due:3:2} * 60 - 5))
    stamp=$(TZ=America/New_York date '+%u %H%M%S %Z')
    read -r weekday clock zone <<< "$stamp"
    if [[ ! "$weekday" =~ ^[1-7]$ || ! "$clock" =~ ^[0-9]{6}$ || ! "$zone" =~ ^(EST|EDT)$ ]]; then
        echo "trader-warmup: could not read the New York clock" >&2
        exit 2
    fi
    now=$((10#${clock:0:2} * 3600 + 10#${clock:2:2} * 60 + 10#${clock:4:2}))
    remaining=$((cutoff - now))
    timer=alpha-engine-trader-warmup.timer
    calendar=$(systemctl show --property=TimersCalendar --value "$timer")
    # The installed timer has one weekday schedule in the New York clock.
    pattern='^\{ OnCalendar=Mon\.\.Fri \*-\*-\* (([01][0-9]|2[0-3]):([0-5][0-9]):([0-5][0-9])) America/New_York ; next_elapse=[^{}]*\}$'
    if [[ ! "$calendar" =~ $pattern ]]; then
        echo "trader-warmup: expected one weekday New York schedule from $timer" >&2
        exit 2
    fi
    start=${BASH_REMATCH[1]}
    start_seconds=$((10#${start:0:2} * 3600 + 10#${start:3:2} * 60 + 10#${start:6:2}))
    if (( weekday > 5 || now < start_seconds || remaining <= 0 )); then
        echo "trader-warmup status=skipped outside the ${start}–${due} ET window"
        exit 0
    fi
    # The warm-up runs as its own process group, and at the deadline one SIGKILL
    # reaches every process in it, including the lock holder. Not coreutils
    # timeout: GNU's reaches the group only by killing itself, and uutils'
    # (Ubuntu 26.04) kills the direct child alone, so grandchildren escape.
    set -m
    bash "$0" session_warmup &
    warmup=$!
    set +m
    sleep "$remaining" &
    deadline=$!
    wait -n "$warmup" "$deadline" || true
    if kill -0 "$warmup" 2>/dev/null; then
        kill -KILL -- "-$warmup" 2>/dev/null || true
        echo "trader-warmup status=killed before the ${due} ET completion deadline" >&2
    else
        kill "$deadline" 2>/dev/null || true
    fi
    status=0
    wait "$warmup" 2>/dev/null || status=$?
    exit "$status"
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
