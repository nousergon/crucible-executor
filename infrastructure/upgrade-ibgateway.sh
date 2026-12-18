#!/bin/bash
# Upgrade IB Gateway on the trader box to a named IBKR standalone build.
#
#   sudo bash /home/ec2-user/alpha-engine/infrastructure/upgrade-ibgateway.sh <build>
#
# <build> is the build the operator expects IBKR's latest-standalone installer
# to carry, as in its jts4launch-<build>.jar (1054 for 10.54). The script
# refuses to swap in anything else.
#
# Why (alpha-engine-config-I16299): IBKR retires old gateway builds. On
# 2026-12-17 build 1044.1g was refused at login ("The version of the application
# you are running, 1044.1g, is no longer supported."), the API port never
# opened and the trader session failed. This script is the fix that was run by
# hand that day, made repeatable, fail-closed and reversible.
# executor/ibgateway_health.py names it in the HUMAN ACTION when IBC logs that
# dialog, and in the IB warning 2172 alert ahead of the date.
#
# Standard. IBKR ships the gateway only as an install4j installer: no RPM,
# no repository, no checksum. A package manager or image-based deploy would
# need us to build and host that package first. So this is the blue/green
# directory swap: stage the new build beside the live one, verify it, rename
# it into place, keep the old one and rename it back on any failure.
#
# Order. Every step that can fail before the swap leaves the live install
# untouched; every step after it rolls back.
#   1. ibgateway.service's LoadState, proven: "loaded" is an upgrade,
#      "not-found" a first install; anything else, or a failed query, aborts.
#   2. the readiness allocation, proven before anything stops: the market
#      notices' read-only client id, read from their unit's environment, is
#      checked against the trader's env file (never the trader's session or
#      master id, never v1's).
#   3. maintenance exclusion: a runtime drop-in on every alpha-engine-*
#      service and timer makes systemd refuse to start it, then the script
#      refuses if any alpha-engine-* service is still running. `systemctl mask
#      --runtime` is not used: these units live in /etc/systemd/system, which
#      outranks the /run mask, so the mask would not take effect (probed with
#      `systemctl --root`: the unit stayed "disabled", not "masked-runtime").
#      Runtime drop-ins merge from every directory, so they apply. They are
#      removed in the EXIT trap; under /run they also go at reboot.
#   4. download the latest-standalone installer, log its sha256, install it
#      into a staging dir (~/ibgateway.new), check it has jars, .install4j,
#      ibgateway.vmoptions and jre/bin/java, and that its build is <build>.
#   5. stop ibgateway.service, move the live ~/ibgateway to a unique backup
#      (~/ibgateway.<old build>-old.<epoch>, never deleted), move the staged
#      install into place;
#   6. recreate the ~/ibgateway/<TWS_MAJOR_VRSN> links IBC looks for (the
#      number in ~/ibc/gatewaystart.sh is left as it is) and point
#      .install4j/{pref,inst}_jre.cfg at ~/ibgateway/jre: the installer records
#      a temporary JRE it then deletes, and IBC fails with "Can't find
#      suitable Java installation";
#   7. start ibgateway.service and wait up to 120 s for a read-only API
#      session that sees a PAPER account (executor.ibgateway_health --api-ready).
# Until step 7 passes, the EXIT trap rolls back: the new install goes to
# ~/ibgateway.failed.<epoch>, the backup comes back, ibgateway.service restarts
# on it, the IBC log tail is printed and the script exits non-zero.
#
# First install (LoadState not-found): steps 2, 5's stop and 7 are skipped and
# the script says to install the unit (DOCS.md section 7).

# on_exit (and the helpers it calls) run from the EXIT trap, which shellcheck
# does not follow.
# shellcheck disable=SC2329
set -euo pipefail

USER_NAME="ec2-user"
# The UPGRADE_IBGW_* overrides exist only so tests/test_upgrade_ibgateway.py
# can run the script against a scratch home with stubbed systemctl/sudo/curl.
USER_HOME="${UPGRADE_IBGW_HOME:-/home/ec2-user}"
RUNTIME_UNIT_DIR="${UPGRADE_IBGW_RUNTIME_UNIT_DIR:-/run/systemd/system}"
GATEWAY_DIR="$USER_HOME/ibgateway"
STAGING_DIR="$USER_HOME/ibgateway.new"
IBC_START="$USER_HOME/ibc/gatewaystart.sh"
IBC_LOG_DIR="$USER_HOME/ibc/logs"
INSTALLER_URL="https://download2.interactivebrokers.com/installers/ibgateway/latest-standalone/ibgateway-latest-standalone-linux-x64.sh"
# The unit that owns the read-only client id this script's handshake uses.
ALLOCATION_UNIT="alpha-engine-v2-market-open-alert.service"
CLIENT_ID_VAR="CRUCIBLE_V2_ALERT_IB_CLIENT_ID"
DROP_IN="90-ibgateway-maintenance.conf"
READY_WAIT_S=120
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GATEWAY_PYTHON="${UPGRADE_IBGW_PYTHON:-$REPO_DIR/.venv/bin/python}"
ENV_FILE_ARGS=()
if [ -n "${UPGRADE_IBGW_TRADER_ENV:-}" ]; then
    ENV_FILE_ARGS=(--env-file "$UPGRADE_IBGW_TRADER_ENV")
fi
STAMP="$(date +%s)"

log() { echo "[upgrade-ibgateway] $*"; }
die() { echo "[upgrade-ibgateway] ERROR: $*" >&2; exit 1; }
as_user() { sudo -u "$USER_NAME" HOME="$USER_HOME" "$@"; }
health() { (cd "$REPO_DIR" && as_user "$@" "$GATEWAY_PYTHON" -m executor.ibgateway_health "${HEALTH_ARGS[@]}"); }

[ "$#" -eq 1 ] && [[ "$1" =~ ^[0-9]+$ ]] || die "usage: upgrade-ibgateway.sh <build>, e.g. 1054"
EXPECTED_BUILD="$1"

# The build number of an install, from its jts4launch-<build>.jar; "unknown"
# when it cannot be read.
jar_build() {
    local jar
    jar="$(find "$1/jars" -maxdepth 1 -name 'jts4launch-*.jar' 2>/dev/null | head -n 1 || true)"
    if [[ "$jar" =~ jts4launch-([0-9]+)\.jar$ ]]; then
        echo "${BASH_REMATCH[1]}"
    else
        echo "unknown"
    fi
}

ibc_log_tail() {
    if [ -x "$GATEWAY_PYTHON" ]; then
        HEALTH_ARGS=(--ibc-log-tail --log-dir "$IBC_LOG_DIR")
        health >&2 || true
    fi
}

# ── Maintenance exclusion ────────────────────────────────────────────────────
excluded=()    # units that carry this run's drop-in

exclude_units() {
    local units unit
    units="$(systemctl list-unit-files --no-legend --no-pager --plain --type=service,timer 'alpha-engine-*')" \
        || die "could not enumerate alpha-engine units"
    while read -r unit _; do
        [ -n "$unit" ] || continue
        mkdir -p "$RUNTIME_UNIT_DIR/$unit.d"
        excluded+=("$unit")
        cat > "$RUNTIME_UNIT_DIR/$unit.d/$DROP_IN" <<'CONF'
# Written by infrastructure/upgrade-ibgateway.sh for the IB Gateway swap and
# removed when it exits: systemd refuses to start this unit until then.
[Unit]
AssertPathExists=/run/alpha-engine-ibgateway-upgrade-in-progress/never
CONF
    done <<< "$units"
    systemctl daemon-reload || die "systemctl daemon-reload failed after excluding units"
    log "starts refused for ${#excluded[@]} alpha-engine unit(s) until this script exits"
}

release_units() {
    local unit
    [ "${#excluded[@]}" -gt 0 ] || return 0
    for unit in "${excluded[@]}"; do
        rm -f "$RUNTIME_UNIT_DIR/$unit.d/$DROP_IN"
        rmdir "$RUNTIME_UNIT_DIR/$unit.d" 2>/dev/null || true
    done
    if systemctl daemon-reload; then
        echo "[upgrade-ibgateway] alpha-engine unit starts allowed again" >&2
    else
        echo "[upgrade-ibgateway] ERROR: daemon-reload failed; run: sudo systemctl daemon-reload" >&2
    fi
    excluded=()
}

require_idle_services() {
    local busy
    busy="$(systemctl list-units --all --plain --no-legend --no-pager --type=service \
        --state=active,activating,reloading,deactivating 'alpha-engine-*')" \
        || die "could not read alpha-engine service state"
    [ -z "$busy" ] || die "alpha-engine services are running: $busy"
}

# ── Rollback ─────────────────────────────────────────────────────────────────
success=0
work_dir=""
backup=""      # set once the live install has been moved aside
swapped=0      # set once the new install is at $GATEWAY_DIR
stopped=0      # set once this script stopped ibgateway.service
staged=0       # set once this run created $STAGING_DIR

on_exit() {
    local rc=$?
    [ -n "$work_dir" ] && rm -rf "$work_dir"
    if [ "$success" -ne 1 ]; then
        echo "[upgrade-ibgateway] FAILED (exit $rc); rolling back" >&2
        if [ "$stopped" -eq 1 ]; then
            systemctl stop ibgateway || true
        fi
        if [ "$swapped" -eq 1 ] && [ -e "$GATEWAY_DIR" ]; then
            mv "$GATEWAY_DIR" "$USER_HOME/ibgateway.failed.$STAMP" \
                && echo "[upgrade-ibgateway] failed install kept at $USER_HOME/ibgateway.failed.$STAMP" >&2
        fi
        # Staging is this run's own scratch install; never the live one.
        if [ "$staged" -eq 1 ] && [ -e "$STAGING_DIR" ]; then
            rm -rf "$STAGING_DIR"
        fi
        if [ -n "$backup" ] && [ -e "$backup" ] && [ ! -e "$GATEWAY_DIR" ]; then
            mv "$backup" "$GATEWAY_DIR" && echo "[upgrade-ibgateway] restored $GATEWAY_DIR from $backup" >&2
        fi
        if [ "$stopped" -eq 1 ]; then
            systemctl start ibgateway \
                && echo "[upgrade-ibgateway] ibgateway.service restarted on the previous install" >&2
        fi
        ibc_log_tail
    fi
    release_units
    [ "$success" -eq 1 ] || exit 1
}
trap on_exit EXIT
trap 'exit 130' INT TERM HUP

# ── Preconditions ────────────────────────────────────────────────────────────
[ "$(id -u)" -eq 0 ] || die "run with sudo"
[ -f "$IBC_START" ] || die "$IBC_START not found; install IBC first (DOCS.md section 6)"
[ ! -e "$STAGING_DIR" ] || die "$STAGING_DIR exists (an earlier run?); move it away and rerun"

# IBC's version directory, e.g. TWS_MAJOR_VRSN=1044 -> ~/ibgateway/1044.
ibc_version="$(sed -n 's/^[[:space:]]*TWS_MAJOR_VRSN=["'\'']\{0,1\}\([0-9][0-9]*\).*/\1/p' "$IBC_START" | tail -n 1)"
[ -n "$ibc_version" ] || die "no TWS_MAJOR_VRSN=<number> in $IBC_START"
log "IBC expects the gateway under $GATEWAY_DIR/$ibc_version"

# 1. The gateway unit's state, proven. Only "not-found" means a first install.
load_state="$(systemctl show -p LoadState --value ibgateway.service)" \
    || die "could not read ibgateway.service's LoadState"
case "$load_state" in
    loaded) has_unit=1 ;;
    not-found) has_unit=0 ;;
    *) die "ibgateway.service LoadState is '$load_state'; expected loaded or not-found" ;;
esac
if [ -e "$GATEWAY_DIR" ] && [ "$(jar_build "$GATEWAY_DIR")" = "$EXPECTED_BUILD" ]; then
    die "build $EXPECTED_BUILD is already installed at $GATEWAY_DIR"
fi

# 2. The readiness handshake's client id, proven before anything stops.
client_id=""
if [ "$has_unit" -eq 1 ]; then
    [ -x "$GATEWAY_PYTHON" ] || die "gateway probe interpreter missing: $GATEWAY_PYTHON"
    unit_env="$(systemctl show -p Environment --value "$ALLOCATION_UNIT")" \
        || die "could not read $ALLOCATION_UNIT's environment"
    for pair in $unit_env; do
        case "$pair" in "$CLIENT_ID_VAR"=*) client_id="${pair#*=}" ;; esac
    done
    [ -n "$client_id" ] || die "$ALLOCATION_UNIT sets no $CLIENT_ID_VAR"
    HEALTH_ARGS=(--api-ready --check-only "${ENV_FILE_ARGS[@]}")
    health env "$CLIENT_ID_VAR=$client_id" || die "client id $client_id refused for the readiness session"
    log "readiness session: read-only, client id $client_id from $ALLOCATION_UNIT"
fi

# 3. Nothing may start, then nothing may be running.
exclude_units
require_idle_services

# 4. Download and install into staging; check it before touching the live install.
work_dir="$(as_user mktemp -d "$USER_HOME/.ibgateway-upgrade.XXXXXX")"
installer="$work_dir/ibgateway-latest-standalone-linux-x64.sh"
log "downloading $INSTALLER_URL"
as_user curl -fL --retry 3 -o "$installer" "$INSTALLER_URL"
log "installer sha256 $(sha256sum "$installer" | cut -d' ' -f1)"
as_user chmod +x "$installer"
log "installing into staging $STAGING_DIR"
staged=1
as_user "$installer" -q -dir "$STAGING_DIR"
for item in jars .install4j ibgateway.vmoptions; do
    [ -e "$STAGING_DIR/$item" ] || die "$STAGING_DIR/$item missing after install"
done
[ -x "$STAGING_DIR/jre/bin/java" ] || die "$STAGING_DIR/jre/bin/java missing; the installer did not bundle a JRE"
new_build="$(jar_build "$STAGING_DIR")"
[ "$new_build" = "$EXPECTED_BUILD" ] \
    || die "the installer staged build $new_build, not the expected $EXPECTED_BUILD; nothing live was touched"
log "staged build $new_build"

# 5. Stop, back up, swap.
if [ "$has_unit" -eq 1 ]; then
    log "stopping ibgateway.service"
    stopped=1
    systemctl stop ibgateway
fi
if [ -e "$GATEWAY_DIR" ]; then
    old_build="$(jar_build "$GATEWAY_DIR")"
    backup_target="$USER_HOME/ibgateway.${old_build}-old.$STAMP"
    log "moving $GATEWAY_DIR to $backup_target"
    mv "$GATEWAY_DIR" "$backup_target"
    backup="$backup_target"
fi
mv "$STAGING_DIR" "$GATEWAY_DIR"
swapped=1

# 6. The links IBC follows, and the bundled JRE where install4j and IBC look.
as_user mkdir -p "$GATEWAY_DIR/$ibc_version"
for item in jars .install4j ibgateway.vmoptions; do
    as_user ln -sfn "$GATEWAY_DIR/$item" "$GATEWAY_DIR/$ibc_version/$item"
done
jre="$GATEWAY_DIR/jre"
for cfg in pref_jre.cfg inst_jre.cfg; do
    echo "$jre" | as_user tee "$GATEWAY_DIR/.install4j/$cfg" > /dev/null
done
log "JRE recorded as $jre"

if [ "$has_unit" -eq 0 ]; then
    success=1
    log "build $new_build installed; ibgateway.service is not installed yet: install it (DOCS.md section 7) and start it"
    exit 0
fi

# 7. Start and wait for a read-only paper-account handshake.
log "starting ibgateway.service"
systemctl start ibgateway
HEALTH_ARGS=(--api-ready "${ENV_FILE_ARGS[@]}")
if health env "$CLIENT_ID_VAR=$client_id" timeout "$READY_WAIT_S"; then
    success=1
    log "IB Gateway build $new_build passed a read-only paper-account API handshake"
    [ -z "$backup" ] || log "previous install kept at $backup"
    exit 0
fi
die "no read-only paper-account API handshake within ${READY_WAIT_S}s on build $new_build"
