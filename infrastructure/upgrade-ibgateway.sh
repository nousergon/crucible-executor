#!/bin/bash
# Upgrade IB Gateway on the trader box to IBKR's latest standalone build.
#
#   sudo bash /home/ec2-user/alpha-engine/infrastructure/upgrade-ibgateway.sh
#
# Why (alpha-engine-config-I16299): IBKR retires old gateway builds. On
# 2026-12-17 build 1044.1g was refused at login ("The version of the application
# you are running, 1044.1g, is no longer supported."), the API port never
# opened and the trader session failed. This script is the fix that was run by
# hand that day, made repeatable and reversible. executor/ibgateway_health.py
# names this script in the HUMAN ACTION when it sees that dialog in the IBC
# log, and warns ahead of time from IB warning 2172.
#
# Order, chosen so that a failure at any step leaves the previous install
# running or restored:
#   1. refuse while an alpha-engine unit is running (it may be trading through
#      the gateway);
#   2. download the latest-standalone installer and install it into a STAGING
#      dir (~/ibgateway.new), then check that it has jars, .install4j,
#      ibgateway.vmoptions and jre/bin/java. Nothing live is touched yet;
#   3. stop ibgateway.service (absent on a first install: skipped);
#   4. move the live ~/ibgateway to a unique backup,
#      ~/ibgateway.<old build>-old.<epoch>. It is never deleted;
#   5. move the staging dir into place as ~/ibgateway;
#   6. recreate the ~/ibgateway/<TWS_MAJOR_VRSN> symlinks IBC looks for. The
#      number is read from ~/ibc/gatewaystart.sh and left as it is: IBC finds
#      the new build through the links;
#   7. point .install4j/pref_jre.cfg and inst_jre.cfg at ~/ibgateway/jre. The
#      installer records the temporary JRE it unpacked and then deleted (and
#      here, the staging path), and IBC then fails with "Can't find suitable
#      Java installation";
#   8. start ibgateway.service and wait up to 120 s for a read-only API handshake.
# Until step 8 completes the API handshake, an EXIT trap rolls back: the new install is
# moved to ~/ibgateway.failed.<epoch>, the backup is moved back, and
# ibgateway.service is restarted on the old build. The trap prints the IBC log
# tail and the script exits non-zero.
#
# First install: no ~/ibgateway and possibly no ibgateway.service yet. Steps 3
# and 4 are skipped; if the unit is not installed, step 8 is skipped too and
# the script says to install the unit (DOCS.md section 7).

# on_exit (and the helpers it calls) run from the EXIT trap, which shellcheck
# does not follow.
# shellcheck disable=SC2329
set -euo pipefail

USER_NAME="ec2-user"
# Overridable only so tests/test_upgrade_ibgateway.py can run the script
# against a scratch home with stubbed systemctl/sudo/curl.
USER_HOME="${UPGRADE_IBGW_HOME:-/home/ec2-user}"
GATEWAY_DIR="$USER_HOME/ibgateway"
STAGING_DIR="$USER_HOME/ibgateway.new"
IBC_START="$USER_HOME/ibc/gatewaystart.sh"
IBC_LOG_DIR="$USER_HOME/ibc/logs"
INSTALLER_URL="https://download2.interactivebrokers.com/installers/ibgateway/latest-standalone/ibgateway-latest-standalone-linux-x64.sh"
API_PORT="${API_PORT:-4002}"
READY_WAIT_S=120
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GATEWAY_PYTHON="${UPGRADE_IBGW_PYTHON:-$REPO_DIR/.venv/bin/python}"
STAMP="$(date +%s)"

log() { echo "[upgrade-ibgateway] $*"; }
die() { echo "[upgrade-ibgateway] ERROR: $*" >&2; exit 1; }
as_user() { sudo -u "$USER_NAME" HOME="$USER_HOME" "$@"; }

[ "$#" -eq 0 ] || die "usage: upgrade-ibgateway.sh"

require_idle_units() {
    local busy
    if ! busy="$(systemctl list-units --all --plain --no-legend --no-pager \
        --state=active,activating,reloading 'alpha-engine-*')"; then
        die "could not enumerate alpha-engine units"
    fi
    if [ -n "$busy" ]; then
        die "alpha-engine units are active, activating, or reloading: $busy"
    fi
}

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
        (cd "$REPO_DIR" && as_user "$GATEWAY_PYTHON" -m executor.ibgateway_health \
            --ibc-log-tail --log-dir "$IBC_LOG_DIR") >&2 || true
    fi
}

unit_installed() { systemctl cat ibgateway.service > /dev/null 2>&1; }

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
    if [ "$success" -eq 1 ]; then
        return
    fi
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
    exit 1
}
trap on_exit EXIT

# ── Preconditions ────────────────────────────────────────────────────────────
[ "$(id -u)" -eq 0 ] || die "run with sudo"
[ -f "$IBC_START" ] || die "$IBC_START not found; install IBC first (DOCS.md section 6)"
[ ! -e "$STAGING_DIR" ] || die "$STAGING_DIR exists (an earlier run?); move it away and rerun"

# 1. Nothing may be using the gateway.
require_idle_units

# IBC's version directory, e.g. TWS_MAJOR_VRSN=1044 -> ~/ibgateway/1044.
ibc_version="$(sed -n 's/^[[:space:]]*TWS_MAJOR_VRSN=["'\'']\{0,1\}\([0-9][0-9]*\).*/\1/p' "$IBC_START" | tail -n 1)"
[ -n "$ibc_version" ] || die "no TWS_MAJOR_VRSN=<number> in $IBC_START"
log "IBC expects the gateway under $GATEWAY_DIR/$ibc_version"

# 2. Download and install into staging; check it before touching the live install.
work_dir="$(as_user mktemp -d "$USER_HOME/.ibgateway-upgrade.XXXXXX")"
installer="$work_dir/ibgateway-latest-standalone-linux-x64.sh"
log "downloading $INSTALLER_URL"
as_user curl -fL --retry 3 -o "$installer" "$INSTALLER_URL"
as_user chmod +x "$installer"
log "installing into staging $STAGING_DIR"
staged=1
as_user "$installer" -q -dir "$STAGING_DIR"
for item in jars .install4j ibgateway.vmoptions; do
    [ -e "$STAGING_DIR/$item" ] || die "$STAGING_DIR/$item missing after install"
done
[ -x "$STAGING_DIR/jre/bin/java" ] || die "$STAGING_DIR/jre/bin/java missing; the installer did not bundle a JRE"
new_build="$(jar_build "$STAGING_DIR")"
log "staged build $new_build"

# 3. Stop the gateway (a first install may have no unit yet).
has_unit=0
if unit_installed; then
    has_unit=1
    [ -x "$GATEWAY_PYTHON" ] || die "gateway probe interpreter missing: $GATEWAY_PYTHON"
    log "stopping ibgateway.service"
    require_idle_units
    stopped=1
    systemctl stop ibgateway
else
    require_idle_units
    log "ibgateway.service is not installed; nothing to stop"
fi

# 4. Move the live install to a unique backup. Never deleted.
if [ -e "$GATEWAY_DIR" ]; then
    old_build="$(jar_build "$GATEWAY_DIR")"
    backup_target="$USER_HOME/ibgateway.${old_build}-old.$STAMP"
    log "moving $GATEWAY_DIR to $backup_target"
    mv "$GATEWAY_DIR" "$backup_target"
    backup="$backup_target"
fi

# 5. Staging into place.
mv "$STAGING_DIR" "$GATEWAY_DIR"
swapped=1

# 6. The links IBC follows.
as_user mkdir -p "$GATEWAY_DIR/$ibc_version"
for item in jars .install4j ibgateway.vmoptions; do
    as_user ln -sfn "$GATEWAY_DIR/$item" "$GATEWAY_DIR/$ibc_version/$item"
done

# 7. The bundled JRE, recorded where install4j and IBC look for it.
jre="$GATEWAY_DIR/jre"
for cfg in pref_jre.cfg inst_jre.cfg; do
    echo "$jre" | as_user tee "$GATEWAY_DIR/.install4j/$cfg" > /dev/null
done
log "JRE recorded as $jre"

# 8. Start and wait for a read-only API handshake.
if [ "$has_unit" -eq 0 ]; then
    success=1
    log "build $new_build installed; ibgateway.service is not installed yet: install it (DOCS.md section 7) and start it"
    exit 0
fi
log "starting ibgateway.service"
stopped=1
systemctl start ibgateway
if (cd "$REPO_DIR" && as_user timeout "$READY_WAIT_S" "$GATEWAY_PYTHON" \
    -m executor.ibgateway_health --api-ready "$API_PORT"); then
    success=1
    log "IB Gateway build $new_build passed the API handshake on port $API_PORT"
    if [ -n "$backup" ]; then
        log "previous install kept at $backup"
    fi
    exit 0
fi
die "API handshake on port $API_PORT failed within ${READY_WAIT_S}s on build $new_build"
