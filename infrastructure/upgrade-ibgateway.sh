#!/bin/bash
# Upgrade IB Gateway on the trader box to IBKR's latest standalone build.
#
#   sudo bash /home/ec2-user/alpha-engine/infrastructure/upgrade-ibgateway.sh
#
# Why (alpha-engine-config-I16299): IBKR retires old gateway builds. On
# 2026-12-17 build 1044.1g was refused at login ("The version of the application
# you are running, 1044.1g, is no longer supported."), the API port never
# opened and the trader session failed. This script is the fix that was run by
# hand that day, made repeatable. executor/ibgateway_health.py names this
# script in the HUMAN ACTION when it sees that dialog in the IBC log, and warns
# ahead of time from IB warning 2172.
#
# Steps:
#   1. download the latest-standalone installer as ec2-user (before anything is
#      stopped, so a failed download leaves the running gateway untouched);
#   2. stop ibgateway.service;
#   3. move ~/ibgateway aside to ~/ibgateway.<old build>-old (or remove it when
#      that backup already exists);
#   4. install silently into ~/ibgateway;
#   5. recreate the ~/ibgateway/<TWS_MAJOR_VRSN> symlinks IBC looks for. The
#      number is read from ~/ibc/gatewaystart.sh and left as it is: IBC finds
#      the new build through the links;
#   6. point .install4j/pref_jre.cfg and inst_jre.cfg at the bundled
#      ~/ibgateway/jre. The installer records the temporary JRE it unpacked and
#      then deleted, and IBC then fails with "Can't find suitable Java
#      installation";
#   7. start ibgateway.service and wait up to 120 s for the API port; exit
#      non-zero with the IBC log tail if it does not open.
set -euo pipefail

USER_NAME="ec2-user"
USER_HOME="/home/ec2-user"
GATEWAY_DIR="$USER_HOME/ibgateway"
IBC_START="$USER_HOME/ibc/gatewaystart.sh"
IBC_LOG_DIR="$USER_HOME/ibc/logs"
INSTALLER_URL="https://download2.interactivebrokers.com/installers/ibgateway/latest-standalone/ibgateway-latest-standalone-linux-x64.sh"
API_PORT="${API_PORT:-4002}"
PORT_WAIT_S=120

log() { echo "[upgrade-ibgateway] $*"; }
die() { echo "[upgrade-ibgateway] ERROR: $*" >&2; exit 1; }
as_user() { sudo -u "$USER_NAME" HOME="$USER_HOME" "$@"; }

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

newest_ibc_log() {
    find "$IBC_LOG_DIR" -maxdepth 1 -type f -printf '%T@ %p\n' 2>/dev/null \
        | sort -rn | head -n 1 | cut -d' ' -f2- || true
}

[ "$(id -u)" -eq 0 ] || die "run with sudo"
[ -f "$IBC_START" ] || die "$IBC_START not found; install IBC first (DOCS.md section 6)"

# IBC's version directory, e.g. TWS_MAJOR_VRSN=1044 -> ~/ibgateway/1044.
ibc_version="$(sed -n 's/^[[:space:]]*TWS_MAJOR_VRSN=["'\'']\{0,1\}\([0-9][0-9]*\).*/\1/p' "$IBC_START" | tail -n 1)"
[ -n "$ibc_version" ] || die "no TWS_MAJOR_VRSN=<number> in $IBC_START"
log "IBC expects the gateway under $GATEWAY_DIR/$ibc_version"

# 1. Download first.
work_dir="$(as_user mktemp -d "$USER_HOME/.ibgateway-upgrade.XXXXXX")"
trap 'rm -rf "$work_dir"' EXIT
installer="$work_dir/ibgateway-latest-standalone-linux-x64.sh"
log "downloading $INSTALLER_URL"
as_user curl -fL --retry 3 -o "$installer" "$INSTALLER_URL"
as_user chmod +x "$installer"

# 2. Stop the gateway.
log "stopping ibgateway.service"
systemctl stop ibgateway

# 3. Move the old install aside.
if [ -e "$GATEWAY_DIR" ]; then
    old_build="$(jar_build "$GATEWAY_DIR")"
    backup="$USER_HOME/ibgateway.${old_build}-old"
    if [ -e "$backup" ]; then
        log "backup $backup already exists; removing $GATEWAY_DIR"
        rm -rf "$GATEWAY_DIR"
    else
        log "moving $GATEWAY_DIR to $backup"
        mv "$GATEWAY_DIR" "$backup"
    fi
fi

# 4. Install.
log "installing into $GATEWAY_DIR"
as_user "$installer" -q -dir "$GATEWAY_DIR"
new_build="$(jar_build "$GATEWAY_DIR")"
log "installed build $new_build"

# 5. The links IBC follows.
as_user mkdir -p "$GATEWAY_DIR/$ibc_version"
for item in jars .install4j ibgateway.vmoptions; do
    [ -e "$GATEWAY_DIR/$item" ] || die "$GATEWAY_DIR/$item missing after install"
    as_user ln -sfn "$GATEWAY_DIR/$item" "$GATEWAY_DIR/$ibc_version/$item"
done

# 6. The bundled JRE, recorded where install4j and IBC look for it.
jre="$GATEWAY_DIR/jre"
[ -x "$jre/bin/java" ] || die "$jre/bin/java not found; the installer did not bundle a JRE"
for cfg in pref_jre.cfg inst_jre.cfg; do
    echo "$jre" | as_user tee "$GATEWAY_DIR/.install4j/$cfg" > /dev/null
done
log "JRE recorded as $jre"

# 7. Start and wait for the API port.
log "starting ibgateway.service"
systemctl start ibgateway
for i in $(seq 1 "$PORT_WAIT_S"); do
    if (echo > "/dev/tcp/127.0.0.1/$API_PORT") 2>/dev/null; then
        log "IB Gateway build $new_build is listening on port $API_PORT after ${i}s"
        exit 0
    fi
    sleep 1
done

echo "[upgrade-ibgateway] ERROR: port $API_PORT did not open within ${PORT_WAIT_S}s" >&2
newest_log="$(newest_ibc_log)"
if [ -n "$newest_log" ]; then
    echo "[upgrade-ibgateway] tail of $newest_log:" >&2
    tail -n 40 "$newest_log" >&2 || true
fi
exit 1
