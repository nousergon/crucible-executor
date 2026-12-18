#!/bin/bash
# Swap a verified IBKR standalone installer during a trader maintenance window.
# shellcheck disable=SC2329
set -euo pipefail

USER_NAME="ec2-user"
USER_HOME="${UPGRADE_IBGW_HOME:-/home/ec2-user}"
GATEWAY_DIR="$USER_HOME/ibgateway"
STAGING_DIR="$USER_HOME/ibgateway.new"
IBC_START="$USER_HOME/ibc/gatewaystart.sh"
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
GATEWAY_PYTHON="${UPGRADE_IBGW_PYTHON:-$REPO_DIR/.venv/bin/python}"
INSTALLER_URL="https://download2.interactivebrokers.com/installers/ibgateway/latest-standalone/ibgateway-latest-standalone-linux-x64.sh"
RUNTIME_CONTROL="/run/systemd/system.control"
RUNTIME_UNITS="/run/systemd/system"
READY_WAIT_S=120

log() { echo "[upgrade-ibgateway] $*"; }
die() { log "ERROR: $*" >&2; exit 1; }
as_user() { sudo -u "$USER_NAME" HOME="$USER_HOME" "$@"; }

[[ $# -eq 2 && "$1" =~ ^[0-9]+$ && "$2" =~ ^[[:xdigit:]]{64}$ ]] ||
    die "usage: upgrade-ibgateway.sh EXPECTED_BUILD EXPECTED_SHA256"
expected_build="$1"
expected_sha="$2"
[[ "$(id -u)" -eq 0 ]] || die "run with sudo"

# The lock serializes maintenance processes. systemd masks exclude other starts.
exec 9>/run/lock/ibgateway-maintenance.lock
flock -n 9 || die "another IB Gateway upgrade holds the maintenance lock"

require_idle_units() {
    local busy
    busy="$(systemctl list-units --all --plain --no-legend --no-pager \
        --state=active,activating,reloading,deactivating 'alpha-engine-*.timer' 'alpha-engine-*.service')" ||
        die "could not enumerate active alpha-engine units"
    [[ -z "$busy" ]] || die "quiesce the alpha-engine timers and services first: $busy"
}

load_state() { systemctl show -p LoadState --value -- "$1"; }

mask_trading_units() {
    local installed loaded unit state probe
    installed="$(systemctl list-unit-files --no-legend --no-pager 'alpha-engine-*.timer' 'alpha-engine-*.service')" ||
        die "could not enumerate installed alpha-engine units"
    loaded="$(systemctl list-units --all --plain --no-legend --no-pager 'alpha-engine-*.timer' 'alpha-engine-*.service')" ||
        die "could not enumerate loaded alpha-engine units"
    while read -r unit _; do
        [[ "$unit" == alpha-engine-*.timer || "$unit" == alpha-engine-*.service ]] || continue
        probe="$unit"
        # Load a representative instance when validating a template mask.
        if [[ "$unit" == *@.service ]]; then
            probe="${unit/@.service/@ibgateway-maintenance-probe.service}"
        fi
        state="$(load_state "$probe")" || die "could not determine LoadState for $probe"
        [[ "$state" != masked ]] || continue
        if [[ "$(readlink "$RUNTIME_UNITS/$unit" || true)" != /dev/null ]]; then
            masked_units+=("$unit")
            systemctl mask --runtime -- "$unit" || die "could not mask $unit"
        fi
        state="$(load_state "$probe")" || die "could not verify runtime mask for $probe"
        if [[ "$state" != masked ]]; then
            # Locally installed /etc units precede ordinary /run masks in
            # systemd's load path. Its runtime control directory precedes /etc.
            install -d "$RUNTIME_CONTROL"
            ln -s /dev/null "$RUNTIME_CONTROL/$unit" || die "could not mask local unit $unit"
            control_masks+=("$RUNTIME_CONTROL/$unit")
            systemctl daemon-reload || die "could not reload $unit's runtime mask"
            state="$(load_state "$probe")" || die "could not verify local runtime mask for $probe"
        fi
        [[ "$state" == masked ]] || die "$probe remains startable"
    done < <(printf '%s\n%s\n' "$installed" "$loaded" | sort -u -k1,1)
    require_idle_units
}

jar_build() {
    local jars=("$1"/jars/jts4launch-*.jar)
    [[ ${#jars[@]} -eq 1 && -f "${jars[0]}" && "${jars[0]}" =~ /jts4launch-([0-9]+)\.jar$ ]] ||
        return 1
    printf '%s\n' "${BASH_REMATCH[1]}"
}

success=0
work_dir=""
backup=""
failed=""
swapped=0
stopped=0
staged=0
masked_units=()
control_masks=()

on_exit() {
    local rc=$? cleanup_rc=0 safe_to_restore=1
    trap - EXIT
    set +e
    if [[ "$success" -ne 1 ]]; then
        log "failed (exit $rc); rolling back" >&2
        if [[ "$stopped" -eq 1 ]] && ! systemctl stop ibgateway.service; then
            log "cannot stop ibgateway.service for rollback; preserve both installs" >&2
            safe_to_restore=0
        fi
        if [[ "$safe_to_restore" -eq 1 && "$swapped" -eq 1 && ! -e "$STAGING_DIR" ]]; then
            if ! failed="$(mktemp -d "$USER_HOME/ibgateway.failed.XXXXXX")" ||
                ! mv -T "$GATEWAY_DIR" "$failed"; then
                log "could not save failed install" >&2
            fi
        fi
        if [[ -n "$backup" && ! -e "$GATEWAY_DIR" && "$safe_to_restore" -eq 1 ]]; then
            if mv -T "$backup" "$GATEWAY_DIR" && [[ "$stopped" -eq 1 ]]; then
                systemctl start ibgateway.service || log "could not restart restored gateway" >&2
            fi
        elif [[ ( "$swapped" -eq 0 || -e "$STAGING_DIR" ) && "$stopped" -eq 1 && -e "$GATEWAY_DIR" && "$safe_to_restore" -eq 1 ]]; then
            systemctl start ibgateway.service || log "could not restart previous gateway" >&2
        fi
        if [[ -x "$GATEWAY_PYTHON" ]]; then
            (cd "$REPO_DIR" && as_user "$GATEWAY_PYTHON" -m executor.ibgateway_maintenance \
                --ibc-log-tail "$USER_HOME/ibc/logs") >&2
        fi
        rc=1
    fi
    if [[ "$staged" -eq 1 ]]; then
        rm -rf -- "$STAGING_DIR" || cleanup_rc=1
    fi
    if [[ -n "$work_dir" ]]; then
        rm -rf -- "$work_dir" || cleanup_rc=1
    fi
    if (( ${#control_masks[@]} )); then
        rm -- "${control_masks[@]}" || cleanup_rc=1
    fi
    if (( ${#masked_units[@]} )); then
        systemctl unmask --runtime -- "${masked_units[@]}" || cleanup_rc=1
    fi
    if (( ${#control_masks[@]} + ${#masked_units[@]} )); then
        systemctl daemon-reload || cleanup_rc=1
    fi
    if [[ "$cleanup_rc" -ne 0 ]]; then
        log "maintenance cleanup failed; inspect runtime masks and the staging directory" >&2
        rc=1
    fi
    exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

[[ -f "$IBC_START" ]] || die "install IBC first"
[[ ! -e "$STAGING_DIR" && ! -L "$STAGING_DIR" ]] || die "$STAGING_DIR already exists"
gateway_state="$(load_state ibgateway.service)" || die "could not determine ibgateway.service LoadState"
case "$gateway_state" in
    loaded)
        [[ -x "$GATEWAY_PYTHON" ]] || die "gateway readiness interpreter is missing"
        [[ -d "$GATEWAY_DIR" && ! -L "$GATEWAY_DIR" ]] || die "the loaded gateway has no install directory"
        ;;
    not-found) [[ ! -e "$GATEWAY_DIR" && ! -L "$GATEWAY_DIR" ]] ||
        die "existing gateway install has no unit; restore the unit before upgrading" ;;
    *) die "unexpected ibgateway.service LoadState: $gateway_state" ;;
esac
require_idle_units

ibc_version="$(sed -n 's/^[[:space:]]*TWS_MAJOR_VRSN=["'\'']\{0,1\}\([0-9][0-9]*\).*/\1/p' "$IBC_START" | tail -n 1)"
[[ -n "$ibc_version" ]] || die "TWS_MAJOR_VRSN missing from $IBC_START"

work_dir="$(as_user mktemp -d "$USER_HOME/.ibgateway-upgrade.XXXXXX")"
installer="$work_dir/ibgateway-linux-x64.sh"
as_user curl --proto '=https' -fL --retry 3 -o "$installer" "$INSTALLER_URL"
printf '%s  %s\n' "$expected_sha" "$installer" | as_user sha256sum --check --status ||
    die "installer SHA-256 differs from the expected artifact"
staged=1
as_user bash "$installer" -q -dir "$STAGING_DIR"
for item in jars .install4j ibgateway.vmoptions; do
    [[ -e "$STAGING_DIR/$item" ]] || die "$STAGING_DIR/$item missing after install"
done
[[ -x "$STAGING_DIR/jre/bin/java" ]] || die "the staged build did not bundle a JRE"
new_build="$(jar_build "$STAGING_DIR")" || die "could not identify the staged build"
[[ "$new_build" == "$expected_build" ]] || die "staged build $new_build differs from expected $expected_build"
log "verified staged build $new_build"

mask_trading_units
[[ "$(load_state ibgateway.service)" == "$gateway_state" ]] || die "ibgateway.service LoadState changed during staging"
if [[ "$gateway_state" == loaded ]]; then
    stopped=1
    systemctl stop ibgateway.service
    old_build="$(jar_build "$GATEWAY_DIR" || echo unknown)"
    backup="$(mktemp -d "$USER_HOME/ibgateway.${old_build}-old.XXXXXX")"
    mv -T "$GATEWAY_DIR" "$backup"
fi

swapped=1
mv -T "$STAGING_DIR" "$GATEWAY_DIR"
as_user mkdir -p "$GATEWAY_DIR/$ibc_version"
for item in jars .install4j ibgateway.vmoptions; do
    as_user ln -sfn "$GATEWAY_DIR/$item" "$GATEWAY_DIR/$ibc_version/$item"
done
for cfg in pref_jre.cfg inst_jre.cfg; do
    printf '%s\n' "$GATEWAY_DIR/jre" | as_user tee "$GATEWAY_DIR/.install4j/$cfg" >/dev/null
done

if [[ "$gateway_state" == loaded ]]; then
    systemctl start ibgateway.service
    (cd "$REPO_DIR" && as_user timeout "$READY_WAIT_S" "$GATEWAY_PYTHON" \
        -m executor.ibgateway_maintenance --api-ready) ||
        die "read-only paper account handshake failed within ${READY_WAIT_S}s"
    log "build $new_build passed paper readiness; previous install kept at $backup"
else
    log "build $new_build staged as a first install; install ibgateway.service and verify paper readiness"
fi
success=1
