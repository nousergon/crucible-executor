"""infrastructure/upgrade-ibgateway.sh fails closed and never leaves the box
without a working gateway (alpha-engine-config-I16299).

The script runs for real under bash against a scratch home. ``sudo``, ``id``,
``systemctl`` and ``curl`` are stubs on PATH. The stub curl writes a fake
installer that lays out a gateway install. The stub systemctl answers the
queries the script makes and, like systemd, refuses to start a unit that
carries a runtime drop-in with a failing ``AssertPathExists=``. The readiness
handshake is the real ``python -m executor.ibgateway_health --api-ready``,
through the real ``read_broker``, against a stub ``ib_insync`` that records
how it was connected.
"""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "infrastructure" / "upgrade-ibgateway.sh"
CLIENT_ID = 44  # the market notices' unit value, as the stub systemctl reports it
TRADER_ENV = "CRUCIBLE_TRADER_IB_PORT=4002\nCRUCIBLE_TRADER_IB_CLIENT_ID=7\nCRUCIBLE_TRADER_IB_MASTER_CLIENT_ID=8\n"
SESSION = "alpha-engine-trader-session.service"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

_STUBS = {
    "id": "#!/bin/bash\necho 0\n",
    # sudo -u USER HOME=... cmd args...
    "sudo": '#!/bin/bash\nshift 2\nexec env "$@"\n',
    "systemctl": """#!/bin/bash
echo "$*" >> "$STUB_LOG"
case "$1" in
  show)
    if [ "${@: -1}" = ibgateway.service ]; then
      [ "${LOAD_STATE_FAIL:-0}" = 0 ] || { echo "Failed to connect to bus" >&2; exit 1; }
      echo "${LOAD_STATE-loaded}"
    else
      echo "CRUCIBLE_V2_ALERT_IB_CLIENT_ID=44 PYTHONPATH=/home/ec2-user/alpha-engine"
    fi
    ;;
  list-unit-files)
    printf '%s\\n' "alpha-engine-trader-session.service enabled enabled" \\
      "alpha-engine-trader-session.timer enabled enabled" \\
      "alpha-engine-trader-failed@.service static -"
    ;;
  list-units) printf '%s' "${BUSY_UNITS:-}" ;;
  daemon-reload) exit 0 ;;
  start)
    for conf in "$UPGRADE_IBGW_RUNTIME_UNIT_DIR/$2.d"/*.conf; do
      if [ -f "$conf" ] && grep -q '^AssertPathExists=' "$conf"; then
        echo "Assertion failed on job for $2." >&2; exit 1
      fi
    done
    exit 0
    ;;
  stop) exit 0 ;;
esac
""",
    "curl": """#!/bin/bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift; fi
  shift
done
cat > "$out" <<'INSTALLER'
#!/bin/bash
# fake install4j installer: -q -dir DIR. It also stands in for a timer that
# fires mid-upgrade: it tries to start the trader session.
dir="$3"
if systemctl start alpha-engine-trader-session.service 2> "$MIDSWAP_START"; then
  echo started >> "$MIDSWAP_START"
fi
cp -r "$UPGRADE_IBGW_RUNTIME_UNIT_DIR" "$DROPIN_SNAPSHOT"
[ "${FAIL_INSTALL:-0}" = 1 ] && exit 7
mkdir -p "$dir/jars" "$dir/.install4j"
touch "$dir/jars/jts4launch-${STAGED_BUILD:-1054}.jar" "$dir/ibgateway.vmoptions"
echo /tmp/i4j_jres/deleted > "$dir/.install4j/pref_jre.cfg"
if [ "${NO_JRE:-0}" != 1 ]; then
  mkdir -p "$dir/jre/bin"; printf '#!/bin/sh\\n' > "$dir/jre/bin/java"; chmod +x "$dir/jre/bin/java"
fi
INSTALLER
""",
}

# A stand-in for ib_insync: a paper account, or a refused connect.
_IB_INSYNC = """
import json, os

class IB:
    def connect(self, host, port, **kw):
        with open(os.environ["IB_CONNECTS"], "a") as out:
            out.write(json.dumps({"host": host, "port": port, **kw}) + "\\n")
        if os.environ.get("STUB_IB_FAIL") == "1":
            raise ConnectionRefusedError("no API handshake")

    def managedAccounts(self):
        return [os.environ.get("STUB_IB_ACCOUNT", "DU1234567")]

    def disconnect(self):
        pass
"""


@pytest.fixture
def box(tmp_path: Path) -> dict:
    home = tmp_path / "home"
    (home / "ibc" / "logs").mkdir(parents=True)
    (home / "ibc" / "gatewaystart.sh").write_text("#!/bin/bash\nTWS_MAJOR_VRSN=1044\n")
    (home / "ibc" / "logs" / "ibc.txt").write_text("IBC log line\n")
    old = home / "ibgateway"
    (old / "jars").mkdir(parents=True)
    (old / "jars" / "jts4launch-1044.jar").touch()
    (old / "marker").write_text("old install")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in _STUBS.items():
        path = bin_dir / name
        path.write_text(body)
        path.chmod(path.stat().st_mode | stat.S_IEXEC)
    stub_pkg = tmp_path / "stubs" / "ib_insync"
    stub_pkg.mkdir(parents=True)
    (stub_pkg / "__init__.py").write_text(_IB_INSYNC)
    trader_env = tmp_path / "trader.env"
    trader_env.write_text(TRADER_ENV)
    run_dir = tmp_path / "run-systemd-system"
    run_dir.mkdir()
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": f"{stub_pkg.parent}:{SCRIPT.parents[1]}",
        "UPGRADE_IBGW_PYTHON": sys.executable,
        "UPGRADE_IBGW_HOME": str(home),
        "UPGRADE_IBGW_RUNTIME_UNIT_DIR": str(run_dir),
        "UPGRADE_IBGW_TRADER_ENV": str(trader_env),
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "STUB_LOG": str(tmp_path / "systemctl.log"),
        "IB_CONNECTS": str(tmp_path / "ib-connects.jsonl"),
        "MIDSWAP_START": str(tmp_path / "midswap-start.txt"),
        "DROPIN_SNAPSHOT": str(tmp_path / "dropins-midswap"),
    }
    return {"home": home, "env": env, "tmp": tmp_path, "run_dir": run_dir, "trader_env": trader_env}


def _run(box: dict, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    copy = box["tmp"] / "upgrade.sh"
    copy.write_text(SCRIPT.read_text().replace("READY_WAIT_S=120", "READY_WAIT_S=6"))
    return subprocess.run(
        ["bash", str(copy), *(args or ("1054",))],
        env={**box["env"], **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _calls(box: dict) -> list[str]:
    log = box["tmp"] / "systemctl.log"
    return log.read_text().splitlines() if log.exists() else []


def _connects(box: dict) -> list[dict]:
    path = box["tmp"] / "ib-connects.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def _live_untouched(box: dict) -> None:
    home = box["home"]
    assert (home / "ibgateway" / "marker").read_text() == "old install"
    assert not (home / "ibgateway.new").exists()
    assert "stop ibgateway" not in _calls(box)
    assert list(box["run_dir"].iterdir()) == []  # no unit left refusing starts


def test_a_paper_login_through_api_ready_swaps_in_the_new_build(box: dict) -> None:
    result = _run(box)
    assert result.returncode == 0, result.stderr
    home = box["home"]
    assert (home / "ibgateway" / "jars" / "jts4launch-1054.jar").exists()
    assert (home / "ibgateway" / "1044" / "jars").resolve() == (home / "ibgateway" / "jars").resolve()
    jre = f"{home}/ibgateway/jre\n"
    assert (home / "ibgateway" / ".install4j" / "pref_jre.cfg").read_text() == jre
    assert (home / "ibgateway" / ".install4j" / "inst_jre.cfg").read_text() == jre
    (backup,) = [p for p in home.iterdir() if p.name.startswith("ibgateway.1044-old.")]
    assert (backup / "marker").read_text() == "old install"
    calls = _calls(box)
    assert calls.index("stop ibgateway") < calls.index("start ibgateway")
    # The handshake: read-only, the notices' client id, the trader's port.
    (connect,) = _connects(box)
    assert connect["readonly"] is True and connect["clientId"] == CLIENT_ID and connect["port"] == 4002
    assert "read-only paper-account API handshake" in result.stdout
    assert list(box["run_dir"].iterdir()) == []


def test_a_unit_start_attempted_mid_swap_is_refused(box: dict) -> None:
    result = _run(box)
    assert result.returncode == 0, result.stderr
    assert "Assertion failed" in (box["tmp"] / "midswap-start.txt").read_text()
    assert "started" not in (box["tmp"] / "midswap-start.txt").read_text()
    snapshot = box["tmp"] / "dropins-midswap"
    names = sorted(p.name for p in snapshot.iterdir())
    assert names == ["alpha-engine-trader-failed@.service.d", f"{SESSION}.d", "alpha-engine-trader-session.timer.d"]
    # After the script the same start goes through again.
    assert subprocess.run(["systemctl", "start", SESSION], env=box["env"], check=False).returncode == 0
    if shutil.which("systemd-analyze"):
        unit_dir = box["tmp"] / "verify"
        unit_dir.mkdir()
        (unit_dir / SESSION).write_text("[Unit]\nDescription=x\n[Service]\nType=oneshot\nExecStart=/bin/true\n")
        shutil.copytree(snapshot / f"{SESSION}.d", unit_dir / f"{SESSION}.d")
        verify = subprocess.run(
            ["systemd-analyze", "verify", SESSION],
            cwd=unit_dir,
            env={**os.environ, "SYSTEMD_UNIT_PATH": f"{unit_dir}:"},
            capture_output=True,
            text=True,
            check=False,
        )
        assert verify.returncode == 0 and "90-ibgateway-maintenance.conf" not in verify.stderr, verify.stderr


def test_no_api_handshake_restores_the_old_install(box: dict) -> None:
    result = _run(box, STUB_IB_FAIL="1")
    assert result.returncode != 0
    assert "no read-only paper-account API handshake" in result.stderr
    home = box["home"]
    assert (home / "ibgateway" / "marker").read_text() == "old install"
    assert not [p for p in home.iterdir() if p.name.startswith("ibgateway.1044-old.")]
    assert any(p.name.startswith("ibgateway.failed.") for p in home.iterdir())
    calls = _calls(box)
    assert calls[-2:] == ["start ibgateway", "daemon-reload"]  # old gateway back before units may start
    assert "IBC log line" in result.stderr
    assert list(box["run_dir"].iterdir()) == []


def test_a_live_account_is_never_ready(box: dict) -> None:
    result = _run(box, STUB_IB_ACCOUNT="U1234567")
    assert result.returncode != 0 and "LIVE account" in result.stderr
    assert (box["home"] / "ibgateway" / "marker").read_text() == "old install"


def test_a_client_id_the_trader_uses_is_refused_before_anything_stops(box: dict) -> None:
    box["trader_env"].write_text(TRADER_ENV.replace("CLIENT_ID=7", f"CLIENT_ID={CLIENT_ID}"))
    result = _run(box)
    assert result.returncode != 0
    assert f"client id {CLIENT_ID}" in result.stderr
    assert _connects(box) == []
    _live_untouched(box)


@pytest.mark.parametrize(
    "lookup",
    [{"LOAD_STATE_FAIL": "1"}, {"LOAD_STATE": ""}, {"LOAD_STATE": "bad-setting"}, {"LOAD_STATE": "masked"}],
)
def test_a_unit_lookup_failure_aborts_rather_than_reading_as_a_first_install(box: dict, lookup: dict) -> None:
    result = _run(box, **lookup)
    assert result.returncode != 0
    assert "LoadState" in result.stderr
    assert not (box["tmp"] / "midswap-start.txt").exists()  # nothing downloaded or installed
    _live_untouched(box)


def test_a_missing_unit_is_a_first_install(box: dict) -> None:
    shutil.rmtree(box["home"] / "ibgateway")
    result = _run(box, LOAD_STATE="not-found")
    assert result.returncode == 0, result.stderr
    assert (box["home"] / "ibgateway" / "jre" / "bin" / "java").exists()
    assert "DOCS.md section 7" in result.stdout
    calls = _calls(box)
    assert "stop ibgateway" not in calls and "start ibgateway" not in calls
    assert _connects(box) == []


def test_an_unexpected_staged_build_never_touches_the_live_gateway(box: dict) -> None:
    result = _run(box, STAGED_BUILD="1053")
    assert result.returncode != 0
    assert "staged build 1053, not the expected 1054" in result.stderr
    _live_untouched(box)


@pytest.mark.parametrize("failure", [{"FAIL_INSTALL": "1"}, {"NO_JRE": "1"}])
def test_a_bad_install_never_touches_the_live_gateway(box: dict, failure: dict) -> None:
    result = _run(box, **failure)
    assert result.returncode != 0
    _live_untouched(box)


def test_refuses_while_a_trading_unit_runs(box: dict) -> None:
    result = _run(box, BUSY_UNITS=f"{SESSION} loaded active running v2 trader\n")
    assert result.returncode != 0
    assert SESSION in result.stderr
    _live_untouched(box)


def test_an_existing_staging_dir_is_refused_and_kept(box: dict) -> None:
    (box["home"] / "ibgateway.new").mkdir()
    (box["home"] / "ibgateway.new" / "keep").touch()
    result = _run(box)
    assert result.returncode != 0
    assert (box["home"] / "ibgateway.new" / "keep").exists()
    assert "stop ibgateway" not in _calls(box)


@pytest.mark.parametrize("args", [(), ("10.54",), ("1054", "extra")])
def test_requires_the_expected_build(box: dict, args: tuple[str, ...]) -> None:
    copy = box["tmp"] / "upgrade.sh"
    copy.write_text(SCRIPT.read_text())
    result = subprocess.run(["bash", str(copy), *args], env=box["env"], capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "usage" in result.stderr
    _live_untouched(box)
