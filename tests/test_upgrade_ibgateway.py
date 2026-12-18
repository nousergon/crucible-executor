"""infrastructure/upgrade-ibgateway.sh never leaves the box without a working gateway
(alpha-engine-config-I16299).

The script runs for real under bash against a scratch home. ``sudo``, ``id``,
``systemctl`` and ``curl`` are stubs on PATH: the stub curl writes a fake
installer that lays out a gateway install (or fails, or leaves out the JRE),
and the stub systemctl records what it was asked to do. A bare TCP listener
exercises the real API probe and rollback without an IB Gateway.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import socket
import stat
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "infrastructure" / "upgrade-ibgateway.sh"

pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")

_STUBS = {
    "id": "#!/bin/bash\necho 0\n",
    # sudo -u USER HOME=... cmd args...
    "sudo": '#!/bin/bash\nshift 2\nexec env "$@"\n',
    "systemctl": """#!/bin/bash
echo "$*" >> "$STUB_LOG"
case "$1" in
  show)
    unit="${*: -1}"
    if [ "$unit" = ibgateway.service ]; then
      [ "${LOOKUP_FAIL:-0}" = 0 ] || exit 1
      echo "${GATEWAY_STATE:-loaded}"
    elif grep -qFx "$unit" "$STUB_MASKS"; then
      echo masked
    else
      echo loaded
    fi
    ;;
  list-unit-files)
    printf '%s\n' 'alpha-engine-trader-session.service enabled' 'alpha-engine-clock.timer enabled'
    ;;
  list-units)
    [ "${ENUM_FAIL:-0}" = 0 ] || exit 1
    if [ "${BUSY_DURING_STAGING:-0}" = 1 ] && [ -e "$HOME/ibgateway.new" ]; then
      printf '%s\n' "alpha-engine-trader-session.service loaded activating start v2 trader"
    else
      printf '%s' "${BUSY_UNITS:-}"
    fi
    ;;
  mask)
    echo "${*: -1}" >> "$STUB_MASKS"
    ;;
  unmask)
    : > "$STUB_MASKS"
    ;;
  start)
    if [ "$2" != ibgateway.service ]; then
      grep -qFx "$2" "$STUB_MASKS" && exit 1
    fi
    ;;
  stop)
    if [ "${TRY_START_DURING_SWAP:-0}" = 1 ]; then
      if "$0" start alpha-engine-trader-session.service; then
        echo "mid-swap start allowed" >> "$STUB_LOG"
        exit 1
      fi
      echo "mid-swap start refused" >> "$STUB_LOG"
    fi
    ;;
esac
""",
    "passing-probe": """#!/bin/bash
[ "$*" = "-m executor.ibgateway_maintenance --api-ready" ]
""",
    "curl": """#!/bin/bash
out=""
while [ $# -gt 0 ]; do
  if [ "$1" = "-o" ]; then out="$2"; shift; fi
  shift
done
cat > "$out" <<'INSTALLER'
#!/bin/bash
# fake install4j installer: -q -dir DIR
dir="$3"
[ "${FAIL_INSTALL:-0}" = 1 ] && exit 7
mkdir -p "$dir/jars" "$dir/.install4j"
touch "$dir/jars/jts4launch-1054.jar" "$dir/ibgateway.vmoptions"
echo /tmp/i4j_jres/deleted > "$dir/.install4j/pref_jre.cfg"
if [ "${NO_JRE:-0}" != 1 ]; then
  mkdir -p "$dir/jre/bin"; printf '#!/bin/sh\\n' > "$dir/jre/bin/java"; chmod +x "$dir/jre/bin/java"
fi
INSTALLER
""",
}


def _installer_hash() -> str:
    payload = _STUBS["curl"].split("<<'INSTALLER'\n", 1)[1].rsplit("INSTALLER\n", 1)[0]
    return hashlib.sha256(payload.encode()).hexdigest()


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
    log = tmp_path / "systemctl.log"
    masks = tmp_path / "systemctl.masks"
    masks.touch()
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(SCRIPT.parents[1]),
        "UPGRADE_IBGW_PYTHON": sys.executable,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "UPGRADE_IBGW_HOME": str(home),
        "STUB_LOG": str(log),
        "STUB_MASKS": str(masks),
    }
    return {"home": home, "env": env, "log": log, "masks": masks}


def _run(box: dict, build: str = "1054", sha256: str = "", *, ready_wait: int = 4, **env: str) -> subprocess.CompletedProcess[str]:
    script = SCRIPT.read_text()
    script = script.replace("READY_WAIT_S=120", f"READY_WAIT_S={ready_wait}")
    copy = box["home"].parent / "upgrade.sh"
    script = script.replace('REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"',
                            f"REPO_DIR={SCRIPT.parents[1]}")
    script = script.replace("/run/lock/ibgateway-maintenance.lock", str(copy.with_suffix(".lock")))
    copy.write_text(script)
    return subprocess.run(
        ["bash", str(copy), build, sha256 or _installer_hash()],
        env={**box["env"], **env},
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _backups(home: Path) -> list[str]:
    return sorted(p.name for p in home.iterdir() if p.name.startswith("ibgateway.1044-old."))


def test_success_swaps_in_the_new_build_and_keeps_a_backup(box: dict) -> None:
    probe = box["home"].parent / "bin" / "passing-probe"
    result = _run(box, UPGRADE_IBGW_PYTHON=str(probe), TRY_START_DURING_SWAP="1")
    assert result.returncode == 0, result.stderr
    home = box["home"]
    assert (home / "ibgateway" / "jars" / "jts4launch-1054.jar").exists()
    assert (home / "ibgateway" / "1044" / "jars").resolve() == (home / "ibgateway" / "jars").resolve()
    jre = f"{home}/ibgateway/jre\n"
    assert (home / "ibgateway" / ".install4j" / "pref_jre.cfg").read_text() == jre
    assert (home / "ibgateway" / ".install4j" / "inst_jre.cfg").read_text() == jre
    (backup,) = _backups(home)
    assert (home / backup / "marker").read_text() == "old install"
    assert not (home / "ibgateway.new").exists()
    calls = box["log"].read_text().splitlines()
    assert calls.index("stop ibgateway.service") < calls.index("mid-swap start refused") < calls.index("start ibgateway.service")
    assert "mask --runtime -- alpha-engine-clock.timer" in calls
    assert not box["masks"].read_text()


def test_an_open_port_without_an_api_handshake_restores_the_old_install(box: dict) -> None:
    from executor.v2_market_alert import PAPER_PORT

    home = box["home"]
    config = home / "trader.conf"
    config.write_text(
        f"CRUCIBLE_TRADER_IB_PORT={PAPER_PORT}\nCRUCIBLE_TRADER_IB_HOST=127.0.0.1\n"
        "CRUCIBLE_TRADER_IB_CLIENT_ID=5\nCRUCIBLE_TRADER_IB_MASTER_CLIENT_ID=6\n"
    )
    shim = home / "probe"
    shim.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "from executor import ibgateway_maintenance as maintenance\n"
        f"maintenance.TRADER_ENV = Path({str(config)!r})\n"
        "sys.argv = sys.argv[2:]\n"
        "raise SystemExit(maintenance.main())\n"
    )
    shim.chmod(0o755)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", PAPER_PORT))
        listener.listen()
        result = _run(box, UPGRADE_IBGW_PYTHON=str(shim))
    assert "paper account handshake" in result.stderr
    assert "failed within 4s" in result.stderr
    assert result.returncode != 0
    assert (home / "ibgateway" / "marker").read_text() == "old install"
    assert _backups(home) == []
    assert any(p.name.startswith("ibgateway.failed.") for p in home.iterdir())
    assert box["log"].read_text().splitlines().count("start ibgateway.service") == 2
    assert not box["masks"].read_text()
    assert "IBC log line" in result.stderr


@pytest.mark.parametrize("failure", [{"FAIL_INSTALL": "1"}, {"NO_JRE": "1"}])
def test_a_bad_install_never_touches_the_live_gateway(box: dict, failure: dict) -> None:
    result = _run(box, **failure)
    assert result.returncode != 0
    home = box["home"]
    assert (home / "ibgateway" / "marker").read_text() == "old install"
    assert not (home / "ibgateway.new").exists()
    assert "stop ibgateway" not in box["log"].read_text()


def test_refuses_while_a_trading_unit_runs(box: dict) -> None:
    busy = "alpha-engine-trader-session.service loaded active running v2 trader\n"
    result = _run(box, BUSY_UNITS=busy)
    assert result.returncode != 0
    assert "alpha-engine-trader-session.service" in result.stderr
    assert (box["home"] / "ibgateway" / "marker").exists()
    assert "stop ibgateway" not in box["log"].read_text()

def test_refuses_when_systemd_cannot_enumerate_units(box: dict) -> None:
    result = _run(box, ENUM_FAIL="1")
    assert result.returncode != 0
    assert "could not enumerate" in result.stderr
    assert "stop ibgateway" not in box["log"].read_text()


def test_rechecks_after_staging_before_stopping_the_gateway(box: dict) -> None:
    result = _run(box, BUSY_DURING_STAGING="1")
    assert result.returncode != 0
    assert "verified staged build 1054" in result.stdout
    assert "alpha-engine-trader-session.service" in result.stderr
    assert (box["home"] / "ibgateway" / "marker").exists()
    assert "stop ibgateway" not in box["log"].read_text()


def test_first_install_without_a_unit_installs_and_says_what_is_next(box: dict) -> None:
    shutil.rmtree(box["home"] / "ibgateway")
    result = _run(box, GATEWAY_STATE="not-found")
    assert result.returncode == 0, result.stderr
    assert (box["home"] / "ibgateway" / "jre" / "bin" / "java").exists()
    assert "first install" in result.stdout
    calls = box["log"].read_text()
    assert "stop ibgateway" not in calls and "start ibgateway" not in calls


def test_an_existing_staging_dir_is_refused_and_kept(box: dict) -> None:
    (box["home"] / "ibgateway.new").mkdir()
    (box["home"] / "ibgateway.new" / "keep").touch()
    result = _run(box)
    assert result.returncode != 0
    assert (box["home"] / "ibgateway.new" / "keep").exists()


@pytest.mark.parametrize("settings", [{"build": "1053"}, {"sha256": "0" * 64}])
def test_artifact_or_build_mismatch_cannot_stop_the_gateway(box: dict, settings: dict) -> None:
    result = _run(box, **settings)
    assert result.returncode != 0
    assert "differs from" in result.stderr
    assert "stop ibgateway" not in box["log"].read_text()


def test_unit_lookup_failure_cannot_enter_first_install(box: dict) -> None:
    result = _run(box, LOOKUP_FAIL="1")
    assert result.returncode != 0
    assert "could not determine ibgateway.service LoadState" in result.stderr
    assert (box["home"] / "ibgateway" / "marker").exists()
    assert "stop ibgateway" not in box["log"].read_text()
