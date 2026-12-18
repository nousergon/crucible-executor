"""infrastructure/upgrade-ibgateway.sh never leaves the box without a working gateway
(alpha-engine-config-I16299).

The script runs for real under bash against a scratch home. ``sudo``, ``id``,
``systemctl`` and ``curl`` are stubs on PATH: the stub curl writes a fake
installer that lays out a gateway install (or fails, or leaves out the JRE),
and the stub systemctl records what it was asked to do. A bare TCP listener
exercises the real API probe and rollback without an IB Gateway.
"""

from __future__ import annotations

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
  cat)
    if [ "${UNIT_INSTALLED:-1}" = "once" ]; then
      [ "$(grep -c '^cat ' "$STUB_LOG")" -eq 1 ]
    else
      [ "${UNIT_INSTALLED:-1}" = 1 ]
    fi
    ;;
  list-units)
    [ "${ENUM_FAIL:-0}" = 0 ] || exit 1
    if [ "${BUSY_DURING_STAGING:-0}" = 1 ] && [ -e "$HOME/ibgateway.new" ]; then
      printf '%s\n' "alpha-engine-trader-session.service loaded activating start v2 trader"
    else
      printf '%s' "${BUSY_UNITS:-}"
    fi
    ;;
  start|stop) exit 0 ;;
esac
""",
    "passing-probe": """#!/bin/bash
[ "$#" = 4 ] && [ "$1 $2 $3" = "-m executor.ibgateway_health --api-ready" ]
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


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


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
    env = {
        **os.environ,
        "HOME": str(home),
        "PYTHONPATH": str(SCRIPT.parents[1]),
        "UPGRADE_IBGW_PYTHON": sys.executable,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "UPGRADE_IBGW_HOME": str(home),
        "STUB_LOG": str(log),
        "API_PORT": str(_closed_port()),
    }
    return {"home": home, "env": env, "log": log}


def _run(box: dict, *args: str, ready_wait: int = 4, **env: str) -> subprocess.CompletedProcess[str]:
    script = SCRIPT.read_text()
    script = script.replace("READY_WAIT_S=120", f"READY_WAIT_S={ready_wait}")
    copy = box["home"].parent / "upgrade.sh"
    copy.write_text(script)
    return subprocess.run(
        ["bash", str(copy), *args],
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
    result = _run(box, UPGRADE_IBGW_PYTHON=str(probe), UNIT_INSTALLED="once")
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
    assert calls.index("stop ibgateway") < calls.index("start ibgateway")


def test_an_open_port_without_an_api_handshake_restores_the_old_install(box: dict) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        result = _run(box, API_PORT=str(listener.getsockname()[1]))
    assert "API handshake" in result.stderr
    assert result.returncode != 0
    home = box["home"]
    assert (home / "ibgateway" / "marker").read_text() == "old install"
    assert _backups(home) == []
    assert any(p.name.startswith("ibgateway.failed.") for p in home.iterdir())
    assert box["log"].read_text().splitlines()[-1] == "start ibgateway"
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
    assert "staged build 1054" in result.stdout
    assert "alpha-engine-trader-session.service" in result.stderr
    assert (box["home"] / "ibgateway" / "marker").exists()
    assert "stop ibgateway" not in box["log"].read_text()


def test_first_install_without_a_unit_installs_and_says_what_is_next(box: dict) -> None:
    shutil.rmtree(box["home"] / "ibgateway")
    result = _run(box, UNIT_INSTALLED="0")
    assert result.returncode == 0, result.stderr
    assert (box["home"] / "ibgateway" / "jre" / "bin" / "java").exists()
    assert "DOCS.md section 7" in result.stdout
    calls = box["log"].read_text()
    assert "stop ibgateway" not in calls and "start ibgateway" not in calls


def test_an_existing_staging_dir_is_refused_and_kept(box: dict) -> None:
    (box["home"] / "ibgateway.new").mkdir()
    (box["home"] / "ibgateway.new" / "keep").touch()
    result = _run(box)
    assert result.returncode != 0
    assert (box["home"] / "ibgateway.new" / "keep").exists()
