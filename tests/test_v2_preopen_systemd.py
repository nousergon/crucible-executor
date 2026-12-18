"""Run the real timer transaction in a disposable Linux systemd manager."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
UNITS = ROOT / "infrastructure/systemd"
STEM = "alpha-engine-v2-session-watchdog"
GATEWAY = "alpha-engine-v2-preopen-gateway.service"


@pytest.mark.skipif(
    os.getenv("CRUCIBLE_TEST_SYSTEMD_TRANSACTION") != "1",
    reason="requires a disposable Linux systemd manager",
)
def test_watchdog_timer_pages_on_time_even_when_the_watchdog_fails(tmp_path: Path) -> None:
    stamp = tmp_path / "page"
    probe = tmp_path / "check.py"
    probe.write_text(
        "import datetime as dt\n"
        "from pathlib import Path\n"
        "from executor import v2_preopen_gateway as gateway\n"
        "from executor.session_schedule import NEW_YORK\n"
        "last_tick = dt.datetime(2026, 12, 17, 9, 25, tzinfo=NEW_YORK)\n"
        "def delivered(_message, key):\n"
        f"    Path({str(stamp)!r}).write_text(key)\n"
        "    return True\n"
        "result = gateway.check(now=lambda: last_tick, alert=delivered)\n"
        "raise SystemExit(result.outcome != 'alerted')\n"
    )
    names = [f"{STEM}.timer", f"{STEM}.service", GATEWAY]
    for name in names:
        lines = (UNITS / name).read_text().splitlines()
        # Compress only the timer trigger. Keep its target, dependency graph
        # and the pre-open service deadline as installed.
        lines = [
            line.replace("/home/ec2-user/alpha-engine", str(ROOT))
            for line in lines
            if not line.startswith(("OnCalendar=", "ExecStart=", "User=", "OnFailure=", "StandardOutput=", "StandardError="))
        ]
        section = "[Timer]" if name.endswith(".timer") else "[Service]"
        command = {
            names[0]: "OnActiveSec=1s",
            names[1]: "ExecStart=/bin/false",
            names[2]: f"ExecStart={sys.executable} {probe}",
        }[name]
        lines.insert(lines.index(section) + 1, command)
        if name.endswith(".service"):
            lines.extend([f"StandardOutput=append:{tmp_path / name}.log", "StandardError=inherit"])
        (tmp_path / name).write_text("\n".join(lines) + "\n")

    def systemctl(*args: str, check: bool = True) -> str:
        return subprocess.run(
            ["systemctl", *args], check=check, capture_output=True, text=True, timeout=10,
        ).stdout.strip()

    try:
        systemctl("link", *(str(tmp_path / name) for name in names))
        start = time.monotonic()
        systemctl("start", names[0])
        deadline = start + 120
        while not stamp.exists() and time.monotonic() < deadline:
            if systemctl("show", GATEWAY, "-p", "ActiveState", "--value") == "failed":
                log = tmp_path / f"{GATEWAY}.log"
                pytest.fail(log.read_text() if log.exists() else systemctl("show", GATEWAY, "-p", "ExecMainStatus"))
            time.sleep(0.2)
        assert stamp.exists(), systemctl("list-jobs")
        assert stamp.read_text() == "preopen-gateway-port-closed-2026-12-17"
        assert time.monotonic() < deadline
        assert systemctl("show", names[1], "-p", "Result", "--value") == "exit-code"
        while systemctl("show", GATEWAY, "-p", "ActiveState", "--value") == "activating":
            assert time.monotonic() < deadline
            time.sleep(0.2)
        assert systemctl("show", GATEWAY, "-p", "Result", "--value") == "success"
    finally:
        systemctl("stop", *names, check=False)
        systemctl("disable", *names, check=False)
        systemctl("reset-failed", *names, check=False)
