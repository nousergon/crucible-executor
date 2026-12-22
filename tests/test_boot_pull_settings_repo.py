"""boot-pull.sh fetches the v2 trader's settings and pages when they are not there."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_BOOT_PULL = Path(__file__).parent.parent / "infrastructure" / "boot-pull.sh"


def _run(tmp_path: Path, git: str) -> str:
    """Run the clone block and the settings check with a stand-in for `sudo ... git clone`."""
    src = _BOOT_PULL.read_text()
    clone = src[src.index('SETTINGS_REPO="$') : src.index("\nREPOS=(")]
    check = src[src.index("for settings_file in") : src.index("# ── Restore trades.db")]
    script = (
        'log() { echo "$*"; }\nsudo() { local to="${@: -1}"; ' + git + "; }\n"
        "PULL_FAILURES=0; FAILED_REPOS=()\n" + clone + "\n" + check + '\necho "failures=$PULL_FAILURES"\n'
    )
    env = {**os.environ, "AE_SETTINGS_REPO": str(tmp_path / "system-ops"), "LOG": "/dev/null"}
    return subprocess.run(
        ["bash", "-uc", script], env=env, capture_output=True, text=True, check=True
    ).stdout


_CLONE = 'mkdir -p "$to/.git" "$to/crucible-trader" && echo a > "$to/crucible-trader/trader.env"'


def test_a_first_boot_clones_the_settings_and_a_second_leaves_them(tmp_path: Path) -> None:
    (tmp_path / "system-ops.partial").mkdir()  # an earlier boot stopped halfway
    assert "failures=0" in _run(tmp_path, _CLONE + ' && echo b > "$to/crucible-trader/aws.conf"')
    assert "failures=0" in _run(tmp_path, "return 1")


@pytest.mark.parametrize(
    ("git", "failures"), [("return 1", 3), (_CLONE, 1)], ids=["no_clone", "file_missing"]
)
def test_missing_settings_page(tmp_path: Path, git: str, failures: int) -> None:
    assert f"failures={failures}" in _run(tmp_path, git)
