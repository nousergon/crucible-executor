"""boot-pull.sh fetches the v2 trader's settings and pages when they are not there."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

_BOOT_PULL = (Path(__file__).parent.parent / "infrastructure" / "boot-pull.sh").read_text()


def _run(tmp_path: Path, clone: str) -> str:
    """Run the script's own block; only `git clone` is a stand-in, which refuses a used folder as git does."""
    start = _BOOT_PULL.index('if [ ! -d "$SETTINGS_REPO/.git" ]')
    block = _BOOT_PULL[start : _BOOT_PULL.index("# ── Restore trades.db")]
    script = (
        'log() { echo "$*"; }\n'
        'sudo() { local to="${@: -1}"; [ ! -e "$to" ] && mkdir -p "$to/.git" "$to/crucible-trader" && ' + clone + "; }\n"
        "PULL_FAILURES=0; FAILED_REPOS=()\n" + block + '\necho "failures=$PULL_FAILURES"\n'
    )
    env = {**os.environ, "SETTINGS_REPO": str(tmp_path / "system-ops"), "LOG": "/dev/null"}
    return subprocess.run(["bash", "-uc", script], env=env, capture_output=True, text=True, check=True).stdout


_FILES = 'echo a > "$to/crucible-trader/trader.env" && echo b > "$to/crucible-trader/aws.conf"'


def test_a_boot_after_one_that_stopped_halfway_clones_and_the_next_leaves_it(tmp_path: Path) -> None:
    (tmp_path / "system-ops.partial").mkdir()
    assert "failures=0" in _run(tmp_path, _FILES)
    assert "failures=0" in _run(tmp_path, "false")


@pytest.mark.parametrize(
    ("clone", "failures"),
    [("false", 3), (_FILES + ' && rm "$to/crucible-trader/aws.conf"', 1), (_FILES + ' && : > "$to/crucible-trader/aws.conf"', 1)],
    ids=["no_clone", "file_missing", "file_empty"],
)
def test_missing_settings_page(tmp_path: Path, clone: str, failures: int) -> None:
    assert f"failures={failures}" in _run(tmp_path, clone)


def test_settings_are_updated_at_every_boot_after_the_trading_code() -> None:
    repos = _BOOT_PULL[_BOOT_PULL.index("\nREPOS=(") :].split(")", 1)[0].split()
    assert repos[-1] == '"$SETTINGS_REPO"'
