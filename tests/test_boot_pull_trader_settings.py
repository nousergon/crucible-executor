"""A move of the v2 trader's settings must never leave the trader without them."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

BOOT_PULL = Path(__file__).parent.parent / "infrastructure" / "boot-pull.sh"


def link(tmp_path: Path, settings: Path) -> int:
    env = os.environ | {
        "AE_BOOT_PULL_LIB_ONLY": "1",
        "AE_BOOT_PULL_LOG": str(tmp_path / "log"),
        "AE_TRADER_SETTINGS": str(settings),
        "AE_TRADER_SETTINGS_LINK": str(tmp_path / "link"),
    }
    return subprocess.run(["bash", "-c", f". {BOOT_PULL}; link_trader_settings"], env=env, check=False).returncode


@pytest.fixture
def folders(tmp_path: Path) -> tuple[Path, Path]:
    for name in ("old", "new"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "trader.env").write_text(f"FROM={name}\n")
        (tmp_path / name / "aws-config").write_text("[profile x]\n")
    return tmp_path / "old", tmp_path / "new"


def test_the_link_moves_to_a_complete_folder_and_never_to_a_broken_one(
    tmp_path: Path, folders: tuple[Path, Path]
) -> None:
    old, new = folders
    assert link(tmp_path, old) == 0
    assert link(tmp_path, new) == 0
    assert (tmp_path / "link" / "trader.env").read_text() == "FROM=new\n"

    (old / "aws-config").write_text("")
    assert link(tmp_path, old) != 0
    assert (tmp_path / "link" / "trader.env").read_text() == "FROM=new\n"


def test_a_real_folder_in_the_links_place_is_a_failure(tmp_path: Path, folders: tuple[Path, Path]) -> None:
    (tmp_path / "link").mkdir()
    assert link(tmp_path, folders[0]) != 0
