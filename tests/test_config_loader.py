"""Tests for executor.config_loader: the box settings, and risk.yaml resolution with no silent fallback."""

import ast
import os
import re
from pathlib import Path

import pytest

from executor import config_loader

ROOT = Path(__file__).resolve().parents[1]


def test_search_paths_experiment_package_first(monkeypatch):
    """Experiment-package risk.yaml resolves ahead of the legacy top-level path (config#1042)."""
    monkeypatch.setenv("ALPHA_ENGINE_EXPERIMENT_ID", "myexp")
    paths = config_loader._build_search_paths()
    # First candidate must be the experiment-package copy for the selected slot.
    assert paths[0].endswith(os.path.join("experiments", "myexp", "executor", "risk.yaml"))
    # The legacy top-level config-repo path must still be present, AFTER all package paths.
    legacy_idx = next(i for i, p in enumerate(paths) if p.endswith(os.path.join("alpha-engine-config", "executor", "risk.yaml")))
    pkg_idx = next(i for i, p in enumerate(paths) if "myexp" in p)
    assert pkg_idx < legacy_idx
    # The repo-local legacy fallback remains last.
    assert paths[-1].endswith(os.path.join("config", "risk.yaml"))


def test_search_paths_default_experiment_is_reference(monkeypatch):
    """With no ALPHA_ENGINE_EXPERIMENT_ID set, the default experiment is `reference`."""
    monkeypatch.delenv("ALPHA_ENGINE_EXPERIMENT_ID", raising=False)
    paths = config_loader._build_search_paths()
    assert paths[0].endswith(os.path.join("experiments", "reference", "executor", "risk.yaml"))


def test_get_config_path_returns_first_match(tmp_path, monkeypatch):
    candidate = tmp_path / "risk.yaml"
    candidate.write_text("foo: bar\n")
    monkeypatch.setattr(config_loader, "_SEARCH_PATHS", [str(candidate)])

    resolved = config_loader.get_config_path()
    assert os.path.realpath(str(candidate)) == resolved


def test_get_config_path_picks_first_existing(tmp_path, monkeypatch):
    missing = tmp_path / "nope.yaml"
    real = tmp_path / "real.yaml"
    real.write_text("foo: bar\n")
    monkeypatch.setattr(config_loader, "_SEARCH_PATHS", [str(missing), str(real)])

    resolved = config_loader.get_config_path()
    assert resolved == os.path.realpath(str(real))


def test_get_config_path_raises_when_none_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(config_loader, "_SEARCH_PATHS", [
        str(tmp_path / "a.yaml"),
        str(tmp_path / "b.yaml"),
    ])
    with pytest.raises(FileNotFoundError) as exc:
        config_loader.get_config_path()

    msg = str(exc.value)
    assert "risk.yaml not found" in msg
    assert "a.yaml" in msg
    assert "b.yaml" in msg
    # Example template MUST NOT be searched silently
    assert ".example template is intentionally NOT searched" in msg


def test_box_jobs_read_no_private_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A copy of the private checkout on the box must change nothing the box's jobs read."""
    package = tmp_path / "alpha-engine-config" / "experiments" / "reference" / "executor"
    package.mkdir(parents=True)
    (package / "flow-doctor.yaml").write_text("flow_name: decoy\n")
    (package / "risk.yaml").write_text("trades_bucket: decoy\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(config_loader, "_SEARCH_PATHS", config_loader._build_search_paths())

    assert "decoy" not in config_loader.load_config().values()
    assert config_loader.get_flow_doctor_yaml_path() == str(ROOT / "flow-doctor.yaml")


def test_load_config_has_every_key_its_readers_require() -> None:
    """Their own tests replace load_config, so a missing key would first show as a KeyError after a close."""
    readers = [
        path
        for path in (*ROOT.glob("executor/*.py"), *ROOT.glob("scripts/*.py"))
        if any(
            isinstance(node, ast.ImportFrom)
            and (node.module or "").endswith("config_loader")
            and any(name.name == "load_config" for name in node.names)
            for node in ast.walk(ast.parse(path.read_text()))
        )
    ]
    required = {
        key for path in readers for key in re.findall(r"""\b(?:config|cfg)\[["'](\w+)["']\]""", path.read_text())
    }
    assert ROOT / "executor" / "eod_reconcile.py" in readers
    assert {"trades_bucket", "db_path", "ibkr_port"} <= required
    assert required <= config_loader.load_config().keys()


def test_the_nav_fallback_is_set_where_the_reconcile_says(monkeypatch: pytest.MonkeyPatch) -> None:
    """On a day the settled NAV can't be rebuilt, its error names one setting; a change there has to take effect."""
    assert config_loader.resolve_nav_basis(config_loader.load_config()) == config_loader.NAV_BASIS_DEFAULT
    monkeypatch.setitem(config_loader._BOX_SETTINGS, "nav_basis", "ib_netliq")
    assert config_loader.resolve_nav_basis(config_loader.load_config()) == "ib_netliq"
