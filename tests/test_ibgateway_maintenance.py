"""Exercise the readiness CLI through the normal read-only IB adapter."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from executor import ibgateway_maintenance as maintenance
from executor.v2_market_alert import CLIENT_ID_VAR, PAPER_PORT


@pytest.mark.parametrize("master_id", [7, 48])
def test_api_ready_only_connects_to_paper_with_the_allocated_client(
    master_id: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = tmp_path / "trader.conf"
    settings.write_text(
        f"CRUCIBLE_TRADER_IB_HOST=127.0.0.1\nCRUCIBLE_TRADER_IB_PORT={PAPER_PORT}\n"
        f"CRUCIBLE_TRADER_IB_CLIENT_ID=6\nCRUCIBLE_TRADER_IB_MASTER_CLIENT_ID={master_id}\n"
    )
    allocation = tmp_path / "alert.conf"
    allocation.write_text(f"{CLIENT_ID_VAR}=48\n")
    ib = Mock(errorEvent=None)
    ib.managedAccounts.return_value = ["DU123456"]
    sdk = Mock(return_value=ib)
    monkeypatch.setitem(sys.modules, "ib_insync", SimpleNamespace(IB=sdk))
    monkeypatch.setattr(maintenance, "_CLIENT_ALLOCATION", allocation)
    monkeypatch.setattr(maintenance, "TRADER_ENV", settings)
    monkeypatch.setattr(sys, "argv", ["ibgateway_maintenance", "--api-ready"])
    if master_id == 48:
        with pytest.raises(SystemExit, match="^2$"):
            maintenance.main()
        sdk.assert_not_called()
    else:
        assert maintenance.main() == 0
        ib.connect.assert_called_once_with("127.0.0.1", PAPER_PORT, clientId=48, timeout=15, readonly=True)
        ib.disconnect.assert_called_once()
        ib.reqAllOpenOrders.assert_not_called()
