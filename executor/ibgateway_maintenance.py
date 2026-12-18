"""Read-only paper-account readiness for an IB Gateway swap."""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from executor.ibgateway_health import read_ibc_log_tail
from executor.v2_market_alert import CLIENT_ID_VAR, PAPER_PORT, TRADER_ENV, read_broker, read_env_file

_CLIENT_ALLOCATION = Path(__file__).resolve().parents[1] / "infrastructure/ibgateway-alert-client.conf"
_TRADER_IDS = ("CRUCIBLE_TRADER_IB_CLIENT_ID", "CRUCIBLE_TRADER_IB_MASTER_CLIENT_ID")
logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--api-ready", action="store_true")
    modes.add_argument("--ibc-log-tail", type=Path)
    args = parser.parse_args()
    if args.ibc_log_tail is not None:
        log = read_ibc_log_tail(args.ibc_log_tail)
        if log is not None:
            path, text = log
            print(f"IBC log tail ({path}):")
            print("\n".join(text.splitlines()[-40:]))
        return 0
    allocation = read_env_file(_CLIENT_ALLOCATION)
    trader = read_env_file(TRADER_ENV)
    client_id = allocation.get(CLIENT_ID_VAR, "")
    if not client_id.isdecimal() or int(client_id) == 0 or any(
        not trader.get(name, "").isdecimal() or int(trader[name]) == int(client_id) for name in _TRADER_IDS
    ):
        parser.error("readiness requires the read-only allocation and distinct configured trader and master IDs")
    if trader.get("CRUCIBLE_TRADER_IB_PORT") != str(PAPER_PORT) or trader.get("CRUCIBLE_TRADER_IB_HOST") not in {
        "localhost", "127.0.0.1",
    }:
        parser.error("readiness requires the local paper gateway from trader configuration")
    while True:
        result = read_broker(trader, int(client_id), want_orders=False)
        if result.error is None and result.account_kind == "paper":
            return 0
        if result.account_kind == "live":
            logger.error("IB Gateway returned a live account during paper readiness")
            return 1
        time.sleep(2)


if __name__ == "__main__":
    raise SystemExit(main())
