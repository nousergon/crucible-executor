"""Regression coverage for both ways a restated NAV changes a return link."""

import json

import pytest

from executor.eod_nav_link import legacy_nav_link_repairs, rederive_eod_nav_links
from executor.pnl_integrity import verify_nav_change_basis_closes
from executor.trade_logger import init_db, log_eod


def _seed(conn, rows):
    conn.executemany(
        "INSERT INTO eod_pnl (date, portfolio_nav, nav_change_usd, daily_return_pct, "
        "unattributed_usd, created_at) VALUES (?, ?, ?, ?, 12.0, 'original')",
        rows,
    )
    conn.commit()


def _gate(conn):
    return verify_nav_change_basis_closes(
        [
            dict(zip(("date", "portfolio_nav", "nav_change_usd", "daily_return_pct"), row, strict=True))
            for row in conn.execute(
                "SELECT date, portfolio_nav, nav_change_usd, daily_return_pct FROM eod_pnl ORDER BY date"
            )
        ],
    )


@pytest.mark.parametrize(
    ("rows", "old_amounts", "mark_lines", "basis_lines"),
    [
        # A Friday mark correction raises NAV by 3,500.00. The Monday link
        # loses exactly the same amount because its opening NAV rose.
        (
            [
                ("2026-06-25", 900_000.0, None, None),
                ("2026-06-26", 899_500.0, -4_000.0, -500.0 / 900_000.0 * 100),
                ("2026-06-29", 902_000.0, 6_000.0, 2_500.0 / 899_500.0 * 100),
            ],
            [-4_000.0, 6_000.0],
            [3_500.0, -3_500.0],
            [None, None],
        ),
        # The prior NAV was rebuilt on the settled-close basis. The current
        # return used the corrected opening NAV; its stored dollar move did not.
        (
            [
                ("2026-12-02", 950_000.0, None, None),
                ("2026-12-03", 969_000.0, 18_650.0, 19_000.0 / 950_000.0 * 100),
            ],
            [18_650.0],
            [None],
            [350.0],
        ),
    ],
)
def test_eod_repair_closes_the_gate_at_zero_and_keeps_originals(
    rows,
    old_amounts,
    mark_lines,
    basis_lines,
):
    conn = init_db(":memory:")
    _seed(conn, rows)
    assert _gate(conn)["drift_bps"] != 0.0
    with conn:
        assert rederive_eod_nav_links(
            conn,
            legacy_nav_link_repairs(conn),
            path="eod_reconcile.nav_link_repair",
        ) == {row[0] for row in rows[1:]}
    assert _gate(conn)["closes"]
    assert _gate(conn)["drift_bps"] == 0.0
    stored = conn.execute(
        "SELECT nav_link_restatement_history_json, nav_mark_restatement_pnl_usd, "
        "nav_basis_restatement_usd, unattributed_usd FROM eod_pnl "
        "WHERE nav_link_restatement_history_json IS NOT NULL ORDER BY date"
    ).fetchall()
    for (history, mark, basis, unattributed), old, want_mark, want_basis in zip(
        stored,
        old_amounts,
        mark_lines,
        basis_lines,
        strict=True,
    ):
        assert json.loads(history)[0]["nav_change_usd"] == old
        assert mark == pytest.approx(want_mark) if want_mark is not None else mark is None
        assert basis == pytest.approx(want_basis) if want_basis is not None else basis is None
        assert unattributed == 12.0
    total_changes = conn.total_changes
    with conn:
        assert (
            rederive_eod_nav_links(
                conn,
                legacy_nav_link_repairs(conn),
                path="eod_reconcile.nav_link_repair",
            )
            == set()
        )
    assert conn.total_changes == total_changes


def test_settled_close_rerun_rederives_the_next_session():
    conn = init_db(":memory:")
    _seed(
        conn,
        [
            ("2026-12-01", 950_000.0, None, None),
            ("2026-12-02", 951_000.0, 1_000.0, 1_000.0 / 950_000.0 * 100),
            ("2026-12-03", 952_000.0, 1_000.0, 1_000.0 / 951_000.0 * 100),
        ],
    )
    log_eod(
        conn,
        {
            "date": "2026-12-02",
            "portfolio_nav": 950_750.0,
            "nav_basis": "settled_close",
            "nav_change_usd": 750.0,
        },
        path="eod_reconcile.run",
    )
    assert conn.execute(
        "SELECT nav_change_usd, nav_basis_restatement_usd, unattributed_usd "
        "FROM eod_pnl WHERE date > '2026-12-01' ORDER BY date"
    ).fetchall() == [(750.0, -250.0, None), (1_250.0, 250.0, 12.0)]
    assert _gate(conn)["drift_bps"] == 0.0


def test_writer_refuses_a_bad_amount_and_keeps_both_rows():
    conn = init_db(":memory:")
    _seed(
        conn,
        [
            ("2026-12-02", 950_000.0, None, None),
            ("2026-12-03", 952_000.0, 2_000.0, 2_000.0 / 950_000.0 * 100),
        ],
    )
    total_changes = conn.total_changes
    with pytest.raises(ValueError, match=r"eod_reconcile.run: eod_pnl 2026-12-03 nav_change_usd"):
        log_eod(
            conn,
            {
                "date": "2026-12-03",
                "portfolio_nav": 952_000.0,
                "nav_change_usd": 1_999.98,
            },
            path="eod_reconcile.run",
        )
    assert conn.total_changes == total_changes
    log_eod(
        conn,
        {
            "date": "2026-12-03",
            "portfolio_nav": 952_000.0,
            "nav_change_usd": 1_999.99,
        },
        path="eod_reconcile.run",
    )
    assert conn.execute("SELECT nav_change_usd FROM eod_pnl WHERE date = '2026-12-03'").fetchone() == (2_000.0,)
