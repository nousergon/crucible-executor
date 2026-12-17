"""Persist the NAV-derived P&L link to the previous ledger row."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Mapping
from typing import NamedTuple

NAV_CHANGE_WRITE_TOLERANCE_USD = 0.01

_NAV_LINK_COLUMNS = (
    ("nav_change_usd", "ALTER TABLE eod_pnl ADD COLUMN nav_change_usd REAL"),
    ("nav_mark_restatement_pnl_usd", "ALTER TABLE eod_pnl ADD COLUMN nav_mark_restatement_pnl_usd REAL"),
    ("nav_basis_restatement_usd", "ALTER TABLE eod_pnl ADD COLUMN nav_basis_restatement_usd REAL"),
    ("nav_link_restatement_history_json", "ALTER TABLE eod_pnl ADD COLUMN nav_link_restatement_history_json TEXT"),
)


def ensure_eod_nav_link_columns(conn: sqlite3.Connection) -> None:
    columns = {row[1] for row in conn.execute("PRAGMA table_info(eod_pnl)")}
    for name, migration in _NAV_LINK_COLUMNS:
        if name not in columns:
            conn.execute(migration)


class NavRestatement(NamedTuple):
    mark_usd: float = 0.0
    basis_usd: float = 0.0


def nav_change(nav: float | None, prior_nav: float | None) -> float | None:
    if nav is None or prior_nav is None:
        return None
    return nav - prior_nav


def prior_eod_nav(conn: sqlite3.Connection, date: str) -> float | None:
    row = conn.execute(
        "SELECT portfolio_nav FROM eod_pnl WHERE date < ? ORDER BY date DESC LIMIT 1",
        (date,),
    ).fetchone()
    return row[0] if row else None


def next_eod_date(conn: sqlite3.Connection, date: str) -> str | None:
    row = conn.execute(
        "SELECT date FROM eod_pnl WHERE date > ? ORDER BY date LIMIT 1",
        (date,),
    ).fetchone()
    return row[0] if row else None


def checked_nav_change(
    date: str,
    path: str,
    supplied: float | None,
    expected: float | None,
) -> float | None:
    """Validate a writer's supplied amount and persist the exact difference."""
    if expected is not None and (
        not math.isfinite(expected)
        or (
            supplied is not None
            and not math.isclose(
                supplied,
                expected,
                rel_tol=0.0,
                abs_tol=NAV_CHANGE_WRITE_TOLERANCE_USD + 1e-9,
            )
        )
    ):
        raise ValueError(
            f"{path}: eod_pnl {date} nav_change_usd={supplied!r} does not match portfolio NAV difference {expected!r}"
        )
    return expected if expected is not None else supplied


def nav_number(value: object) -> float | None:
    """Read a nullable SQLite monetary amount or return."""
    if value is None or isinstance(value, (int, float)):
        return value
    raise TypeError(f"Expected a numeric EOD ledger value, got {value!r}")


def add_nav_restatement(
    conn: sqlite3.Connection,
    changes: dict[str, NavRestatement],
    date: str,
    delta: NavRestatement,
) -> None:
    """Apply a NAV level revision to the two return links that use that level."""
    today = changes.get(date, NavRestatement())
    changes[date] = NavRestatement(today.mark_usd + delta.mark_usd, today.basis_usd + delta.basis_usd)
    following = next_eod_date(conn, date)
    if following is not None:
        nxt = changes.get(following, NavRestatement())
        changes[following] = NavRestatement(nxt.mark_usd - delta.mark_usd, nxt.basis_usd - delta.basis_usd)


def read_eod_twr_rows(conn: sqlite3.Connection) -> list[dict[str, str | float | None]]:
    return [
        {"date": row[0], "portfolio_nav": row[1], "daily_return_pct": row[2]}
        for row in conn.execute(
            "SELECT date, portfolio_nav, daily_return_pct FROM eod_pnl WHERE portfolio_nav IS NOT NULL ORDER BY date"
        )
    ]


def rederive_eod_nav_links(
    conn: sqlite3.Connection,
    changes: Mapping[str, NavRestatement],
    *,
    path: str,
    preserve_nav_change_coverage: bool = False,
) -> set[str]:
    """Re-derive each affected NAV change, return and alpha in the caller's transaction.

    The two restatement P&L lines are changes to the previously attributed link.
    Save the previous values on each changed row so it can be restored from the
    ledger. A link requires NAV at both endpoints. The TWR self-heal also
    preserves missing dollar moves on rows from before P&L attribution.
    """
    updated: set[str] = set()
    for date, delta in changes.items():
        row = conn.execute(
            "SELECT portfolio_nav, nav_change_usd, daily_return_pct, spy_return_pct, "
            "daily_alpha_pct, nav_mark_restatement_pnl_usd, nav_basis_restatement_usd "
            "FROM eod_pnl WHERE date = ?",
            (date,),
        ).fetchone()
        if row is None:
            continue
        nav, before, old_return, spy, old_alpha, old_mark, old_basis = row
        prior = prior_eod_nav(conn, date)
        expected = nav_change(nav, prior)
        if expected is None:
            continue
        amount = checked_nav_change(date, path, None, expected)
        if preserve_nav_change_coverage and before is None:
            amount = before
        daily = expected / prior * 100.0 if prior else None
        alpha = daily - spy if daily is not None and spy is not None else None
        mark = ((old_mark or 0.0) + delta.mark_usd) or None
        basis = ((old_basis or 0.0) + delta.basis_usd) or None
        if (amount, daily, alpha, mark, basis) == (before, old_return, old_alpha, old_mark, old_basis):
            continue
        conn.execute(
            """
            UPDATE eod_pnl
            SET nav_link_restatement_history_json = json_insert(
                    COALESCE(nav_link_restatement_history_json, '[]'), '$[#]',
                    json_object('path', ?, 'nav_change_usd', nav_change_usd,
                                'daily_return_pct', daily_return_pct, 'daily_alpha_pct', daily_alpha_pct,
                                'nav_mark_restatement_pnl_usd', nav_mark_restatement_pnl_usd,
                                'nav_basis_restatement_usd', nav_basis_restatement_usd)),
                nav_change_usd = ?, daily_return_pct = ?, daily_alpha_pct = ?,
                nav_mark_restatement_pnl_usd = ?, nav_basis_restatement_usd = ?
            WHERE date = ?
            """,
            (path, amount, daily, alpha, mark, basis, date),
        )
        updated.add(date)
    return updated


# The historical incident links had already been revalued when this writer
# shipped. The original NAV delta is still on each row; its gap is the amount
# that must be booked to the known restatement line on that row.
_LEGACY_MARK_DATES = (
    "2026-06-26",
    "2026-06-29",
    "2026-07-30",
    "2026-07-31",
    "2026-08-04",
    "2026-08-05",
    "2026-08-26",
    "2026-08-27",
)
_LEGACY_BASIS_DATE = "2026-12-03"


def legacy_nav_link_repairs(
    conn: sqlite3.Connection,
) -> dict[str, NavRestatement]:
    repairs: dict[str, NavRestatement] = {}
    for date in (*_LEGACY_MARK_DATES, _LEGACY_BASIS_DATE):
        row = conn.execute(
            "SELECT portfolio_nav, nav_change_usd FROM eod_pnl WHERE date = ?",
            (date,),
        ).fetchone()
        if row is None or row[1] is None:
            continue
        expected = nav_change(row[0], prior_eod_nav(conn, date))
        if expected is None:
            continue
        gap = expected - row[1]
        if abs(gap) > NAV_CHANGE_WRITE_TOLERANCE_USD:
            repairs[date] = (
                NavRestatement(basis_usd=gap) if date == _LEGACY_BASIS_DATE else NavRestatement(mark_usd=gap)
            )
    return repairs
