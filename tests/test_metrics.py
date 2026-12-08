"""Calendar-aligned metrics tests: zero-filled sessions, holiday checks, trade summaries, dedup."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from quant_gatekeeper import (
    PerformanceSummary,
    TradeSummary,
    calendar_timezone,
    filter_then_dedup,
    reindex_to_calendar,
    summarize_returns,
    summarize_trades,
)

JUNE_START, JUNE_END = date(2026, 6, 1), date(2026, 6, 30)
SPARSE = {
    date(2026, 6, 2): 0.012,
    date(2026, 6, 9): 0.008,
    date(2026, 6, 16): 0.015,
    date(2026, 6, 23): -0.004,
    date(2026, 6, 26): 0.010,
}
ROOT_252 = math.sqrt(252.0)


def _june() -> PerformanceSummary:
    return summarize_returns(SPARSE, start_date=JUNE_START, end_date=JUNE_END)


def test_calendar_timezone_resolves_exchange_zoneinfo() -> None:
    assert str(calendar_timezone("XNYS")) == "America/New_York"
    assert str(calendar_timezone("XLON")) == "Europe/London"
    assert str(calendar_timezone("XTKS")) == "Asia/Tokyo"
    with pytest.raises(ValueError, match="Unknown exchange calendar"):
        calendar_timezone("NOT_A_CALENDAR")


def test_reindex_zero_fills_every_session_in_the_window() -> None:
    sessions, values = reindex_to_calendar(SPARSE, start_date=JUNE_START, end_date=JUNE_END)
    assert len(sessions) == 21  # 22 weekdays minus Juneteenth (Fri 2026-06-19)
    assert date(2026, 6, 19) not in sessions and (sessions[0], sessions[-1]) == (JUNE_START, JUNE_END)
    assert int(np.count_nonzero(values)) == len(SPARSE)
    assert dict(zip(sessions, values.tolist(), strict=True))[date(2026, 6, 16)] == 0.015
    default_sessions, _ = reindex_to_calendar(SPARSE)
    assert (default_sessions[0], default_sessions[-1]) == (date(2026, 6, 2), date(2026, 6, 26))


def test_zero_filled_sharpe_is_strictly_below_naive_dropped_zero_day_sharpe() -> None:
    summary = _june()
    active = np.array(list(SPARSE.values()))
    naive_sharpe = float(np.mean(active) / np.std(active, ddof=1)) * ROOT_252
    _, aligned = reindex_to_calendar(SPARSE, start_date=JUNE_START, end_date=JUNE_END)
    assert summary.sharpe == pytest.approx(float(np.mean(aligned) / np.std(aligned, ddof=1)) * ROOT_252)
    assert summary.sharpe < naive_sharpe
    assert summary.ann_vol == pytest.approx(float(np.std(aligned, ddof=1)) * ROOT_252)
    assert (summary.n_sessions, summary.n_active_sessions) == (21, 5)
    assert summary.hit_rate_daily == pytest.approx(4 / 5)


def test_june_summary_matches_hand_computed_path_statistics() -> None:
    summary = _june()
    growth = math.prod(1.0 + r for r in SPARSE.values())
    assert summary.total_return == pytest.approx(growth - 1.0)
    assert summary.cagr == pytest.approx(growth ** (252 / 21) - 1.0)
    assert summary.max_drawdown == pytest.approx(-0.004)
    assert summary.max_dd_duration_sessions == 3
    assert summary.calmar == pytest.approx(summary.cagr / 0.004)
    downside = math.sqrt(0.004**2 / 21)
    assert summary.sortino == pytest.approx(sum(SPARSE.values()) / 21 / downside * ROOT_252)
    assert (summary.worst_day, summary.best_day, summary.var_95) == (-0.004, 0.015, 0.0)
    assert summary.cvar_95 == pytest.approx(-0.004 / 17)
    assert summary.skew is not None and summary.kurtosis is not None


@pytest.mark.parametrize("bad", [date(2026, 6, 13), date(2026, 6, 19), date(2026, 7, 3)])
def test_weekend_and_holiday_keys_are_rejected_not_absorbed(bad: date) -> None:
    with pytest.raises(ValueError, match="Not XNYS sessions"):
        summarize_returns({**SPARSE, bad: 0.01}, start_date=JUNE_START, end_date=date(2026, 7, 31))


def test_reindex_rejects_timestamps_non_finite_values_and_bad_windows() -> None:
    with pytest.raises(ValueError, match="never a datetime"):
        reindex_to_calendar({datetime(2026, 6, 15, 20, 0, tzinfo=UTC): 0.01})
    with pytest.raises(ValueError, match="finite"):
        reindex_to_calendar({date(2026, 6, 15): float("nan")})
    with pytest.raises(ValueError, match="needs both"):
        reindex_to_calendar({}, start_date=JUNE_START)
    with pytest.raises(ValueError, match="after end_date"):
        reindex_to_calendar({}, start_date=JUNE_END, end_date=JUNE_START)
    with pytest.raises(ValueError, match=r"date\(s\) outside"):
        reindex_to_calendar(SPARSE, start_date=date(2026, 6, 10), end_date=JUNE_END)
    with pytest.raises(ValueError, match="No XNYS sessions"):
        reindex_to_calendar({}, start_date=date(2026, 6, 13), end_date=date(2026, 6, 14))
    with pytest.raises(ValueError, match="Unknown exchange calendar"):
        reindex_to_calendar(SPARSE, calendar="NOT_A_CALENDAR")
    with pytest.raises(ValueError, match="outside XNYS"):
        reindex_to_calendar({}, start_date=date(2040, 1, 2), end_date=date(2040, 1, 31))


def test_all_zero_window_is_flat_never_undefined() -> None:
    flat = summarize_returns({}, start_date=JUNE_START, end_date=JUNE_END)
    assert (flat.sharpe, flat.sortino, flat.calmar, flat.max_drawdown) == (0.0, 0.0, 0.0, 0.0)
    assert (flat.total_return, flat.cagr, flat.ann_vol, flat.max_dd_duration_sessions) == (0.0, 0.0, 0.0, 0)
    assert flat.skew is None and flat.kurtosis is None
    assert (flat.n_sessions, flat.n_active_sessions, flat.hit_rate_daily) == (21, 0, 0.0)


def test_single_session_and_total_loss_edge_cases() -> None:
    one = summarize_returns({date(2026, 6, 15): 0.01})
    assert (one.n_sessions, one.ann_vol, one.sharpe, one.sortino) == (1, 0.0, 0.0, 0.0)
    assert one.skew is None and one.total_return == pytest.approx(0.01)
    assert one.cagr == pytest.approx(1.01**252 - 1.0)
    ruin = summarize_returns({date(2026, 6, 15): 0.5, date(2026, 6, 16): -1.2, date(2026, 6, 17): 0.3})
    assert (ruin.total_return, ruin.cagr, ruin.max_drawdown) == (-1.0, -1.0, -1.0)
    assert ruin.max_dd_duration_sessions == 2


def test_risk_free_rate_lowers_sharpe_and_scores_idle_cash_drag() -> None:
    with_rf = summarize_returns(SPARSE, start_date=JUNE_START, end_date=JUNE_END, rf_annual=0.05)
    assert with_rf.sharpe < _june().sharpe and with_rf.ann_vol == _june().ann_vol
    idle = summarize_returns({}, start_date=JUNE_START, end_date=JUNE_END, rf_annual=0.05)
    assert idle.sharpe == 0.0
    assert idle.sortino == pytest.approx(-ROOT_252)
    bad_settings: list[dict[str, Any]] = [
        {"rf_annual": -1.0},
        {"rf_annual": float("inf")},
        {"sessions_per_year": 0.0},
    ]
    for kwargs in bad_settings:
        with pytest.raises(ValueError):
            summarize_returns(SPARSE, **kwargs)


def test_performance_summary_rejects_incoherent_values() -> None:
    good = _june().model_dump()
    assert PerformanceSummary.model_validate(good) == _june()
    bad_patches: list[dict[str, Any]] = [
        {"max_drawdown": 0.01},
        {"sharpe": float("nan")},
        {"cvar_95": 0.5},
        {"n_active_sessions": 99},
        {"hit_rate_daily": 1.5},
        {"total_return": -1.5},
        {"start_date": date(2026, 7, 31)},
        {"extra": 1},
    ]
    for patch in bad_patches:
        with pytest.raises(ValidationError):
            PerformanceSummary.model_validate({**good, **patch})


def test_summarize_trades_matches_hand_computed_statistics() -> None:
    summary = summarize_trades([120.0, -60.0, 0.0, 240.0, -30.0], risk_units=[60.0] * 5, fees_usd=[1.3] * 5)
    assert isinstance(summary, TradeSummary) and summary.n_trades == 5
    assert summary.win_rate == pytest.approx(0.4)
    assert summary.profit_factor == pytest.approx(360.0 / 90.0)
    assert summary.expectancy == pytest.approx(54.0) and summary.expectancy_r == pytest.approx(0.9)
    assert summary.payoff_ratio == pytest.approx(180.0 / 45.0)
    assert (summary.median_win, summary.median_loss) == (180.0, -45.0)
    assert summary.max_loss_to_median_win == pytest.approx(60.0 / 180.0)
    assert summary.total_fees_usd == pytest.approx(6.5)


def test_summarize_trades_marks_undefined_ratios_none() -> None:
    winners = summarize_trades([10.0, 20.0])
    assert winners.profit_factor is None and winners.payoff_ratio is None and winners.median_loss is None
    assert winners.max_loss_to_median_win is None and winners.expectancy_r is None
    assert winners.total_fees_usd == 0.0 and winners.win_rate == 1.0
    losers = summarize_trades([-10.0, -20.0])
    assert losers.profit_factor == 0.0 and losers.median_win is None and losers.payoff_ratio is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"net_pnls": []},
        {"net_pnls": [1.0, float("nan")]},
        {"net_pnls": [1.0, 2.0], "risk_units": [1.0]},
        {"net_pnls": [1.0, 2.0], "risk_units": [1.0, 0.0]},
        {"net_pnls": [1.0, 2.0], "risk_units": [1.0, -2.0]},
        {"net_pnls": [1.0, 2.0], "fees_usd": [1.0, -0.5]},
        {"net_pnls": [1.0, 2.0], "fees_usd": [1.0, float("inf")]},
    ],
)
def test_summarize_trades_rejects_bad_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        summarize_trades(**kwargs)


def test_filter_then_dedup_keeps_later_passing_row_after_earlier_failing_one() -> None:
    rows = [("SYM_A", False, 1), ("SYM_A", True, 2), ("SYM_B", True, 3), ("SYM_A", True, 4), ("SYM_C", False, 5)]
    kept = filter_then_dedup(rows, lambda row: row[1], lambda row: row[0])
    assert kept == [("SYM_A", True, 2), ("SYM_B", True, 3)]
    assert filter_then_dedup([], lambda row: True, lambda row: row) == []
