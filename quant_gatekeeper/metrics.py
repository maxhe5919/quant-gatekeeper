"""Calendar-aligned performance and per-trade metrics (inactive exchange sessions count as 0.0).

Each exchange calendar loads once over fixed bounds so results never depend on today's date.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from datetime import date, datetime, tzinfo
from functools import lru_cache
from typing import Any, TypeVar, cast

import exchange_calendars as xcals
import numpy as np
from pydantic import ConfigDict, Field, model_validator

from quant_gatekeeper.contracts import FloatArray, ImmutableContract

_T = TypeVar("_T")
_CALENDAR_START, _CALENDAR_END = "1990-01-01", "2035-12-31"  # fixed: library default moves with today
_DD_EPS = 1e-12  # a drawdown shallower than this is float noise, not a loss


class PerformanceSummary(ImmutableContract):
    """Daily performance over EVERY exchange session in `[start_date, end_date]`.

    A ratio with a zero denominator (flat series, no downside, no drawdown) is `0.0`, never +/-inf.
    `skew`/`kurtosis` are population moments with excess kurtosis (`normal = 0.0`), `None` below 3
    sessions or at zero variance. `var_95`/`cvar_95` are signed returns (`losses < 0`).
    """

    model_config = ConfigDict(allow_inf_nan=False)
    calendar: str = Field(min_length=1)
    start_date: date
    end_date: date
    n_sessions: int = Field(ge=1)
    n_active_sessions: int = Field(ge=0)
    total_return: float = Field(ge=-1.0)
    cagr: float = Field(ge=-1.0)
    ann_vol: float = Field(ge=0.0)
    sharpe: float
    sortino: float
    calmar: float
    max_drawdown: float = Field(ge=-1.0, le=0.0)
    max_dd_duration_sessions: int = Field(ge=0)
    skew: float | None
    kurtosis: float | None
    hit_rate_daily: float = Field(ge=0.0, le=1.0)
    worst_day: float
    best_day: float
    var_95: float
    cvar_95: float

    @model_validator(mode="after")
    def _coherent(self) -> PerformanceSummary:
        if self.start_date > self.end_date or self.n_active_sessions > self.n_sessions:
            raise ValueError("Need start_date <= end_date and n_active_sessions <= n_sessions.")
        if not self.worst_day <= self.cvar_95 <= self.var_95 <= self.best_day:
            raise ValueError("Need worst_day <= cvar_95 <= var_95 <= best_day.")
        return self


@lru_cache(maxsize=8)
def _calendar(calendar_id: str) -> Any:
    try:
        return xcals.get_calendar(calendar_id, start=_CALENDAR_START, end=_CALENDAR_END)
    except xcals.errors.InvalidCalendarName as exc:
        raise ValueError(f"Unknown exchange calendar {calendar_id!r}.") from exc
    except ValueError:
        # Some venues (e.g. XTKS, XSHG) declare narrower static min/max bounds than 1990..2035.
        base = xcals.get_calendar(calendar_id)
        bmin, bmax = base.bound_min(), base.bound_max()
        start = _CALENDAR_START if bmin is None else max(_CALENDAR_START, bmin.date().isoformat())
        end = _CALENDAR_END if bmax is None else min(_CALENDAR_END, bmax.date().isoformat())
        return xcals.get_calendar(calendar_id, start=start, end=end)


def calendar_timezone(calendar_id: str = "XNYS") -> tzinfo:
    """Return the `tzinfo` for an `exchange_calendars` calendar ID (e.g. XNYS, XLON, XTKS)."""
    return cast(tzinfo, _calendar(calendar_id).tz)


def _plain_date(name: str, value: object) -> date:
    if isinstance(value, datetime) or not isinstance(value, date):
        raise ValueError(f"{name} must be a plain session date, never a datetime/timestamp (got {value!r}).")
    return value


def reindex_to_calendar(
    returns_by_date: Mapping[date, float],
    *,
    calendar: str = "XNYS",
    start_date: date | None = None,
    end_date: date | None = None,
) -> tuple[tuple[date, ...], FloatArray]:
    """Return every `calendar` session in `[start_date, end_date]` with `0.0` for unreported days.

    Keys must be finite plain dates inside the window and actual exchange sessions; weekends or
    holidays raise because they usually signal a timestamp or timezone bug.
    """
    if not returns_by_date and (start_date is None or end_date is None):
        raise ValueError("Empty returns_by_date needs both start_date and end_date.")
    keys = [_plain_date("A returns_by_date key", key) for key in returns_by_date]
    if not all(math.isfinite(value) for value in returns_by_date.values()):
        raise ValueError("Every return must be finite (no NaN/inf).")
    start = _plain_date("start_date", min(keys) if start_date is None else start_date)
    end = _plain_date("end_date", max(keys) if end_date is None else end_date)
    if start > end:
        raise ValueError(f"start_date {start} is after end_date {end}.")
    outside = sorted(key for key in keys if not start <= key <= end)
    if outside:
        raise ValueError(f"{len(outside)} date(s) outside [{start}, {end}], e.g. {outside[0]}: slice explicitly.")
    cal = _calendar(calendar)
    try:
        sessions = tuple(ts.date() for ts in cal.sessions_in_range(start, end))
    except xcals.errors.DateOutOfBounds as exc:
        first, last = cal.first_session.date(), cal.last_session.date()
        raise ValueError(f"[{start}, {end}] is outside {calendar} {first}..{last}.") from exc
    off = sorted(set(keys) - set(sessions))
    if off:
        raise ValueError(f"Not {calendar} sessions (weekend/holiday/timezone shift?): {', '.join(map(str, off[:5]))}.")
    if not sessions:
        raise ValueError(f"No {calendar} sessions between {start} and {end}.")
    return sessions, np.array([float(returns_by_date.get(s, 0.0)) for s in sessions], dtype=np.float64)


def summarize_returns(
    returns_by_date: Mapping[date, float],
    *,
    calendar: str = "XNYS",
    start_date: date | None = None,
    end_date: date | None = None,
    rf_annual: float = 0.0,
    sessions_per_year: float = 252.0,
) -> PerformanceSummary:
    """Summarize the calendar-aligned series (zero-trade sessions count toward volatility and Sharpe).

    `rf_annual` is de-annualized geometrically; Sortino's downside deviation is the RMS shortfall
    below the daily risk-free rate over ALL sessions. A loss to zero equity is ruin (`-1.0`).
    """
    if not (math.isfinite(sessions_per_year) and sessions_per_year > 0.0):
        raise ValueError("sessions_per_year must be a positive finite number.")
    if not (math.isfinite(rf_annual) and rf_annual > -1.0):
        raise ValueError("rf_annual must be finite and > -1.")
    sessions, r = reindex_to_calendar(returns_by_date, calendar=calendar, start_date=start_date, end_date=end_date)
    ann = math.sqrt(sessions_per_year)
    excess = r - ((1.0 + rf_annual) ** (1.0 / sessions_per_year) - 1.0)
    mean_excess = float(np.mean(excess))
    std = 0.0 if r.size < 2 or np.ptp(r) == 0.0 else float(np.std(r, ddof=1))
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    total_return, cagr, equity = _growth(r, sessions_per_year)
    max_dd, dd_sessions = _drawdown(equity)
    var_95, cvar_95 = _tail(r)
    skew, kurtosis = _moments(r)
    active = [float(value) for value in returns_by_date.values()]
    return PerformanceSummary(
        calendar=calendar,
        start_date=sessions[0],
        end_date=sessions[-1],
        n_sessions=r.size,
        n_active_sessions=len(active),
        total_return=total_return,
        cagr=cagr,
        ann_vol=std * ann,
        sharpe=_ratio(mean_excess, std) * ann,
        sortino=_ratio(mean_excess, downside) * ann,
        calmar=_ratio(cagr, -max_dd),
        max_drawdown=max_dd,
        max_dd_duration_sessions=dd_sessions,
        skew=skew,
        kurtosis=kurtosis,
        hit_rate_daily=sum(value > 0.0 for value in active) / len(active) if active else 0.0,
        worst_day=float(np.min(r)),
        best_day=float(np.max(r)),
        var_95=var_95,
        cvar_95=cvar_95,
    )


def _ratio(numerator: float, denominator: float) -> float:
    return 0.0 if denominator <= 0.0 else numerator / denominator + 0.0


def _growth(r: FloatArray, sessions_per_year: float) -> tuple[float, float, FloatArray]:
    """`(total_return, cagr, equity)` from `1.0`; equity reaching `<= 0` stays at `0.0` (ruin)."""
    equity = np.cumprod(np.maximum(1.0 + r, 0.0))
    final = float(equity[-1])
    if final <= 0.0:
        return -1.0, -1.0, equity
    return final - 1.0, final ** (sessions_per_year / r.size) - 1.0, equity


def _drawdown(equity: FloatArray) -> tuple[float, int]:
    """`(max_drawdown <= 0, longest_run_underwater)` against the running peak incl. starting `1.0`."""
    drawdowns = equity / np.maximum.accumulate(np.maximum(equity, 1.0)) - 1.0
    longest = run = 0
    for underwater in drawdowns < -_DD_EPS:
        run = run + 1 if underwater else 0
        longest = max(longest, run)
    worst = float(np.min(drawdowns))
    return (0.0 if worst > -_DD_EPS else worst), longest


def _tail(r: FloatArray) -> tuple[float, float]:
    r_min = float(np.min(r))
    var_95 = max(float(np.quantile(r, 0.05)), r_min)
    cvar_95 = float(np.mean(r[r <= var_95]))
    return var_95, min(max(cvar_95, r_min), var_95)


def _moments(r: FloatArray) -> tuple[float | None, float | None]:
    deviations = r - float(np.mean(r))
    m2 = float(np.mean(deviations**2))
    if r.size < 3 or np.ptp(r) == 0.0 or m2 <= 0.0:
        return None, None
    return float(np.mean(deviations**3)) / m2**1.5, float(np.mean(deviations**4)) / m2**2 - 3.0


class TradeSummary(ImmutableContract):
    """Per-trade statistics on NET P&L (`win > 0`, `loss < 0`, `0 = scratch`).

    `None` marks an undefined ratio (no losses, no wins, or no risk units).
    """

    model_config = ConfigDict(allow_inf_nan=False)
    n_trades: int = Field(ge=1)
    win_rate: float = Field(ge=0.0, le=1.0)
    profit_factor: float | None = Field(ge=0.0)
    expectancy: float
    expectancy_r: float | None
    payoff_ratio: float | None = Field(ge=0.0)
    median_win: float | None = Field(gt=0.0)
    median_loss: float | None = Field(lt=0.0)
    max_loss_to_median_win: float | None = Field(ge=0.0)
    total_fees_usd: float = Field(ge=0.0)


def _finite_1d(name: str, values: Sequence[float], size: int | None = None) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must be a finite 1-D sequence.")
    if size is not None and array.size != size:
        raise ValueError(f"{name} has {array.size} entries; expected one per trade ({size}).")
    return array


def summarize_trades(
    net_pnls: Sequence[float],
    *,
    risk_units: Sequence[float] | None = None,
    fees_usd: Sequence[float] | None = None,
) -> TradeSummary:
    """Compute per-trade summary stats; `fees_usd` (>= 0, already inside `net_pnls`) are totalled."""
    pnl = _finite_1d("net_pnls", net_pnls)
    if pnl.size == 0:
        raise ValueError("net_pnls must not be empty.")
    risk = None if risk_units is None else _finite_1d("risk_units", risk_units, pnl.size)
    fees = np.zeros(0) if fees_usd is None else _finite_1d("fees_usd", fees_usd, pnl.size)
    if risk is not None and bool(np.any(risk <= 0.0)):
        raise ValueError("risk_units must all be > 0.")
    if bool(np.any(fees < 0.0)):
        raise ValueError("fees_usd must be >= 0 (costs); book rebates inside net_pnls.")
    wins, losses = pnl[pnl > 0.0], pnl[pnl < 0.0]
    median_win = float(np.median(wins)) if wins.size else None
    return TradeSummary(
        n_trades=pnl.size,
        win_rate=wins.size / pnl.size,
        profit_factor=float(wins.sum()) / float(-losses.sum()) if losses.size else None,
        expectancy=float(pnl.mean()),
        expectancy_r=None if risk is None else float(np.mean(pnl / risk)),
        payoff_ratio=float(wins.mean()) / float(-losses.mean()) if wins.size and losses.size else None,
        median_win=median_win,
        median_loss=float(np.median(losses)) if losses.size else None,
        max_loss_to_median_win=float(-np.min(losses)) / median_win if median_win and losses.size else None,
        total_fees_usd=float(fees.sum()),
    )


def filter_then_dedup(
    items: Iterable[_T],
    predicate: Callable[[_T], bool],
    key: Callable[[_T], Hashable],
) -> list[_T]:
    """Keep the first PASSING item per `key` in input order.

    Filtering first prevents an earlier failing row from shadowing a later valid row.
    """
    seen: set[Hashable] = set()
    kept: list[_T] = []
    for item in items:
        if predicate(item) and (marker := key(item)) not in seen:
            seen.add(marker)
            kept.append(item)
    return kept
