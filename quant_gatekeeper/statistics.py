"""Overfitting and robustness statistics: DSR, CPCV, CSCV PBO, plateaus, cost ladder, bootstrap DD.

Pure NumPy/SciPy; randomness is strictly seeded so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from math import ceil

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr, ndtri
from scipy.stats import kurtosis, rankdata, skew

from quant_gatekeeper.contracts import FloatArray

_EULER_GAMMA = 0.5772156649015329
_MIN_SR_VAR_BRACKET = 1e-12  # a real series sits near 1; a two-point one at +/-1e-16 rounding
_IntArray = NDArray[np.int64]


def _as_1d(returns: ArrayLike, min_len: int = 3) -> FloatArray:
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or r.size < min_len or not bool(np.all(np.isfinite(r))):
        raise ValueError(f"Expected a finite 1-D series with >= {min_len} observations.")
    return r


def _sharpe(r: FloatArray, periods_per_year: float = 1.0) -> float:
    std = float(np.std(r, ddof=1))
    return 0.0 if std == 0.0 else float(np.mean(r)) / std * float(np.sqrt(periods_per_year))


def deflated_sharpe_ratio(
    returns: ArrayLike,
    n_trials: int,
    *,
    trials_sharpe_variance: float | None = None,
) -> float:
    """Bailey & Lopez de Prado (2014): P(true SR > expected max SR of n_trials null trials).

    `trials_sharpe_variance` is the variance of the per-period Sharpe ratios across ALL
    `n_trials` (e.g. ledger `net_sharpe / sqrt(periods_per_year)`). Required once `n_trials > 1`:
    this series' own estimator variance understates a real search's dispersion and flatters DSR.
    """
    r = _as_1d(returns)
    if n_trials < 1 or float(np.std(r, ddof=1)) == 0.0:
        raise ValueError("DSR needs n_trials >= 1 and non-constant returns.")
    sr = _sharpe(r)
    gamma3, gamma4 = float(skew(r)), float(kurtosis(r, fisher=False))
    bracket = 1.0 - gamma3 * sr + (gamma4 - 1.0) / 4.0 * sr * sr  # >= 0 by Pearson's inequality
    if not bracket > _MIN_SR_VAR_BRACKET:  # ~0 (sign = rounding) only for two-point returns
        raise ValueError("Sharpe estimator variance is ~0 (two-point returns); the DSR is undefined.")
    sr_var = bracket / (r.size - 1)
    sr0 = 0.0
    if n_trials > 1:
        if trials_sharpe_variance is None or not trials_sharpe_variance > 0.0:
            raise ValueError("n_trials > 1 needs a positive cross-trial trials_sharpe_variance.")
        z_max = (1.0 - _EULER_GAMMA) * ndtri(1.0 - 1.0 / n_trials) + _EULER_GAMMA * ndtri(
            1.0 - 1.0 / (n_trials * np.e)
        )
        sr0 = float(np.sqrt(trials_sharpe_variance) * z_max)
    return float(ndtr((sr - sr0) / np.sqrt(sr_var)))


@dataclass(frozen=True)
class CpcvSplit:
    """One CPCV fold: purged/embargoed train indices and the concatenated test groups."""

    train_idx: _IntArray
    test_idx: _IntArray
    test_groups: tuple[int, ...]


def cpcv_splits(
    n_obs: int,
    n_groups: int,
    n_test_groups: int,
    *,
    purge: int = 0,
    embargo: int = 0,
) -> tuple[CpcvSplit, ...]:
    """All C(n_groups, n_test_groups) folds; drops `purge` obs before and `embargo` after tests."""
    if not 0 < n_test_groups < n_groups <= n_obs or purge < 0 or embargo < 0:
        raise ValueError("Require 0 < n_test_groups < n_groups <= n_obs and purge, embargo >= 0.")
    groups = np.array_split(np.arange(n_obs, dtype=np.int64), n_groups)
    splits: list[CpcvSplit] = []
    for combo in combinations(range(n_groups), n_test_groups):
        keep = np.ones(n_obs, dtype=bool)
        for g in combo:
            start, end = int(groups[g][0]), int(groups[g][-1]) + 1
            keep[max(0, start - purge) : min(n_obs, end + embargo)] = False
        test = np.concatenate([groups[g] for g in combo])
        splits.append(CpcvSplit(np.flatnonzero(keep).astype(np.int64), test, combo))
    return tuple(splits)


def cpcv_path_sharpes(
    n_obs: int,
    n_groups: int,
    n_test_groups: int,
    evaluate: Callable[[_IntArray, _IntArray], ArrayLike],
    *,
    purge: int = 0,
    embargo: int = 0,
    periods_per_year: float = 252.0,
) -> FloatArray:
    """Annualized Sharpe of each of the C(N-1, k-1) stitched out-of-sample CPCV paths."""
    groups = np.array_split(np.arange(n_obs), n_groups)
    oos_by_group: list[list[FloatArray]] = [[] for _ in range(n_groups)]
    for split in cpcv_splits(n_obs, n_groups, n_test_groups, purge=purge, embargo=embargo):
        oos = np.asarray(evaluate(split.train_idx, split.test_idx), dtype=np.float64)
        if oos.shape != split.test_idx.shape:
            raise ValueError("evaluate() must return one OOS return per test index.")
        offset = 0
        for g in split.test_groups:
            oos_by_group[g].append(oos[offset : offset + groups[g].size])
            offset += groups[g].size
    n_paths = len(oos_by_group[0])
    paths = [np.concatenate([oos_by_group[g][j] for g in range(n_groups)]) for j in range(n_paths)]
    return np.array([_sharpe(path, periods_per_year) for path in paths])


def cscv_pbo(performance: ArrayLike, n_splits: int = 16) -> float:
    """Bailey et al. (2014) CSCV Probability of Backtest Overfitting for a (T x N) return matrix."""
    m = np.asarray(performance, dtype=np.float64)
    if m.ndim != 2 or m.shape[1] < 2 or n_splits % 2 or m.shape[0] < n_splits:
        raise ValueError("Need a (T x N>=2) matrix, an even n_splits and T >= n_splits.")
    blocks = np.array_split(np.arange(m.shape[0]), n_splits)

    def column_sharpes(rows: _IntArray) -> FloatArray:
        sub = m[rows]
        std = sub.std(axis=0, ddof=1)
        out: FloatArray = np.divide(sub.mean(axis=0), std, out=np.zeros(m.shape[1]), where=std > 0)
        return out

    overfit = 0
    combos = list(combinations(range(n_splits), n_splits // 2))
    for combo in combos:
        in_sample = np.concatenate([blocks[i] for i in combo])
        out_sample = np.concatenate([blocks[i] for i in range(n_splits) if i not in combo])
        best = int(np.argmax(column_sharpes(in_sample)))
        omega = float(rankdata(column_sharpes(out_sample))[best]) / (m.shape[1] + 1)
        overfit += int(np.log(omega / (1.0 - omega)) <= 0.0)
    return overfit / len(combos)


@dataclass(frozen=True)
class PlateauResult:
    """Share of one-at-a-time parameter neighbors that still clear the pass bar."""

    pass_rate: float
    n_neighbors: int
    failed_neighbors: tuple[str, ...]


def parameter_plateau(
    base_params: Mapping[str, float],
    evaluate: Callable[[Mapping[str, float]], float],
    pass_threshold: float,
    *,
    relative_steps: Sequence[float] = (-0.5, -0.25, 0.25, 0.5),
) -> PlateauResult:
    """Perturb each parameter by +/-25% and +/-50%; a sharp peak (low pass rate) signals overfitting.

    A zero-valued parameter raises: a relative step cannot move it, so it would pass untested.
    """
    zero = sorted(name for name, value in base_params.items() if value == 0.0)
    if not base_params or not relative_steps or zero:
        raise ValueError(f"Need >= 1 parameter and step, none zero-valued (zero-valued: {zero}).")
    if evaluate(base_params) < pass_threshold:
        raise ValueError("Base parameters do not clear the pass bar; a plateau is meaningless.")
    failed: list[str] = []
    n = 0
    for name, value in base_params.items():
        for step in relative_steps:
            n += 1
            if evaluate({**base_params, name: value * (1.0 + step)}) < pass_threshold:
                failed.append(f"{name}{step:+.0%}")
    return PlateauResult(pass_rate=(n - len(failed)) / n, n_neighbors=n, failed_neighbors=tuple(failed))


@dataclass(frozen=True)
class CostLadder:
    """Mean net expectancy (bps) per cost multiple, and the multiple where it reaches zero."""

    net_expectancy_bps: dict[float, float]
    breakeven_multiple: float


def cost_sensitivity_ladder(
    gross_bps: ArrayLike,
    cost_bps: ArrayLike,
    *,
    multiples: Sequence[float] = (0.5, 1.0, 2.0, 3.0),
) -> CostLadder:
    """Net = gross - m * modeled cost per trade; zero modeled cost is rejected as an illusion."""
    gross_per_trade, cost = _as_1d(gross_bps, 1), _as_1d(cost_bps, 1)
    if gross_per_trade.shape != cost.shape:
        raise ValueError("gross_bps and cost_bps must be per-trade series of equal length.")
    if np.any(cost < 0.0) or float(np.mean(cost)) == 0.0:
        raise ValueError("Modeled costs must be non-negative with a positive mean.")
    gross, mean_cost = float(np.mean(gross_per_trade)), float(np.mean(cost))
    ladder = {float(m): gross - m * mean_cost for m in multiples}
    return CostLadder(net_expectancy_bps=ladder, breakeven_multiple=max(gross / mean_cost, 0.0))


def block_bootstrap_max_drawdown(
    returns: ArrayLike,
    *,
    horizon_days: int = 252,
    block_length: int = 10,
    n_paths: int = 2000,
    confidence: float = 0.95,
    seed: int = 20261205,
) -> float:
    """Moving-block bootstrap of forward max drawdown; returns the `confidence` worst DD (<= 0)."""
    r = _as_1d(returns, block_length)
    rng = np.random.default_rng(seed)
    n_blocks = ceil(horizon_days / block_length)
    starts = rng.integers(0, r.size - block_length + 1, size=(n_paths, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)).reshape(n_paths, -1)[:, :horizon_days]
    equity = np.cumprod(1.0 + r[idx], axis=1)
    peaks = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
    drawdowns = (equity / peaks - 1.0).min(axis=1)
    return min(float(np.quantile(drawdowns, 1.0 - confidence)), 0.0)
