"""Significance tests: t-stats (plain / Newey-West HAC), paired block bootstrap, p-value adjustment.

Pure NumPy; bootstrap randomness requires an explicit non-negative integer seed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from pydantic import ConfigDict, Field, model_validator

from quant_gatekeeper.contracts import FloatArray, ImmutableContract


def _series(values: ArrayLike, name: str) -> FloatArray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size < 2 or not bool(np.all(np.isfinite(array))):
        raise ValueError(f"{name} must be a finite 1-D series with >= 2 observations.")
    return array


def t_stat(series: ArrayLike, *, null_mean: float = 0.0, hac_lags: int = 0) -> float:
    """t-statistic of mean(series) against `null_mean`.

    `hac_lags == 0`: classic studentized t (sample std, n - 1). `hac_lags > 0`: Newey-West HAC
    with Bartlett weights `1 - l / (hac_lags + 1)` on the `1/n` autocovariances of the demeaned
    series (no small-sample correction). A constant series returns `0.0` at `null_mean` and raises
    `ValueError` otherwise (never +/-inf).
    """
    x = _series(series, "series")
    if not math.isfinite(null_mean):
        raise ValueError("null_mean must be finite.")
    if isinstance(hac_lags, bool) or not 0 <= hac_lags < x.size:
        raise ValueError(f"hac_lags must be an int in [0, {x.size - 1}].")
    if np.ptp(x) == 0.0:
        if float(x[0]) == null_mean:
            return 0.0
        raise ValueError("Constant series: zero variance leaves the t-statistic undefined.")
    if hac_lags == 0:
        variance = float(np.var(x, ddof=1))
    else:
        u = x - float(np.mean(x))
        variance = float(u @ u) / x.size
        for lag in range(1, hac_lags + 1):
            variance += 2.0 * (1.0 - lag / (hac_lags + 1)) * float(u[lag:] @ u[:-lag]) / x.size
    if not variance > 0.0:
        raise ValueError("Non-positive long-run variance; the t-statistic is undefined.")
    return (float(np.mean(x)) - null_mean) / math.sqrt(variance / x.size)


class BootstrapDiffResult(ImmutableContract):
    """Paired moving-block bootstrap of mean(treatment - control).

    Provides a percentile confidence interval and a two-sided p-value
    `(1 + #{|null mean| >= |observed|}) / (1 + n_resamples)` from the H0-centered resamples.
    """

    model_config = ConfigDict(allow_inf_nan=False)

    observed_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float = Field(ge=0.0, le=1.0)
    n_resamples: int = Field(ge=1)
    block_length: int = Field(ge=1)
    seed: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered_interval(self) -> BootstrapDiffResult:
        if self.ci_low > self.ci_high:
            raise ValueError("ci_low must be <= ci_high.")
        return self


def paired_block_bootstrap(
    treatment: ArrayLike,
    control: ArrayLike,
    *,
    block_length: int = 5,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int,
) -> BootstrapDiffResult:
    """Moving-block bootstrap of paired differences `d = treatment - control`.

    Pairs stay aligned so shared market days cancel, while blocks preserve serial correlation.
    `seed` is required and must be a non-negative integer.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be an explicit non-negative int.")
    treated, base = _series(treatment, "treatment"), _series(control, "control")
    if treated.shape != base.shape:
        raise ValueError("treatment and control must be paired series of equal length.")
    if not (1 <= block_length <= treated.size and n_resamples >= 1 and 0.0 < confidence < 1.0):
        raise ValueError("Need 1 <= block_length <= n, n_resamples >= 1 and 0 < confidence < 1.")
    diffs = treated - base
    observed = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(diffs.size / block_length)
    starts = rng.integers(0, diffs.size - block_length + 1, size=(n_resamples, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_length)).reshape(n_resamples, -1)[:, : diffs.size]
    boot_means = diffs[idx].mean(axis=1)
    null_means = (diffs - observed)[idx].mean(axis=1)
    exceed = int(np.count_nonzero(np.abs(null_means) >= abs(observed)))
    tail = (1.0 - confidence) / 2.0
    return BootstrapDiffResult(
        observed_diff=observed,
        ci_low=float(np.quantile(boot_means, tail)),
        ci_high=float(np.quantile(boot_means, 1.0 - tail)),
        p_value_two_sided=(1 + exceed) / (1 + n_resamples),
        n_resamples=n_resamples,
        block_length=block_length,
        seed=seed,
    )


def adjust_pvalues(
    p_values: Sequence[float],
    *,
    method: Literal["holm", "bh"] = "bh",
) -> tuple[float, ...]:
    """Holm-Bonferroni (FWER) or Benjamini-Hochberg (FDR) adjusted p-values in input order."""
    if method not in ("holm", "bh"):
        raise ValueError("method must be 'holm' or 'bh'.")
    p = np.asarray(p_values, dtype=np.float64)
    if p.ndim != 1 or not bool(np.all((p >= 0.0) & (p <= 1.0))):  # NaN fails both comparisons
        raise ValueError("p_values must be a 1-D sequence of probabilities in [0, 1].")
    m = p.size
    if m == 0:
        return ()
    order = np.argsort(p, kind="stable")
    ranks = np.arange(1, m + 1, dtype=np.float64)
    if method == "holm":
        adjusted = np.maximum.accumulate((m - ranks + 1.0) * p[order])
    else:
        adjusted = np.minimum.accumulate((m / ranks * p[order])[::-1])[::-1]
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(adjusted, 0.0, 1.0)
    return tuple(float(value) for value in out)
