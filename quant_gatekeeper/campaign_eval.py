"""Strategy-agnostic campaign diagnostics: markouts, latency decay, placebo controls, Greek P&L."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import numpy as np

from quant_gatekeeper.campaign_models import (
    GREEK_IDENTITY_TOLERANCE,
    CampaignObservation,
    GreekPnlBreakdown,
    PlaceboReport,
)
from quant_gatekeeper.stats_tests import paired_block_bootstrap, t_stat

_MIN_T_OBS = 3
_GREEK_LEGS = ("delta_pnl", "gamma_pnl", "vega_pnl", "theta_pnl", "residual_pnl")


def _mean_or_none(values: list[float]) -> float | None:
    return math.fsum(values) / len(values) if values else None


def safe_t_stat(values: Sequence[float]) -> float:
    """`t_stat` against 0, returning `0.0` (no evidence) below 3 observations or at zero variance."""
    if len(values) < _MIN_T_OBS or float(np.ptp(np.asarray(values, dtype=np.float64))) == 0.0:
        return 0.0
    return t_stat(values)


def summarize_impulse_markouts(
    observations: Sequence[CampaignObservation],
    horizons: Sequence[str] = ("1m", "5m", "15m", "60m", "close"),
) -> dict[str, float | None]:
    """Mean markout (bps) per horizon over the observations that report it; `None` if none do."""
    return {
        horizon: _mean_or_none([obs.markouts_bps[horizon] for obs in observations if horizon in obs.markouts_bps])
        for horizon in horizons
    }


def summarize_latency_decay(
    observations: Sequence[CampaignObservation],
    delays_seconds: Sequence[int] = (1, 5, 15, 60),
) -> dict[int, float | None]:
    """Mean net bps when the entry is delayed by each latency (seconds); `None` if unreported."""
    return {
        delay: _mean_or_none([obs.latency_net_bps[delay] for obs in observations if delay in obs.latency_net_bps])
        for delay in delays_seconds
    }


def evaluate_placebo_control(
    observations: Sequence[CampaignObservation],
    *,
    kind: Literal["neighbor", "time_shift"] = "neighbor",
    seed: int,
    block_length: int = 5,
    n_resamples: int = 1000,
) -> PlaceboReport:
    """Pair each observation's net bps of risk with its matched placebo control.

    `t_stat` is on the paired excess (`0.0` below 3 pairs); the moving-block bootstrap p-value
    is computed once there are at least `max(block_length, 2)` pairs.
    """
    if kind not in ("neighbor", "time_shift"):
        raise ValueError("kind must be 'neighbor' or 'time_shift'.")
    pairs = [
        (obs.net_bps_of_risk, matched)
        for obs in observations
        if (matched := obs.placebo_neighbor_bps if kind == "neighbor" else obs.placebo_time_shift_bps)
        is not None
    ]
    if not pairs:
        return PlaceboReport(
            kind=kind,
            n_paired=0,
            treatment_mean_bps=0.0,
            control_mean_bps=0.0,
            excess_mean_bps=0.0,
            t_stat=0.0,
        )
    treatment = [pair[0] for pair in pairs]
    control = [pair[1] for pair in pairs]
    excess = [t - c for t, c in pairs]
    p_value = None
    if len(pairs) >= max(block_length, 2):
        boot = paired_block_bootstrap(
            treatment, control, block_length=block_length, n_resamples=n_resamples, seed=seed
        )
        p_value = boot.p_value_two_sided
    return PlaceboReport(
        kind=kind,
        n_paired=len(pairs),
        treatment_mean_bps=math.fsum(treatment) / len(pairs),
        control_mean_bps=math.fsum(control) / len(pairs),
        excess_mean_bps=math.fsum(excess) / len(pairs),
        t_stat=safe_t_stat(excess),
        bootstrap_p_value=p_value,
    )


def aggregate_greek_pnl(observations: Sequence[CampaignObservation]) -> GreekPnlBreakdown | None:
    """Sum per-trade Greek decompositions (`None` if none supplied) and re-check the identity."""
    breakdowns = [obs.greek_pnl for obs in observations if obs.greek_pnl is not None]
    if not breakdowns:
        return None
    sums = {leg: math.fsum(getattr(b, leg) for b in breakdowns) for leg in _GREEK_LEGS}
    total = math.fsum(b.total_pnl for b in breakdowns)
    gap = abs(math.fsum(sums.values()) - total)
    if gap > GREEK_IDENTITY_TOLERANCE:
        raise ValueError(f"Aggregated Greek legs miss the summed total by {gap!r} (> 1e-6).")
    return GreekPnlBreakdown(total_pnl=total, **sums)
