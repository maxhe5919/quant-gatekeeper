"""Campaign split partitioning, calendar-aligned daily returns, and overfit diagnostics."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from quant_gatekeeper.campaign_models import BPS_PER_UNIT, CampaignObservation, CampaignPassBars
from quant_gatekeeper.contracts import FloatArray, PreregManifestV1
from quant_gatekeeper.metrics import (
    PerformanceSummary,
    calendar_timezone,
    reindex_to_calendar,
    summarize_returns,
)
from quant_gatekeeper.statistics import (
    block_bootstrap_max_drawdown,
    cpcv_path_sharpes,
    cscv_pbo,
    deflated_sharpe_ratio,
)

_Obs = Sequence[CampaignObservation]


@dataclass(frozen=True)
class CampaignSplits:
    """Observations per pre-registered split: TRAIN for every variant, VALID/HOLDOUT for base only."""

    train: dict[str, tuple[CampaignObservation, ...]]
    valid: tuple[CampaignObservation, ...]
    holdout: tuple[CampaignObservation, ...]


def _split_of(manifest: PreregManifestV1, day: date) -> str:
    if manifest.train_start <= day <= manifest.train_end:
        return "TRAIN"
    if manifest.valid_start <= day <= manifest.valid_end:
        return "VALID"
    if manifest.holdout_start <= day <= manifest.holdout_end:
        return "HOLDOUT"
    raise ValueError(f"Observation on {day} falls outside every pre-registered split window.")


def partition_observations(
    manifest: PreregManifestV1,
    observations_by_variant: Mapping[str, _Obs],
    base_variant_id: str,
    *,
    unlock_holdout: bool,
    calendar: str,
) -> CampaignSplits:
    """Strictly partition observations by session date before any ledger write.

    Raises (never drops silently) on: a missing base variant, fewer than 2 variants, a date
    outside every split window, a mislabelled variant, VALID/HOLDOUT rows for a non-base variant,
    holdout rows while the holdout is sealed, a non-session date (weekend/holiday), or an empty
    VALID (or unlocked HOLDOUT) sample.
    """
    if base_variant_id not in observations_by_variant:
        raise ValueError(f"Base variant {base_variant_id!r} has no observations.")
    if len(observations_by_variant) < 2:
        raise ValueError("A campaign needs >= 2 variants for CSCV PBO and the cross-trial Sharpe variance.")
    buckets: dict[str, dict[str, list[CampaignObservation]]] = defaultdict(lambda: defaultdict(list))
    for variant, observations in sorted(observations_by_variant.items()):
        buckets[variant]["TRAIN"] = []
        for obs in observations:
            if obs.variant_id != variant:
                raise ValueError(f"{obs.obs_id} is labelled {obs.variant_id!r} but filed under {variant!r}.")
            split = _split_of(manifest, obs.session_date)
            if split == "HOLDOUT" and not unlock_holdout:
                raise ValueError(f"{obs.obs_id} is inside the sealed holdout; pass unlock_holdout=True.")
            if split != "TRAIN" and variant != base_variant_id:
                raise ValueError(f"{obs.obs_id}: only the base variant may be evaluated on {split}.")
            buckets[variant][split].append(obs)
    days = {o.session_date for split in buckets.values() for rows in split.values() for o in rows}
    reindex_to_calendar(
        dict.fromkeys(days, 0.0),
        calendar=calendar,
        start_date=manifest.train_start,
        end_date=manifest.holdout_end,
    )
    base = buckets[base_variant_id]
    if not base["VALID"] or (unlock_holdout and not base["HOLDOUT"]):
        raise ValueError("The base variant needs VALID observations (and HOLDOUT ones when unlocked).")
    return CampaignSplits(
        train={variant: tuple(split["TRAIN"]) for variant, split in buckets.items()},
        valid=tuple(base["VALID"]),
        holdout=tuple(base["HOLDOUT"]),
    )


def _daily_returns(observations: _Obs, risk_fraction: float) -> dict[date, float]:
    """Fractional equity return per session: each trade risks `risk_fraction` of equity."""
    by_day: dict[date, float] = defaultdict(float)
    for obs in observations:
        by_day[obs.session_date] += risk_fraction * obs.net_bps_of_risk / BPS_PER_UNIT
    return dict(by_day)


def _window_returns(observations: _Obs, start: date, end: date, bars: CampaignPassBars) -> FloatArray:
    returns = _daily_returns(observations, bars.risk_fraction_per_trade)
    return reindex_to_calendar(returns, calendar=bars.calendar, start_date=start, end_date=end)[1]


def split_summary(observations: _Obs, start: date, end: date, bars: CampaignPassBars) -> PerformanceSummary:
    """`PerformanceSummary` over every exchange session of the split window (idle sessions = 0.0)."""
    returns = _daily_returns(observations, bars.risk_fraction_per_trade)
    return summarize_returns(returns, calendar=bars.calendar, start_date=start, end_date=end)


@dataclass(frozen=True)
class _OverfitDiagnostics:
    """Clinical-trial overfit statistics of one campaign run."""

    cpcv_median_sharpe: float
    cpcv_p05_sharpe: float
    pbo: float
    trials_sharpe_variance: float
    dsr: float
    bootstrap_max_dd_1y: float


def _per_period_sharpe(column: FloatArray) -> float:
    std = float(np.std(column, ddof=1))
    return 0.0 if std == 0.0 else float(np.mean(column)) / std


def _cpcv(matrix: FloatArray, bars: CampaignPassBars) -> FloatArray:
    """CPCV paths of the selection loop: pick the best in-sample variant on `train_idx`,
    then take its returns on `test_idx`.
    """

    def evaluate(train_idx: np.ndarray, test_idx: np.ndarray) -> FloatArray:
        best = int(np.argmax(matrix[train_idx].mean(axis=0)))
        selected: FloatArray = matrix[test_idx, best]
        return selected

    return cpcv_path_sharpes(
        matrix.shape[0],
        bars.cpcv_groups,
        bars.cpcv_test_groups,
        evaluate,
        purge=bars.cpcv_purge,
        embargo=bars.cpcv_embargo,
    )


def overfit_diagnostics(
    splits: CampaignSplits,
    manifest: PreregManifestV1,
    bars: CampaignPassBars,
    n_trials: int,
) -> _OverfitDiagnostics:
    """Run CPCV, CSCV PBO, and cross-trial Sharpe variance on TRAIN; DSR and bootstrap DD on VALID."""
    train = sorted(splits.train)
    matrix = np.column_stack([
        _window_returns(splits.train[variant], manifest.train_start, manifest.train_end, bars)
        for variant in train
    ])
    paths = _cpcv(matrix, bars)
    sharpes = np.array([_per_period_sharpe(matrix[:, j]) for j in range(matrix.shape[1])])
    variance = float(np.var(sharpes, ddof=1))
    valid = _window_returns(splits.valid, manifest.valid_start, manifest.valid_end, bars)
    return _OverfitDiagnostics(
        cpcv_median_sharpe=float(np.median(paths)),
        cpcv_p05_sharpe=float(np.quantile(paths, 0.05)),
        pbo=cscv_pbo(matrix, bars.cscv_splits),
        trials_sharpe_variance=variance,
        dsr=deflated_sharpe_ratio(valid, n_trials, trials_sharpe_variance=variance),
        bootstrap_max_dd_1y=block_bootstrap_max_drawdown(valid, horizon_days=252, seed=bars.bootstrap_seed),
    )


def timezone_findings(observations: _Obs, *, calendar: str = "XNYS") -> list[str]:
    """Clock parity: each decision time, read in the exchange calendar's timezone, must match `session_date`."""
    tz = calendar_timezone(calendar)
    return [
        f"{obs.obs_id}: decision {obs.decision_time_utc.isoformat()} is not on {calendar} session {obs.session_date} ({tz})"
        for obs in observations
        if obs.decision_time_utc.astimezone(tz).date() != obs.session_date
    ]
