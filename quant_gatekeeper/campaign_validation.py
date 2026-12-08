"""Skeptic checks of a generic campaign: lookahead/clock/cost hygiene and statistical VALID bars."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from quant_gatekeeper.campaign_eval import evaluate_placebo_control
from quant_gatekeeper.campaign_models import BPS_PER_UNIT, CampaignPassBars, PlaceboReport
from quant_gatekeeper.campaign_stats import CampaignSplits, overfit_diagnostics, timezone_findings
from quant_gatekeeper.causality import scan_source_for_lookahead
from quant_gatekeeper.contracts import PreregManifestV1, ValidationMetricsV1
from quant_gatekeeper.statistics import CostLadder, cost_sensitivity_ladder, parameter_plateau


def audit_checks(
    splits: CampaignSplits,
    source_files: Mapping[str, str] | None,
    *,
    calendar: str = "XNYS",
) -> tuple[list[str], list[str], list[str]]:
    """Return `(lookahead_findings, clock_findings, zero_cost_findings)`."""
    lookahead = [
        f"lookahead {f.rule} at {f.location}: {f.detail}"
        for name, code in sorted((source_files or {}).items())
        for f in scan_source_for_lookahead(code, name)
    ]
    every = [o for obs in splits.train.values() for o in obs] + [*splits.valid, *splits.holdout]
    clock = []
    if tz := timezone_findings(every, calendar=calendar):
        clock.append(f"timezone parity: {len(tz)} observation(s) off their session, e.g. {tz[0]}")
    cost = []
    if free := [o.obs_id for o in (*splits.valid, *splits.holdout) if o.cost_paid == 0.0]:
        cost.append(f"cost illusion: {len(free)} VALID/HOLDOUT trade(s) carry zero modeled cost, e.g. {free[0]}")
    return lookahead, clock, cost


def _plateau(
    base_params: Mapping[str, float] | None,
    plateau_eval: Callable[[Mapping[str, float]], float] | None,
    bars: CampaignPassBars,
) -> tuple[float, list[str]]:
    """Plateau pass rate of `plateau_eval` (net expectancy bps) vs the expectancy bar; untested blocks."""
    if base_params is None or plateau_eval is None:
        return 0.0, ["parameter plateau not evaluated (base_params and plateau_eval are required)"]
    try:
        rate = parameter_plateau(base_params, plateau_eval, bars.min_valid_expectancy_bps).pass_rate
    except ValueError as exc:
        return 0.0, [f"parameter plateau failed: {exc}"]
    if rate < bars.min_plateau_pass_rate:
        return rate, [f"plateau pass rate {rate:.2f} < {bars.min_plateau_pass_rate:.2f}"]
    return rate, []


def _placebo_bar(placebos: Sequence[PlaceboReport], bar: float) -> tuple[float, list[str]]:
    """Worst t-stat across paired controls; zero paired controls is itself a blocker."""
    evaluated = [p for p in placebos if p.n_paired > 0]
    if not evaluated:
        return 0.0, ["no placebo control was paired (neighbor or time_shift is required)"]
    failures = [f"{p.kind} placebo t-stat {p.t_stat:.2f} < {bar:.2f}" for p in evaluated if p.t_stat < bar]
    return min(p.t_stat for p in evaluated), failures


@dataclass(frozen=True)
class ValidationOutcome:
    """Validation metrics of the base variant, its diagnostics, and every failed statistical bar."""

    metrics: ValidationMetricsV1
    neighbor: PlaceboReport
    time_shift: PlaceboReport
    cost_ladder: CostLadder
    failures: tuple[str, ...]


def validate_base_variant(
    splits: CampaignSplits,
    manifest: PreregManifestV1,
    bars: CampaignPassBars,
    n_trials: int,
    *,
    base_params: Mapping[str, float] | None,
    plateau_eval: Callable[[Mapping[str, float]], float] | None,
) -> ValidationOutcome:
    """Run placebos, cost ladder, CPCV / PBO / DSR / bootstrap DD (global `n_trials`), and plateau."""
    valid = splits.valid
    diag = overfit_diagnostics(splits, manifest, bars, n_trials)
    neighbor = evaluate_placebo_control(valid, kind="neighbor", seed=bars.bootstrap_seed)
    time_shift = evaluate_placebo_control(valid, kind="time_shift", seed=bars.bootstrap_seed)
    placebo_t, failures = _placebo_bar((neighbor, time_shift), bars.min_placebo_tstat)
    ladder = cost_sensitivity_ladder(
        [o.gross_pnl / o.risk_unit * BPS_PER_UNIT for o in valid],
        [o.cost_paid / o.risk_unit * BPS_PER_UNIT for o in valid],
    )
    plateau_rate, plateau_failures = _plateau(base_params, plateau_eval, bars)
    checks = [
        (
            ladder.breakeven_multiple < bars.min_cost_breakeven_multiple,
            f"cost breakeven {ladder.breakeven_multiple:.2f}x < {bars.min_cost_breakeven_multiple:.2f}x",
        ),
        (
            diag.dsr < bars.min_dsr,
            f"deflated Sharpe {diag.dsr:.3f} < {bars.min_dsr:.3f} (N_trials={n_trials})",
        ),
        (
            diag.pbo > bars.max_pbo,
            f"CSCV PBO {diag.pbo:.3f} > {bars.max_pbo:.3f}",
        ),
        (
            diag.cpcv_median_sharpe <= 0.0,
            f"CPCV median OOS Sharpe {diag.cpcv_median_sharpe:.2f} <= 0",
        ),
    ]
    failures += [message for failed, message in checks if failed] + plateau_failures
    metrics = ValidationMetricsV1(
        campaign_id=manifest.campaign_id,
        global_n_trials=n_trials,
        cpcv_median_sharpe=diag.cpcv_median_sharpe,
        cpcv_p05_sharpe=diag.cpcv_p05_sharpe,
        deflated_sharpe_prob=diag.dsr,
        cscv_pbo=diag.pbo,
        parameter_plateau_pass_rate=plateau_rate,
        cost_breakeven_multiple=ladder.breakeven_multiple,
        placebo_outperformance_tstat=placebo_t,
        bootstrap_95pct_max_dd_1y=diag.bootstrap_max_dd_1y,
    )
    return ValidationOutcome(metrics, neighbor, time_shift, ladder, tuple(failures))
