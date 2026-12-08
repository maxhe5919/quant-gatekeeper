"""Generic clinical-trial campaign runner: pre-register, split, record trials, and audit."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from quant_gatekeeper.campaign_eval import (
    aggregate_greek_pnl,
    safe_t_stat,
    summarize_impulse_markouts,
    summarize_latency_decay,
)
from quant_gatekeeper.campaign_models import CampaignObservation, CampaignPassBars, CampaignReport
from quant_gatekeeper.campaign_stats import CampaignSplits, partition_observations, split_summary
from quant_gatekeeper.campaign_validation import (
    ValidationOutcome,
    audit_checks,
    validate_base_variant,
)
from quant_gatekeeper.contracts import (
    AuditDecision,
    AuditReportV1,
    HypothesisCardV1,
    PreregManifestV1,
    RunManifestV1,
    StudySummaryV1,
    TrialRecordV1,
    require_aware_utc,
)
from quant_gatekeeper.ledger import ExperimentLedger
from quant_gatekeeper.metrics import PerformanceSummary, summarize_trades

_Split = Literal["TRAIN", "VALID", "HOLDOUT_ONE_SHOT"]
_Obs = Sequence[CampaignObservation]


@dataclass(frozen=True)
class _Run:
    """Context shared by every trial of one run; `run_tag` keeps re-runs append-only and unique."""

    manifest: PreregManifestV1
    prereg: str
    run_tag: str
    git_commit: str
    recorded: datetime
    bars: CampaignPassBars
    base: str


def _mean_bps(observations: _Obs) -> float:
    return math.fsum(o.net_bps_of_risk for o in observations) / len(observations) if observations else 0.0


def _own_bar_failures(observations: _Obs, bars: CampaignPassBars, split: str) -> list[str]:
    found = []
    if (mean := _mean_bps(observations)) < bars.min_valid_expectancy_bps:
        found.append(f"{split} net expectancy {mean:.2f} bps < {bars.min_valid_expectancy_bps:.2f}")
    if len(observations) < bars.min_valid_trades:
        found.append(f"{split} trade count {len(observations)} < {bars.min_valid_trades}")
    return found


def _trial(
    run: _Run,
    variant: str,
    split: _Split,
    observations: _Obs,
    summary: PerformanceSummary,
    failures: Sequence[str],
    *,
    promotable: bool = False,
) -> TrialRecordV1:
    """TRAIN stays ACTIVE_CANDIDATE; failed VALID/HOLDOUT is KILLED; only clean holdout promotes."""
    passed = not failures
    killed = not passed and split != "TRAIN"
    return TrialRecordV1(
        trial_id=f"{run.manifest.campaign_id}:{run.run_tag}:{split}:{variant}",
        campaign_id=run.manifest.campaign_id,
        prereg_sha256=run.prereg,
        git_commit=run.git_commit,
        split_evaluated=split,
        net_expectancy_bps=_mean_bps(observations),
        net_sharpe=summary.sharpe,
        max_drawdown_pct=summary.max_drawdown,
        trade_count=len(observations),
        passed_prereg_bar=passed,
        disposition=(
            "KILLED_NEGATIVE_SPACE"
            if killed
            else "PROMOTED_TO_PAPER"
            if promotable and passed
            else "ACTIVE_CANDIDATE"
        ),
        notes="; ".join(failures)[:500],
        recorded_at_utc=run.recorded,
    )


def _prepare(
    hypothesis: HypothesisCardV1,
    manifest: PreregManifestV1,
    ledger: ExperimentLedger,
    git_commit: str,
    recorded_at_utc: datetime,
    bars: CampaignPassBars,
    base: str,
) -> _Run:
    """Validate UTC timestamp & campaign ID, registering Hypothesis -> Prereg on first run."""
    recorded = require_aware_utc(recorded_at_utc)
    if manifest.campaign_id != hypothesis.campaign_id:
        raise ValueError("manifest.campaign_id must equal hypothesis.campaign_id.")
    prereg = manifest.compute_sha256()
    prior_trials = ledger.n_trials(manifest.campaign_id)
    if prior_trials == 0:
        ledger.register_hypothesis(hypothesis)
        ledger.register_prereg(manifest, prereg)
    tag = f"R{prior_trials:05d}"
    return _Run(manifest, prereg, tag, git_commit, recorded, bars, base)


def _record(ledger: ExperimentLedger, trials: list[TrialRecordV1], trial: TrialRecordV1) -> None:
    ledger.record_trial(trial)
    trials.append(trial)


def _provenance(
    run: _Run,
    observations: _Obs,
    summary: PerformanceSummary,
    *,
    holdout: bool,
    passed: bool,
    dsr: float,
    git_dirty: bool,
) -> tuple[RunManifestV1, StudySummaryV1]:
    """Build `RunManifestV1` and `StudySummaryV1` for the headline split (holdout or valid)."""
    m, bars, verdict = run.manifest, run.bars, "PASS" if passed else "KILL"
    config = json.dumps(bars.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    manifest = RunManifestV1(
        study=m.campaign_id,
        run_id=f"{m.campaign_id}:{run.run_tag}",
        variant=run.base,
        timestamp_utc=run.recorded,
        git_sha=run.git_commit,
        git_dirty=git_dirty,
        prereg_sha256=run.prereg,
        config_sha256=hashlib.sha256(config.encode("utf-8")).hexdigest(),
        python_version=platform.python_version(),
        seed=bars.bootstrap_seed,
        calendar=bars.calendar,
        data_start=m.train_start,
        data_end=m.holdout_end if holdout else m.valid_end,
        split="holdout" if holdout else "valid",
        cost_tier="real",
        command="run_generic_campaign",
        verdict=verdict,
    )
    study = StudySummaryV1(
        study=m.campaign_id,
        variant=run.base,
        as_of_date=run.recorded.date(),
        sample_start=summary.start_date,
        sample_end=summary.end_date,
        cost_tier="real",
        sharpe=summary.sharpe,
        max_drawdown=summary.max_drawdown,
        t_stat=safe_t_stat([o.net_bps_of_risk for o in observations]),
        dsr=None if holdout else dsr,
        n_trades=len(observations),
        verdict=verdict,
        report_relpath=f"reports/{m.campaign_id}/{run.run_tag}.md",
    )
    return manifest, study


def _audit(
    run: _Run,
    outcome: ValidationOutcome,
    blockers: Sequence[str],
    hygiene: tuple[list[str], list[str], list[str]],
    families: tuple[str, str],
) -> AuditReportV1:
    lookahead, clock, cost = hygiene
    return AuditReportV1(
        audit_id=f"AUDIT:{run.manifest.campaign_id}:{run.run_tag}",
        campaign_id=run.manifest.campaign_id,
        author_model_family=families[0],
        auditor_model_family=families[1],
        decision=AuditDecision.BLOCKED if blockers else AuditDecision.AUDIT_PASSED_FOR_INCUBATION,
        lookahead_checks_passed=not lookahead,
        timezone_parity_passed=not clock,
        bid_ask_cost_checks_passed=not cost,
        validation_metrics=outcome.metrics,
        blocking_findings=tuple(blockers),
        audited_at_utc=run.recorded,
    )


def run_generic_campaign(
    *,
    hypothesis: HypothesisCardV1,
    manifest: PreregManifestV1,
    observations_by_variant: Mapping[str, Sequence[CampaignObservation]],
    base_variant_id: str,
    ledger: ExperimentLedger,
    git_commit: str,
    recorded_at_utc: datetime,
    bars: CampaignPassBars | None = None,
    base_params: Mapping[str, float] | None = None,
    plateau_eval: Callable[[Mapping[str, float]], float] | None = None,
    source_files: Mapping[str, str] | None = None,
    unlock_holdout: bool = False,
    author_model_family: str = "UNDECLARED_AUTHOR",
    auditor_model_family: str = "QUANT_GATEKEEPER",
    git_dirty: bool = False,
) -> CampaignReport:
    """Run one pre-registered campaign end-to-end.

    Evaluates TRAIN for every variant, VALID for `base_variant_id`, and the one-shot HOLDOUT only
    when `unlock_holdout=True` (a second holdout attempt raises `HoldoutLockError`).
    `plateau_eval` maps a parameter dict to net expectancy in bps. Every failed bar is a blocker.
    """
    bars = bars or CampaignPassBars()
    splits = partition_observations(
        manifest,
        observations_by_variant,
        base_variant_id,
        unlock_holdout=unlock_holdout,
        calendar=bars.calendar,
    )
    run = _prepare(hypothesis, manifest, ledger, git_commit, recorded_at_utc, bars, base_variant_id)
    hygiene = audit_checks(splits, source_files, calendar=run.bars.calendar)
    trials: list[TrialRecordV1] = []
    summaries = {
        v: split_summary(o, manifest.train_start, manifest.train_end, run.bars)
        for v, o in splits.train.items()
    }
    for variant in sorted(splits.train):
        failures = _own_bar_failures(splits.train[variant], run.bars, "TRAIN")
        _record(ledger, trials, _trial(run, variant, "TRAIN", splits.train[variant], summaries[variant], failures))
    outcome = validate_base_variant(
        splits,
        manifest,
        run.bars,
        ledger.n_trials() + 1,
        base_params=base_params,
        plateau_eval=plateau_eval,
    )
    blockers = [
        *hygiene[0],
        *hygiene[1],
        *hygiene[2],
        *_own_bar_failures(splits.valid, run.bars, "VALID"),
        *outcome.failures,
    ]
    valid_summary = split_summary(splits.valid, manifest.valid_start, manifest.valid_end, run.bars)
    _record(ledger, trials, _trial(run, base_variant_id, "VALID", splits.valid, valid_summary, blockers))
    holdout_summary = None
    if unlock_holdout:
        holdout_summary = split_summary(splits.holdout, manifest.holdout_start, manifest.holdout_end, run.bars)
        blockers += _own_bar_failures(splits.holdout, run.bars, "HOLDOUT")
        _record(
            ledger,
            trials,
            _trial(
                run,
                base_variant_id,
                "HOLDOUT_ONE_SHOT",
                splits.holdout,
                holdout_summary,
                blockers,
                promotable=True,
            ),
        )
    return _report(
        run,
        ledger,
        splits,
        outcome,
        trials,
        blockers,
        hygiene,
        summaries[base_variant_id],
        valid_summary,
        holdout_summary,
        (author_model_family, auditor_model_family),
        git_dirty,
    )


def _report(
    run: _Run,
    ledger: ExperimentLedger,
    splits: CampaignSplits,
    outcome: ValidationOutcome,
    trials: list[TrialRecordV1],
    blockers: list[str],
    hygiene: tuple[list[str], list[str], list[str]],
    train_summary: PerformanceSummary,
    valid_summary: PerformanceSummary,
    holdout_summary: PerformanceSummary | None,
    families: tuple[str, str],
    git_dirty: bool,
) -> CampaignReport:
    holdout = holdout_summary is not None
    headline = splits.holdout if holdout else splits.valid
    run_manifest, study = _provenance(
        run,
        headline,
        holdout_summary or valid_summary,
        holdout=holdout,
        passed=not blockers,
        dsr=outcome.metrics.deflated_sharpe_prob,
        git_dirty=git_dirty,
    )
    valid = splits.valid
    return CampaignReport(
        campaign_id=run.manifest.campaign_id,
        run_tag=run.run_tag,
        prereg_sha256=run.prereg,
        ledger_chain_valid=ledger.verify_chain(),
        global_n_trials=ledger.n_trials(),
        holdout_evaluated=holdout,
        holdout_passed=trials[-1].passed_prereg_bar if holdout else None,
        train_summary=train_summary,
        valid_summary=valid_summary,
        valid_trade_summary=summarize_trades(
            [o.net_pnl for o in valid],
            risk_units=[o.risk_unit for o in valid],
            fees_usd=[o.cost_paid for o in valid],
        ),
        holdout_summary=holdout_summary,
        impulse_markouts=summarize_impulse_markouts(valid),
        latency_decay=summarize_latency_decay(valid),
        neighbor_placebo=outcome.neighbor,
        time_shift_placebo=outcome.time_shift,
        greek_pnl=aggregate_greek_pnl(valid),
        cost_ladder=outcome.cost_ladder,
        lookahead_findings=tuple(hygiene[0]),
        trials=tuple(trials),
        validation_metrics=outcome.metrics,
        audit_report=_audit(run, outcome, blockers, hygiene, families),
        run_manifest=run_manifest,
        study_summary=study,
    )
