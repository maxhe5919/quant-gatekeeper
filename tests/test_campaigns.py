"""End-to-end tests for the generic clinical-trial campaign harness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from quant_gatekeeper import (
    AuditDecision,
    CampaignObservation,
    CampaignPassBars,
    CampaignReport,
    ExperimentLedger,
    GreekPnlBreakdown,
    HoldoutLockError,
    HypothesisCardV1,
    PlaceboReport,
    PreregManifestV1,
    aggregate_greek_pnl,
    evaluate_placebo_control,
    format_campaign_pack,
    reindex_to_calendar,
    run_generic_campaign,
    summarize_impulse_markouts,
    summarize_latency_decay,
)

CID = "CAMP-SBX-001"
CARD = HypothesisCardV1(
    campaign_id=CID,
    title="Generic sandbox hypothesis",
    target_sleeve="equities-sandbox",
    economic_mechanism="A generic injected signal captures a transient, mean-reverting dislocation.",
    counterparty_and_friction="Price-insensitive flow meets finite intermediary capacity.",
    kill_criteria=("Net expectancy <= 0 bps after costs.", "No excess over the matched placebo."),
    required_datasets=("synthetic",),
    author_agent="researcher-1",
    created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
)
MANIFEST = PreregManifestV1(
    campaign_id=CID,
    manifest_version="v1",
    created_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
    universe_spec="synthetic equity universe",
    train_start=date(2024, 1, 2),
    train_end=date(2024, 12, 31),
    valid_start=date(2025, 1, 2),
    valid_end=date(2025, 6, 30),
    holdout_start=date(2025, 7, 1),
    holdout_end=date(2025, 12, 31),
    entry_rule_spec="synthetic entry rule",
    exit_rule_spec="synthetic exit rule",
    pass_bar_spec="CampaignPassBars strict defaults",
)
RECORDED = datetime(2026, 12, 6, tzinfo=UTC)
HORIZONS = ("1m", "5m", "15m", "60m", "close")


def sessions(start: date, end: date, *, calendar: str = "XNYS") -> tuple[date, ...]:
    return reindex_to_calendar({}, calendar=calendar, start_date=start, end_date=end)[0]


def make_obs(
    variant: str,
    day: date,
    net_bps: float,
    i: int,
    *,
    cost_bps: float = 40.0,
    neighbor: float | None = None,
    shift: float | None = None,
    decision_utc_time: time = time(15, 0),
    **extra: Any,
) -> CampaignObservation:
    """One trade risking 100.0 with `net_bps` net of `cost_bps` (both bps of risk)."""
    return CampaignObservation(
        obs_id=f"{variant}-{i}",
        session_date=day,
        decision_time_utc=datetime.combine(day, decision_utc_time, UTC),
        variant_id=variant,
        gross_pnl=(net_bps + cost_bps) / 100.0,
        cost_paid=cost_bps / 100.0,
        risk_unit=100.0,
        placebo_neighbor_bps=neighbor,
        placebo_time_shift_bps=shift,
        markouts_bps={h: net_bps * w for h, w in zip(HORIZONS, (0.2, 0.4, 0.7, 0.9, 1.0), strict=True)},
        latency_net_bps={1: net_bps, 5: net_bps * 0.8, 15: net_bps * 0.6, 60: net_bps * 0.3},
        **extra,
    )


def _split_rows(
    rng: np.random.Generator,
    start: date,
    end: date,
    offset: int,
    *,
    calendar: str = "XNYS",
    decision_utc_time: time = time(15, 0),
    **kw: Any,
) -> list[CampaignObservation]:
    rows = []
    for i, day in enumerate(sessions(start, end, calendar=calendar)):
        net = float(400.0 + 1000.0 * rng.standard_normal())
        neighbor = kw.get("neighbor", lambda n, j: n - 300.0 + 300.0 * rng.standard_normal())(net, i)
        rows.append(
            make_obs(
                "VAR_1",
                day,
                net,
                offset + i,
                cost_bps=kw.get("cost_bps", 40.0),
                neighbor=neighbor,
                shift=float(300.0 * rng.standard_normal()),
                decision_utc_time=decision_utc_time,
            )
        )
    return rows


def campaign_data(
    *,
    holdout: bool = False,
    seed: int = 7,
    calendar: str = "XNYS",
    decision_utc_time: time = time(15, 0),
    **kw: Any,
) -> dict[str, list[CampaignObservation]]:
    """VAR_1 (base) > VAR_2 > VAR_3 > VAR_4 on TRAIN; VAR_1 also on VALID (and HOLDOUT if asked)."""
    rng = np.random.default_rng(seed)
    train_days = sessions(MANIFEST.train_start, MANIFEST.train_end, calendar=calendar)
    data = {
        f"VAR_{k + 1}": [
            make_obs(
                f"VAR_{k + 1}",
                d,
                float(m + 1000.0 * rng.standard_normal()),
                i,
                decision_utc_time=decision_utc_time,
            )
            for i, d in enumerate(train_days)
        ]
        for k, m in enumerate((400.0, 250.0, 100.0, -50.0))
    }
    data["VAR_1"] += _split_rows(
        rng,
        MANIFEST.valid_start,
        MANIFEST.valid_end,
        10_000,
        calendar=calendar,
        decision_utc_time=decision_utc_time,
        **kw,
    )
    if holdout:
        data["VAR_1"] += _split_rows(
            rng,
            MANIFEST.holdout_start,
            MANIFEST.holdout_end,
            20_000,
            calendar=calendar,
            decision_utc_time=decision_utc_time,
        )
    return data


def run(ledger: ExperimentLedger, data: Mapping[str, Sequence[CampaignObservation]], **kw: Any) -> CampaignReport:
    defaults: dict[str, Any] = {
        "hypothesis": CARD,
        "manifest": MANIFEST,
        "base_variant_id": "VAR_1",
        "git_commit": "abc1234",
        "recorded_at_utc": RECORDED,
        "base_params": {"p_entry": 1.0, "p_exit": 2.0},
        "plateau_eval": lambda params: 50.0,
    }
    return run_generic_campaign(observations_by_variant=data, ledger=ledger, **(defaults | kw))


def test_passing_campaign_keeps_holdout_sealed() -> None:
    with ExperimentLedger() as ledger:
        report = run(ledger, campaign_data(), author_model_family="AuthorA", auditor_model_family="AuditorB")
        assert isinstance(report, CampaignReport) and report.holdout_evaluated is False and report.holdout_passed is None
        assert report.audit_report.decision == AuditDecision.AUDIT_PASSED_FOR_INCUBATION
        assert report.audit_report.blocking_findings == () and report.ledger_chain_valid
        assert [t.split_evaluated for t in report.trials] == ["TRAIN"] * 4 + ["VALID"]
        assert report.trials[-1].disposition == "ACTIVE_CANDIDATE" and report.global_n_trials == ledger.n_trials() == 5
        assert report.validation_metrics.global_n_trials == 5 and report.prereg_sha256 == MANIFEST.compute_sha256()
        assert report.study_summary.verdict == report.run_manifest.verdict == "PASS"
        assert report.run_manifest.split == "valid" and report.valid_trade_summary.n_trades == 122
    with ExperimentLedger() as fresh, pytest.raises(ValueError, match="sealed holdout"):
        run(fresh, campaign_data(holdout=True))


def test_non_us_exchange_calendar_uses_its_own_timezone() -> None:
    # 01:00 UTC is 10:00 JST on the SAME session date in Tokyo (XTKS),
    # even though it is 20:00 EST on the PREVIOUS date in New York (XNYS).
    tokyo_data = campaign_data(calendar="XTKS", decision_utc_time=time(1, 0))
    tokyo_card = CARD.model_copy(update={"target_sleeve": "japan-large-cap"})
    with ExperimentLedger() as ledger:
        report = run(ledger, tokyo_data, hypothesis=tokyo_card, bars=CampaignPassBars(calendar="XTKS"))
        assert report.audit_report.timezone_parity_passed is True
        assert report.audit_report.decision == AuditDecision.AUDIT_PASSED_FOR_INCUBATION
        assert report.run_manifest.calendar == "XTKS"

    # 16:00 UTC is 01:00 JST on the NEXT day in Tokyo -> must flag timezone parity failure.
    shifted = campaign_data(calendar="XTKS", decision_utc_time=time(16, 0))
    with ExperimentLedger() as ledger:
        bad = run(ledger, shifted, hypothesis=tokyo_card, bars=CampaignPassBars(calendar="XTKS"))
        assert bad.audit_report.timezone_parity_passed is False
        assert bad.audit_report.decision == AuditDecision.BLOCKED
        assert any("XTKS" in f and "Asia/Tokyo" in f for f in bad.audit_report.blocking_findings)


def test_holdout_is_evaluated_once_then_locked() -> None:
    with ExperimentLedger() as ledger:
        report = run(ledger, campaign_data(holdout=True), unlock_holdout=True)
        assert report.holdout_evaluated and report.holdout_passed is True and report.holdout_summary is not None
        assert report.trials[-1].split_evaluated == "HOLDOUT_ONE_SHOT"
        assert report.trials[-1].disposition == "PROMOTED_TO_PAPER" and report.run_manifest.split == "holdout"
        assert report.study_summary.dsr is None and "UNLOCKED once" in format_campaign_pack(report)
        with pytest.raises(HoldoutLockError):
            run(ledger, campaign_data(holdout=True), unlock_holdout=True)
        assert ledger.verify_chain()


def test_rerun_on_persisted_ledger_appends_and_deflates(tmp_path: Path) -> None:
    db = str(tmp_path / "ledger.sqlite")
    with ExperimentLedger(db) as initial:
        first = run(initial, campaign_data())
    with ExperimentLedger(db) as reopened:
        second = run(reopened, campaign_data())
        assert (first.global_n_trials, second.global_n_trials) == (5, 10) and reopened.verify_chain()
    assert second.ledger_chain_valid and (first.run_tag, second.run_tag) == ("R00000", "R00005")
    assert {t.trial_id for t in first.trials}.isdisjoint(t.trial_id for t in second.trials)
    assert second.validation_metrics.deflated_sharpe_prob < first.validation_metrics.deflated_sharpe_prob


@pytest.mark.parametrize(
    ("data_kw", "run_kw", "finding"),
    [
        ({"neighbor": lambda net, i: net + (1.0 if i % 2 else -1.0)}, {}, "neighbor placebo t-stat"),
        ({"cost_bps": 900.0}, {}, "cost breakeven"),
        ({}, {"source_files": {"signal.py": "edge = px.shift(-1) - px\n"}}, "lookahead NEGATIVE_SHIFT_LOOKAHEAD"),
    ],
)
def test_failing_bar_blocks_and_kills_valid(
    data_kw: dict[str, Any],
    run_kw: dict[str, Any],
    finding: str,
) -> None:
    with ExperimentLedger() as ledger:
        report = run(ledger, campaign_data(**data_kw), **run_kw)
        audit = report.audit_report
        assert audit.decision == AuditDecision.BLOCKED and any(finding in f for f in audit.blocking_findings)
        assert report.trials[-1].disposition == "KILLED_NEGATIVE_SPACE"
        assert [t.trial_id for t in ledger.negative_space(CID)] == [report.trials[-1].trial_id]
        assert report.study_summary.verdict == "KILL" and audit.lookahead_checks_passed == ("source_files" not in run_kw)


def test_placebo_markouts_latency_decay_and_greek_identity() -> None:
    days = sessions(date(2025, 1, 2), date(2025, 1, 31))
    rows = [
        make_obs("VAR_1", d, 100.0 + 10.0 * i, i, shift=40.0 + (5.0 if i % 2 else -5.0))
        for i, d in enumerate(days)
    ]
    shifted = evaluate_placebo_control(rows, kind="time_shift", seed=11)
    assert isinstance(shifted, PlaceboReport) and shifted.n_paired == len(rows) and shifted.t_stat > 1.5
    assert shifted.control_mean_bps == pytest.approx(40.0 - 5.0 * (len(rows) % 2) / len(rows))
    assert shifted.bootstrap_p_value is not None and shifted.bootstrap_p_value < 0.05
    mean = float(np.mean([r.net_bps_of_risk for r in rows]))
    markouts = summarize_impulse_markouts(rows)
    assert list(markouts) == list(HORIZONS) and markouts["close"] == pytest.approx(mean)
    assert summarize_impulse_markouts(rows, ("2h",)) == {"2h": None}
    decay = summarize_latency_decay(rows)
    assert list(decay) == [1, 5, 15, 60] and decay[60] == pytest.approx(0.3 * mean)
    legs = {"delta_pnl": 1.0, "gamma_pnl": 0.5, "vega_pnl": -0.25, "theta_pnl": -0.1, "residual_pnl": 0.05}
    with pytest.raises(ValidationError, match="Greek legs"):
        GreekPnlBreakdown(**legs, total_pnl=1.3)
    greek = GreekPnlBreakdown(**legs, total_pnl=1.2)
    total = aggregate_greek_pnl([make_obs("VAR_1", days[0], 1.0, i, greek_pnl=greek) for i in range(3)])
    assert total is not None and total.total_pnl == pytest.approx(3.6) and total.vega_pnl == pytest.approx(-0.75)


def _leader_data(flip: bool) -> dict[str, list[CampaignObservation]]:
    rng = np.random.default_rng(0)
    days = sessions(MANIFEST.train_start, MANIFEST.train_end)
    half, data = len(days) // 2, {}
    for k in range(4):
        means = [(600.0, -300.0), (-300.0, 600.0), (0.0, 0.0), (0.0, 0.0)][k]
        data[f"VAR_{k + 1}"] = [
            make_obs(f"VAR_{k + 1}", d, means[0 if i < half or not flip else 1] + 500.0 * rng.standard_normal(), i)
            for i, d in enumerate(days)
        ]
    data["VAR_1"] += [
        make_obs("VAR_1", d, 300.0 + 500.0 * rng.standard_normal(), 9_000 + i, neighbor=0.0)
        for i, d in enumerate(sessions(MANIFEST.valid_start, MANIFEST.valid_end))
    ]
    return data


def test_cpcv_selects_in_sample_leader_on_train_idx() -> None:
    with ExperimentLedger() as l1, ExperimentLedger() as l2:
        steady = run(l1, _leader_data(flip=False)).validation_metrics
        flipped = run(l2, _leader_data(flip=True))
    m = flipped.validation_metrics
    assert steady.cpcv_p05_sharpe == pytest.approx(steady.cpcv_median_sharpe)
    assert m.cpcv_median_sharpe < 0.0 < min(t.net_sharpe for t in flipped.trials[:2])
    assert m.cpcv_p05_sharpe < m.cpcv_median_sharpe < steady.cpcv_median_sharpe
    assert any("CPCV median" in f for f in flipped.audit_report.blocking_findings)


def test_format_campaign_pack_has_ten_deterministic_sections() -> None:
    with ExperimentLedger() as ledger:
        report = run(ledger, campaign_data())
    pack = format_campaign_pack(report)
    headings = [line for line in pack.splitlines() if line.startswith("## ")]
    assert [h.split(".")[0] for h in headings] == [f"## {n}" for n in range(1, 11)]
    for needle in (
        "holdout_locked: True",
        "CPCV median",
        "CSCV PBO",
        "breakeven multiple",
        "neighbor: n=122",
        "time_shift: n=122",
        "1m=",
        "close=",
        "1s=",
        "60s=",
        "AUDIT_PASSED_FOR_INCUBATION",
    ):
        assert needle in pack
    assert pack == format_campaign_pack(report)
