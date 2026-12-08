"""Contract invariants: free-form target_sleeve, disjoint splits, audit separation, provenance."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from quant_gatekeeper import (
    AuditDecision,
    AuditReportV1,
    HypothesisCardV1,
    ManifestAmendmentV1,
    PreregManifestV1,
    RunManifestV1,
    StudySummaryV1,
    ValidationMetricsV1,
)

TS = datetime(2026, 1, 2, tzinfo=UTC)
HASH_A = "a" * 64
HASH_B = "b" * 64
HASH_C = "c" * 64


def _card(**overrides: Any) -> HypothesisCardV1:
    fields: dict[str, Any] = {
        "campaign_id": "MOM-2026-001",
        "title": "Overnight mean reversion study",
        "target_sleeve": "us-equities-intraday",
        "economic_mechanism": "Closing imbalance pushes prices away from fundamental value and reverts at open.",
        "counterparty_and_friction": "Benchmark-tracking funds rebalance at close despite inventory constraints.",
        "kill_criteria": ("Net expectancy <= 0 bps after spread/fees.", "No excess over time-shifted placebo."),
        "required_datasets": ("daily_ohlcv", "nbbo_snapshots"),
        "author_agent": "researcher-1",
        "created_at_utc": TS,
    }
    return HypothesisCardV1(**(fields | overrides))


def _manifest(**overrides: Any) -> PreregManifestV1:
    fields: dict[str, Any] = {
        "campaign_id": "MOM-2026-001",
        "manifest_version": "v1",
        "created_at_utc": TS,
        "universe_spec": "Liquid large-cap US equities",
        "train_start": date(2024, 1, 2),
        "train_end": date(2024, 12, 31),
        "valid_start": date(2025, 1, 2),
        "valid_end": date(2025, 6, 30),
        "holdout_start": date(2025, 7, 1),
        "holdout_end": date(2025, 12, 31),
        "entry_rule_spec": "Enter at close when imbalance z-score > 2.0",
        "exit_rule_spec": "Exit at next regular session open",
        "pass_bar_spec": "CampaignPassBars strict defaults",
    }
    return PreregManifestV1(**(fields | overrides))


def _metrics() -> ValidationMetricsV1:
    return ValidationMetricsV1(
        campaign_id="MOM-2026-001",
        global_n_trials=5,
        cpcv_median_sharpe=1.1,
        cpcv_p05_sharpe=0.4,
        deflated_sharpe_prob=0.85,
        cscv_pbo=0.1,
        parameter_plateau_pass_rate=0.75,
        cost_breakeven_multiple=2.5,
        placebo_outperformance_tstat=2.2,
        bootstrap_95pct_max_dd_1y=-0.08,
    )


def test_hypothesis_card_accepts_any_non_blank_target_sleeve() -> None:
    for name in ("us-equities-momentum", "tokyo-close-arb", "FX Carry Desk", "book_01"):
        assert _card(target_sleeve=name).target_sleeve == name
    for bad in ("", "   ", "\t\n"):
        with pytest.raises(ValidationError):
            _card(target_sleeve=bad)
    with pytest.raises(ValidationError):
        _card(kill_criteria=("only one criterion",))


def test_prereg_manifest_requires_strictly_disjoint_splits_and_real_costs() -> None:
    m = _manifest()
    assert len(m.compute_sha256()) == 64
    assert m.compute_sha256() == _manifest().compute_sha256()
    with pytest.raises(ValidationError, match="strictly chronological"):
        _manifest(train_end=date(2025, 1, 2), valid_start=date(2025, 1, 2))
    with pytest.raises(ValidationError, match="strictly chronological"):
        _manifest(valid_end=date(2025, 7, 1), holdout_start=date(2025, 7, 1))
    with pytest.raises(ValidationError):
        _manifest(uses_tradable_bid_ask=False)
    with pytest.raises(ValidationError):
        _manifest(includes_per_leg_fees=False)


def test_audit_report_enforces_author_auditor_separation_and_blockers() -> None:
    base: dict[str, Any] = {
        "audit_id": "AUD-1",
        "campaign_id": "MOM-2026-001",
        "author_model_family": "AuthorA",
        "auditor_model_family": "AuditorB",
        "decision": AuditDecision.AUDIT_PASSED_FOR_INCUBATION,
        "lookahead_checks_passed": True,
        "timezone_parity_passed": True,
        "bid_ask_cost_checks_passed": True,
        "validation_metrics": _metrics(),
        "blocking_findings": (),
        "audited_at_utc": TS,
    }
    assert AuditReportV1(**base).decision == AuditDecision.AUDIT_PASSED_FOR_INCUBATION
    with pytest.raises(ValidationError, match="MUST differ"):
        AuditReportV1(**(base | {"auditor_model_family": " authora "}))
    with pytest.raises(ValidationError, match="Cannot pass audit"):
        AuditReportV1(**(base | {"lookahead_checks_passed": False}))
    with pytest.raises(ValidationError, match="blocking_findings"):
        AuditReportV1(**(base | {"blocking_findings": ("issue",)}))
    with pytest.raises(ValidationError, match="at least one blocking finding"):
        AuditReportV1(**(base | {"decision": AuditDecision.BLOCKED}))


def test_run_manifest_amendment_chain_and_exploratory_guard() -> None:
    a1 = ManifestAmendmentV1(
        amended_at_utc=datetime(2026, 1, 3, tzinfo=UTC),
        reason="Add liquidity filter before VALID.",
        prior_prereg_sha256=HASH_A,
        new_prereg_sha256=HASH_B,
    )
    a2 = ManifestAmendmentV1(
        amended_at_utc=datetime(2026, 1, 4, tzinfo=UTC),
        reason="Tighten fee schedule to exchange tier.",
        prior_prereg_sha256=HASH_B,
        new_prereg_sha256=HASH_C,
    )
    fields: dict[str, Any] = {
        "study": "MOM-2026-001",
        "run_id": "MOM-2026-001:R0",
        "variant": "base",
        "timestamp_utc": datetime(2026, 1, 5, tzinfo=UTC),
        "git_sha": "abc1234",
        "git_dirty": False,
        "prereg_sha256": HASH_C,
        "config_sha256": HASH_A,
        "amendments": (a1, a2),
        "python_version": "3.12.0",
        "seed": 42,
        "calendar": "XNYS",
        "data_start": date(2024, 1, 2),
        "data_end": date(2025, 6, 30),
        "split": "valid",
        "cost_tier": "real",
        "command": "run_generic_campaign",
        "verdict": "PASS",
    }
    assert len(RunManifestV1(**fields).amendments) == 2
    with pytest.raises(ValidationError, match="exploratory"):
        RunManifestV1(**(fields | {"status_exploratory": True}))
    with pytest.raises(ValidationError, match="Amendments must chain"):
        RunManifestV1(**(fields | {"amendments": (a2, a1)}))
    with pytest.raises(ValidationError, match="last amendment"):
        RunManifestV1(**(fields | {"prereg_sha256": HASH_B}))


def test_study_summary_rejects_future_samples_and_unsafe_paths() -> None:
    base: dict[str, Any] = {
        "study": "MOM-2026-001",
        "variant": "base",
        "as_of_date": date(2025, 7, 1),
        "sample_start": date(2025, 1, 2),
        "sample_end": date(2025, 6, 30),
        "cost_tier": "real",
        "sharpe": 1.2,
        "max_drawdown": -0.05,
        "t_stat": 2.4,
        "dsr": 0.88,
        "n_trades": 90,
        "verdict": "PASS",
        "report_relpath": "reports/mom/r0.md",
    }
    assert StudySummaryV1(**base).verdict == "PASS"
    with pytest.raises(ValidationError, match="as_of_date"):
        StudySummaryV1(**(base | {"sample_end": date(2025, 7, 2)}))
    for bad_path in ("/etc/passwd", "C:/reports/r0.md", "../outside.md"):
        with pytest.raises(ValidationError, match="repository-relative"):
            StudySummaryV1(**(base | {"report_relpath": bad_path}))
