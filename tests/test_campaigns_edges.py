"""Edge and failure-mode tests for the generic campaign harness."""

from __future__ import annotations

from datetime import UTC, date, datetime, time
from typing import Any

import pytest
from pydantic import ValidationError

from quant_gatekeeper import (
    AuditDecision,
    CampaignObservation,
    CampaignPassBars,
    ExperimentLedger,
    aggregate_greek_pnl,
    evaluate_placebo_control,
    summarize_latency_decay,
)
from tests.test_campaigns import CARD, MANIFEST, campaign_data, make_obs, run, sessions

DAY = date(2025, 1, 2)


@pytest.mark.parametrize(
    "overrides",
    [
        {"gross_pnl": float("nan")},
        {"gross_pnl": float("inf")},
        {"cost_paid": -0.01},
        {"risk_unit": 0.0},
        {"latency_net_bps": {0: 1.0}},
        {"markouts_bps": {"5m": float("nan")}},
        {"decision_time_utc": datetime(2025, 1, 2, 15)},
    ],
)
def test_observation_rejects_non_finite_negative_and_naive_inputs(overrides: dict[str, Any]) -> None:
    fields: dict[str, Any] = {
        "obs_id": "o-1",
        "session_date": DAY,
        "decision_time_utc": datetime(2025, 1, 2, 15, tzinfo=UTC),
        "variant_id": "VAR_1",
        "gross_pnl": 1.5,
        "cost_paid": 0.5,
        "risk_unit": 200.0,
    }
    assert CampaignObservation(**fields).net_bps_of_risk == pytest.approx(50.0)
    with pytest.raises(ValidationError):
        CampaignObservation(**(fields | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"cpcv_groups": 4, "cpcv_test_groups": 4},
        {"cscv_splits": 7},
        {"risk_fraction_per_trade": 0.0},
        {"risk_fraction_per_trade": 1.5},
        {"min_dsr": 1.2},
        {"max_pbo": float("nan")},
    ],
)
def test_pass_bars_reject_incoherent_settings(overrides: dict[str, Any]) -> None:
    assert CampaignPassBars().min_valid_trades == 5
    with pytest.raises(ValidationError):
        CampaignPassBars(**overrides)


def _relabel(data: dict[str, list[CampaignObservation]]) -> dict[str, list[CampaignObservation]]:
    return data | {"VAR_2": [*data["VAR_2"], make_obs("VAR_1", DAY, 1.0, 99)]}


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: {k: v for k, v in d.items() if k != "VAR_1"}, "Base variant"),
        (lambda d: {"VAR_1": d["VAR_1"]}, ">= 2 variants"),
        (lambda d: d | {"VAR_2": [*d["VAR_2"], make_obs("VAR_2", date(2023, 6, 1), 1.0, 99)]}, "outside every"),
        (_relabel, "filed under"),
        (lambda d: d | {"VAR_2": [*d["VAR_2"], make_obs("VAR_2", DAY, 1.0, 99)]}, "only the base variant"),
        (lambda d: d | {"VAR_1": [o for o in d["VAR_1"] if o.session_date < MANIFEST.valid_start]}, "needs VALID"),
    ],
)
def test_partition_never_drops_rows_silently(mutate: Any, message: str) -> None:
    with ExperimentLedger() as ledger:
        with pytest.raises(ValueError, match=message):
            run(ledger, mutate(campaign_data()))
        assert ledger.n_trials() == 0 and ledger.verify_chain()


def test_unlock_without_holdout_rows_naive_clock_and_campaign_mismatch_raise() -> None:
    with ExperimentLedger() as ledger, pytest.raises(ValueError, match="HOLDOUT ones"):
        run(ledger, campaign_data(), unlock_holdout=True)
    with ExperimentLedger() as ledger, pytest.raises(ValueError, match="Naive"):
        run(ledger, campaign_data(), recorded_at_utc=datetime(2026, 12, 6))
    other = CARD.model_copy(update={"campaign_id": "CAMP-SBX-999"})
    with ExperimentLedger() as ledger, pytest.raises(ValueError, match="campaign_id"):
        run(ledger, campaign_data(), hypothesis=other)


def test_holiday_rows_are_rejected_and_calendar_filtering_skips_them() -> None:
    juneteenth = date(2025, 6, 19)
    assert juneteenth not in sessions(MANIFEST.valid_start, MANIFEST.valid_end)
    data = campaign_data()
    data["VAR_1"].append(make_obs("VAR_1", juneteenth, 50.0, 77_777, neighbor=0.0))
    with ExperimentLedger() as ledger, pytest.raises(ValueError, match="Not XNYS sessions"):
        run(ledger, data)
    open_days = set(sessions(MANIFEST.train_start, MANIFEST.valid_end))
    cleaned = {v: [o for o in rows if o.session_date in open_days] for v, rows in data.items()}
    with ExperimentLedger() as ledger:
        assert run(ledger, cleaned).audit_report.decision == AuditDecision.AUDIT_PASSED_FOR_INCUBATION


def test_untested_bars_and_hygiene_failures_block() -> None:
    data = campaign_data()
    valid = [o for o in data["VAR_1"] if o.session_date >= MANIFEST.valid_start]
    shifted = valid[0].model_copy(
        update={"decision_time_utc": datetime.combine(valid[0].session_date, time(3, 0), UTC)}
    )
    free = valid[1].model_copy(update={"gross_pnl": valid[1].net_pnl, "cost_paid": 0.0})
    blind = [
        o.model_copy(update={"placebo_neighbor_bps": None, "placebo_time_shift_bps": None})
        for o in [shifted, free, *valid[2:]]
    ]
    data["VAR_1"] = [o for o in data["VAR_1"] if o.session_date < MANIFEST.valid_start] + blind
    with ExperimentLedger() as ledger:
        report = run(ledger, data, base_params=None, plateau_eval=None)
    audit = report.audit_report
    assert audit.decision == AuditDecision.BLOCKED and not audit.timezone_parity_passed
    assert not audit.bid_ask_cost_checks_passed and audit.lookahead_checks_passed
    for needle in ("timezone parity", "cost illusion", "no placebo control", "plateau not evaluated"):
        assert any(needle in finding for finding in audit.blocking_findings), needle
    assert report.validation_metrics.parameter_plateau_pass_rate == 0.0
    assert report.neighbor_placebo.n_paired == 0 and report.greek_pnl is None


def test_failing_plateau_and_strict_bars_block() -> None:
    def spiky(p: Any) -> float:
        return 50.0 if p["p_entry"] == 1.0 and p["p_exit"] >= 2.0 else 0.0

    with ExperimentLedger() as l1, ExperimentLedger() as l2, ExperimentLedger() as l3:
        plateau = run(l1, campaign_data(), plateau_eval=spiky)
        base_fails = run(l2, campaign_data(), plateau_eval=lambda p: 0.0)
        strict = run(l3, campaign_data(), bars=CampaignPassBars(min_valid_trades=500, min_dsr=1.0, max_pbo=0.0))
    assert any("plateau pass rate 0.25 < 0.50" in f for f in plateau.audit_report.blocking_findings)
    assert any("parameter plateau failed" in f for f in base_fails.audit_report.blocking_findings)
    findings = " | ".join(strict.audit_report.blocking_findings)
    assert "VALID trade count 122 < 500" in findings and "deflated Sharpe" in findings and "CSCV PBO" in findings


def test_small_samples_never_fake_significance() -> None:
    rows = [make_obs("VAR_1", d, 100.0, i, neighbor=0.0) for i, d in enumerate(sessions(DAY, date(2025, 1, 3)))]
    tiny = evaluate_placebo_control(rows, seed=3)
    assert (tiny.n_paired, tiny.t_stat, tiny.bootstrap_p_value) == (2, 0.0, None)
    assert evaluate_placebo_control(rows, kind="time_shift", seed=3).n_paired == 0
    flat = [make_obs("VAR_1", DAY, 100.0, i, neighbor=0.0) for i in range(6)]
    assert evaluate_placebo_control(flat, seed=3).t_stat == 0.0
    with pytest.raises(ValueError, match="kind"):
        evaluate_placebo_control(rows, kind="bogus", seed=3)  # type: ignore[arg-type]
    assert aggregate_greek_pnl(rows) is None and summarize_latency_decay([], (1,)) == {1: None}
