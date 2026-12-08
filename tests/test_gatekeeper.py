"""Gatekeeper unit tests: ledger invariants, overfit statistics, static/runtime causality checks."""

from __future__ import annotations

import sqlite3
from datetime import UTC, date, datetime, timedelta
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from quant_gatekeeper import (
    BiTemporalRecord,
    CausalityFinding,
    CostLadder,
    CpcvSplit,
    ExperimentLedger,
    HoldoutLockError,
    HypothesisCardV1,
    LedgerReceipt,
    LedgerViolationError,
    PlateauResult,
    PreregManifestV1,
    Side,
    SimulatedFill,
    TrialRecordV1,
    ValidationMetricsV1,
    block_bootstrap_max_drawdown,
    check_inputs_knowable,
    check_simulated_fills,
    cost_sensitivity_ladder,
    cpcv_path_sharpes,
    cpcv_splits,
    cscv_pbo,
    deflated_sharpe_ratio,
    parameter_plateau,
    scan_source_for_lookahead,
)

CAMPAIGN_ID = "STRAT-2026-001"
CARD = HypothesisCardV1(
    campaign_id=CAMPAIGN_ID,
    title="Synthetic dislocation study",
    target_sleeve="us-index-swing",
    economic_mechanism="Temporary liquidity imbalances create short-horizon mean reversion after execution shocks.",
    counterparty_and_friction="Forced end-of-day rebalancing faces finite market-maker inventory capacity.",
    kill_criteria=("Net expectancy <= 0 bps after costs.", "Placebo excess t-stat below 1.5."),
    required_datasets=("synthetic_bars",),
    author_agent="researcher-a",
    created_at_utc=datetime(2026, 12, 1, tzinfo=UTC),
)
MANIFEST = PreregManifestV1(
    campaign_id=CAMPAIGN_ID,
    manifest_version="v1.0",
    created_at_utc=datetime(2026, 12, 5, tzinfo=UTC),
    universe_spec="Synthetic multi-asset benchmark",
    train_start=date(2023, 1, 3),
    train_end=date(2024, 12, 31),
    valid_start=date(2025, 1, 2),
    valid_end=date(2025, 12, 31),
    holdout_start=date(2026, 1, 2),
    holdout_end=date(2026, 6, 30),
    entry_rule_spec="Enter when standardized signal exceeds threshold.",
    exit_rule_spec="Exit at fixed holding horizon or stop.",
    pass_bar_spec="DSR >= 0.70, PBO <= 0.25, cost breakeven >= 1.5x.",
)


class _SampleFiling(BiTemporalRecord):
    accession: str
    revenue_usd: float


def _trial(
    trial_id: str,
    split: str,
    *,
    manifest: PreregManifestV1 = MANIFEST,
    **overrides: Any,
) -> TrialRecordV1:
    fields: dict[str, Any] = {
        "trial_id": trial_id,
        "campaign_id": manifest.campaign_id,
        "prereg_sha256": manifest.compute_sha256(),
        "git_commit": "abc1234",
        "split_evaluated": split,
        "net_expectancy_bps": 12.0,
        "net_sharpe": 1.2,
        "max_drawdown_pct": -0.08,
        "trade_count": 120,
        "passed_prereg_bar": True,
        "disposition": "ACTIVE_CANDIDATE",
        "recorded_at_utc": "2026-12-06T00:00:00Z",
    }
    return TrialRecordV1.model_validate(fields | overrides)


def _ledger(path: str = ":memory:") -> ExperimentLedger:
    ledger = ExperimentLedger(path)
    ledger.register_hypothesis(CARD)
    ledger.register_prereg(MANIFEST, MANIFEST.compute_sha256())
    return ledger


def test_ledger_blocks_second_holdout_and_counts_trials_monotonically() -> None:
    with ExperimentLedger() as ledger:
        ledger.register_hypothesis(CARD)
        receipt: LedgerReceipt = ledger.register_prereg(MANIFEST, MANIFEST.compute_sha256())
        assert receipt.seq == 2
        counts = [ledger.n_trials()]
        for i, split in enumerate(["TRAIN", "TRAIN", "VALID", "HOLDOUT_ONE_SHOT"]):
            ledger.record_trial(_trial(f"TRIAL_{i}", split))
            counts.append(ledger.n_trials())
        assert counts == [0, 1, 2, 3, 4]
        with pytest.raises(HoldoutLockError):
            ledger.record_trial(_trial("TRIAL_PEEK", "HOLDOUT_ONE_SHOT"))
        re_versioned = MANIFEST.model_copy(update={"manifest_version": "v1.1"})
        ledger.register_prereg(re_versioned, re_versioned.compute_sha256())
        with pytest.raises(HoldoutLockError):  # a new manifest cannot buy a second look
            ledger.record_trial(_trial("TRIAL_PEEK_2", "HOLDOUT_ONE_SHOT", manifest=re_versioned))
        assert ledger.n_trials(CAMPAIGN_ID) == 4 and ledger.verify_chain()


def test_ledger_enforces_hypothesis_first_and_hash_integrity() -> None:
    with ExperimentLedger() as empty:
        with pytest.raises(LedgerViolationError, match="Hypothesis Before Code"):
            empty.register_prereg(MANIFEST, MANIFEST.compute_sha256())
        empty.register_hypothesis(CARD)
        with pytest.raises(LedgerViolationError, match="edited after hashing"):
            empty.register_prereg(MANIFEST, "0" * 64)
        with pytest.raises(LedgerViolationError, match="already has a registered hypothesis"):
            empty.register_hypothesis(CARD)
        earlier = MANIFEST.model_copy(update={"created_at_utc": datetime(2026, 11, 1, tzinfo=UTC)})
        with pytest.raises(LedgerViolationError, match="predate its hypothesis"):
            empty.register_prereg(earlier, earlier.compute_sha256())
        with pytest.raises(LedgerViolationError, match="unregistered pre-registration"):
            empty.record_trial(_trial("T_1", "TRAIN"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"split_evaluated": "VALID", "disposition": "PROMOTED_TO_PAPER"}, "PROMOTED_TO_PAPER"),
        ({"split_evaluated": "VALID", "passed_prereg_bar": False}, "KILLED_NEGATIVE_SPACE"),
        ({"recorded_at_utc": "2026-12-04T00:00:00Z"}, "predate its pre-registration"),
    ],
)
def test_ledger_rejects_illegal_trials(overrides: dict[str, Any], message: str) -> None:
    patch = dict(overrides)
    split = str(patch.pop("split_evaluated", "TRAIN"))
    with _ledger() as ledger, pytest.raises(LedgerViolationError, match=message):
        ledger.record_trial(_trial("T_BAD", split, **patch))


def test_negative_space_is_permanent_and_tampering_is_detected(tmp_path: Path) -> None:
    db_path = str(tmp_path / "ledger.sqlite")
    with _ledger(db_path) as ledger:
        ledger.record_trial(_trial("T_KILL", "VALID", passed_prereg_bar=False, disposition="KILLED_NEGATIVE_SPACE"))
        with pytest.raises(LedgerViolationError, match="already in the ledger"):
            ledger.record_trial(_trial("T_KILL", "TRAIN"))
        assert [t.trial_id for t in ledger.negative_space(CAMPAIGN_ID)] == ["T_KILL"]
        assert ledger.n_trials() == 1
        assert ledger.verify_chain()
    raw = sqlite3.connect(db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            raw.execute("DELETE FROM ledger_entries")
        raw.execute("DROP TRIGGER ledger_no_update")
        raw.execute("UPDATE ledger_entries SET disposition = 'ACTIVE_CANDIDATE' WHERE seq = 3")
        raw.commit()
    finally:
        raw.close()
    with ExperimentLedger(db_path) as reopened:
        assert reopened.verify_chain() is False


def test_dsr_strictly_decreases_as_n_trials_grows() -> None:
    returns = np.random.default_rng(7).normal(0.0008, 0.01, 756)
    trial_var = 2.0 / 755
    ns = (1, 2, 5, 10, 50, 100, 1000)
    dsr = [deflated_sharpe_ratio(returns, n, trials_sharpe_variance=trial_var) for n in ns]
    assert all(a > b for a, b in zip(dsr, dsr[1:], strict=False))
    assert 0.0 < dsr[-1] < dsr[0] < 1.0
    with pytest.raises(ValueError, match="cross-trial"):
        deflated_sharpe_ratio(returns, 10)
    two_point = [1.2996598285221186, 1.2996598285221186, 2.2996598285221186]
    with pytest.raises(ValueError, match="two-point"):
        deflated_sharpe_ratio(two_point, 1)


def test_cpcv_splits_purge_and_embargo_around_every_test_group() -> None:
    splits = cpcv_splits(60, 6, 2, purge=2, embargo=3)
    assert len(splits) == comb(6, 2)
    split: CpcvSplit = next(s for s in splits if s.test_groups == (1, 3))
    train = set(split.train_idx.tolist())
    assert train.isdisjoint(range(8, 23)) and train.isdisjoint(range(28, 43))
    assert {7, 23, 27, 43} <= train


def test_cpcv_paths_reward_true_drift_and_validate_shapes() -> None:
    returns = np.random.default_rng(3).normal(0.001, 0.01, 600)
    sharpes = cpcv_path_sharpes(600, 6, 2, lambda _train, test: returns[test], purge=5, embargo=5)
    assert sharpes.shape == (comb(5, 1),)
    assert float(np.median(sharpes)) > 0.5
    with pytest.raises(ValueError, match="one OOS return per test index"):
        cpcv_path_sharpes(600, 6, 2, lambda _train, _test: np.zeros(3))


def test_cscv_pbo_separates_noise_from_genuine_skill() -> None:
    rng = np.random.default_rng(11)
    noise = rng.normal(0.0, 0.01, (800, 20))
    assert 0.3 < cscv_pbo(noise, n_splits=8) < 0.7
    skilled = noise.copy()
    skilled[:, 0] += 0.004
    assert cscv_pbo(skilled, n_splits=8) < 0.05


def test_parameter_plateau_and_cost_ladder() -> None:
    base = {"entry_z": 2.5, "exit_decay": 0.25}
    smooth: PlateauResult = parameter_plateau(base, lambda p: 1.0 - 0.01 * p["entry_z"], 0.5)
    assert (smooth.pass_rate, smooth.n_neighbors) == (1.0, 8)
    spiky = parameter_plateau(base, lambda p: 1.0 if p == base else 0.0, 0.5)
    assert spiky.pass_rate == 0.0 and "entry_z-50%" in spiky.failed_neighbors
    with pytest.raises(ValueError, match="do not clear the pass bar"):
        parameter_plateau(base, lambda _p: 0.0, 0.5)
    ladder: CostLadder = cost_sensitivity_ladder([10.0, 14.0], [4.0, 4.0])
    assert ladder.net_expectancy_bps == {0.5: 10.0, 1.0: 8.0, 2.0: 4.0, 3.0: 0.0}
    assert ladder.breakeven_multiple == pytest.approx(3.0)
    with pytest.raises(ValueError, match="positive mean"):
        cost_sensitivity_ladder([10.0], [0.0])
    with pytest.raises(ValueError, match="equal length"):
        cost_sensitivity_ladder([10.0, 14.0, -30.0], [4.0])
    with pytest.raises(ValueError, match="zero-valued"):
        parameter_plateau({"entry_z": 2.5, "offset": 0.0}, lambda _p: 1.0, 0.5)
    with pytest.raises(ValueError, match="Need >= 1 parameter"):
        parameter_plateau({}, lambda _p: 1.0, 0.5)


def test_bootstrap_drawdown_is_seeded_and_scales_with_horizon() -> None:
    returns = np.random.default_rng(5).normal(0.0003, 0.012, 500)
    dd_1y = block_bootstrap_max_drawdown(returns, horizon_days=252)
    assert dd_1y == block_bootstrap_max_drawdown(returns, horizon_days=252)
    assert block_bootstrap_max_drawdown(returns, horizon_days=756) < dd_1y < 0.0
    assert block_bootstrap_max_drawdown(np.full(100, 0.001)) == 0.0


def test_validation_pack_metrics_fit_contract() -> None:
    series = np.random.default_rng(20261205).normal(0.0006, 0.009, 252)
    sharpes = cpcv_path_sharpes(series.size, 6, 2, lambda _train, test: series[test], purge=2, embargo=2)
    trials = np.column_stack([series, np.roll(series, 7), -series])
    trial_var = float(np.var(trials.mean(axis=0) / trials.std(axis=0, ddof=1), ddof=1))
    metrics = ValidationMetricsV1(
        campaign_id=CAMPAIGN_ID,
        global_n_trials=12,
        cpcv_median_sharpe=float(np.median(sharpes)),
        cpcv_p05_sharpe=float(np.percentile(sharpes, 5)),
        deflated_sharpe_prob=deflated_sharpe_ratio(series, 12, trials_sharpe_variance=trial_var),
        cscv_pbo=cscv_pbo(trials, n_splits=8),
        parameter_plateau_pass_rate=1.0,
        cost_breakeven_multiple=2.4,
        placebo_outperformance_tstat=2.1,
        bootstrap_95pct_max_dd_1y=block_bootstrap_max_drawdown(series),
    )
    assert 0.0 <= metrics.deflated_sharpe_prob <= 1.0 and metrics.bootstrap_95pct_max_dd_1y < 0.0


PLANTED_LOOKAHEAD = """
import pandas as pd
def signal(bars: pd.DataFrame) -> pd.Series:
    return bars["close"].pct_change().shift(-1)
"""


def test_causality_checker_catches_planted_shift_minus_one() -> None:
    findings = scan_source_for_lookahead(PLANTED_LOOKAHEAD, "planted.py")
    assert len(findings) == 1
    finding: CausalityFinding = findings[0]
    assert (finding.rule, finding.location) == ("NEGATIVE_SHIFT_LOOKAHEAD", "planted.py:4")
    assert scan_source_for_lookahead(PLANTED_LOOKAHEAD.replace("shift(-1)", "shift(1)")) == ()


def _fill(**overrides: Any) -> SimulatedFill:
    t = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)
    fields: dict[str, Any] = {
        "decision_time_utc": t + timedelta(seconds=1),
        "signal_bar_close_utc": t,
        "fill_time_utc": t + timedelta(seconds=6),
        "side": Side.BUY,
        "fill_price": 2.50,
        "bid_at_fill": 2.30,
        "ask_at_fill": 2.50,
    }
    return SimulatedFill(**(fields | overrides))


def test_runtime_fill_audit_flags_each_lookahead_pattern() -> None:
    t = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)
    assert check_simulated_fills([_fill()]) == ()
    rules = {
        f.rule
        for f in check_simulated_fills([
            _fill(fill_time_utc=t),
            _fill(fill_price=2.40),
            _fill(decision_time_utc=t - timedelta(seconds=30), fill_time_utc=t - timedelta(seconds=40)),
            _fill(fill_time_utc=datetime(2026, 6, 15, 14, 0, 6)),
        ])
    }
    assert rules == {
        "SAME_BAR_CLOSE_FILL",
        "NON_TRADABLE_FILL_PRICE",
        "FILL_BEFORE_DECISION",
        "DECISION_BEFORE_BAR_CLOSE",
        "NAIVE_TIMESTAMP",
    }


def test_static_scan_flags_naive_clocks_and_mid_only_pnl() -> None:
    source = "a = datetime.utcnow()\nb = datetime(2026, 1, 2)\npnl = (exit_mid - entry_mid) * qty\n"
    assert [f.rule for f in scan_source_for_lookahead(source)] == [
        "NAIVE_TIMESTAMP",
        "NAIVE_TIMESTAMP",
        "MID_PRICE_PNL",
    ]
    clean = "a = datetime.now(UTC)\npnl = (exit_bid - entry_ask) * qty\nx = np.roll(y, 1)\n"
    assert scan_source_for_lookahead(clean) == ()


def test_restated_filing_is_not_knowable_at_query_time() -> None:
    original = _SampleFiling(
        valid_time_utc=datetime(2025, 3, 31, tzinfo=UTC),
        known_time_utc=datetime(2025, 5, 1, 20, 30, tzinfo=UTC),
        accession="0001-25-000010",
        revenue_usd=100_000_000.0,
    )
    restated = _SampleFiling(
        valid_time_utc=datetime(2025, 3, 31, tzinfo=UTC),
        known_time_utc=datetime(2025, 8, 12, 13, 0, tzinfo=UTC),
        accession="0001-25-000099",
        revenue_usd=94_500_000.0,
    )
    query = datetime(2025, 6, 1, 14, 0, tzinfo=UTC)
    findings = check_inputs_knowable([original, restated], query)
    assert [(f.location, f.rule) for f in findings] == [("record[1]", "INPUT_KNOWN_AFTER_DECISION")]
