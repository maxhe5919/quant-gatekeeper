"""Typed, strategy-agnostic inputs and outputs of a generic research campaign."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import ConfigDict, Field, field_validator, model_validator

from quant_gatekeeper.contracts import (
    AuditReportV1,
    ImmutableContract,
    RunManifestV1,
    StudySummaryV1,
    TrialRecordV1,
    UtcDatetime,
    ValidationMetricsV1,
)
from quant_gatekeeper.metrics import PerformanceSummary, TradeSummary
from quant_gatekeeper.statistics import CostLadder

GREEK_IDENTITY_TOLERANCE = 1e-6
BPS_PER_UNIT = 10_000.0


class GreekPnlBreakdown(ImmutableContract):
    """Additive P&L attribution: delta + gamma + vega + theta + residual == total (within 1e-6)."""

    model_config = ConfigDict(allow_inf_nan=False)
    delta_pnl: float
    gamma_pnl: float
    vega_pnl: float
    theta_pnl: float
    residual_pnl: float
    total_pnl: float

    @model_validator(mode="after")
    def _additive_identity(self) -> GreekPnlBreakdown:
        legs = self.delta_pnl + self.gamma_pnl + self.vega_pnl + self.theta_pnl + self.residual_pnl
        if abs(legs - self.total_pnl) > GREEK_IDENTITY_TOLERANCE:
            raise ValueError(f"Greek legs sum to {legs!r}, not total_pnl {self.total_pnl!r}.")
        return self


class CampaignObservation(ImmutableContract):
    """One pre-computed or simulated candidate trade/event of a strategy variant.

    `gross_pnl` and `cost_paid` share the same currency as `risk_unit` (capital at risk); all
    bps fields (markouts, latency, placebo controls) are net bps of `risk_unit`.
    """

    model_config = ConfigDict(allow_inf_nan=False)
    obs_id: str = Field(min_length=1)
    session_date: date
    decision_time_utc: UtcDatetime
    variant_id: str = Field(min_length=1)
    gross_pnl: float
    cost_paid: float = Field(ge=0.0)
    risk_unit: float = Field(gt=0.0)
    markouts_bps: dict[str, float] = Field(default_factory=dict)
    latency_net_bps: dict[int, float] = Field(default_factory=dict)
    placebo_time_shift_bps: float | None = None
    placebo_neighbor_bps: float | None = None
    greek_pnl: GreekPnlBreakdown | None = None

    @field_validator("latency_net_bps")
    @classmethod
    def _positive_delays(cls, value: dict[int, float]) -> dict[int, float]:
        if any(delay <= 0 for delay in value):
            raise ValueError("latency_net_bps keys are delays in whole seconds and must be > 0.")
        return value

    @property
    def net_pnl(self) -> float:
        """Tradable P&L after modeled costs."""
        return self.gross_pnl - self.cost_paid

    @property
    def net_bps_of_risk(self) -> float:
        """Net P&L in basis points of the capital at risk."""
        return self.net_pnl / self.risk_unit * BPS_PER_UNIT


class CampaignPassBars(ImmutableContract):
    """Pre-declared pass bars and evaluation settings; strict defaults, never relaxed silently."""

    model_config = ConfigDict(allow_inf_nan=False)
    min_valid_expectancy_bps: float = 10.0
    min_placebo_tstat: float = 1.5
    min_cost_breakeven_multiple: float = Field(default=1.5, ge=0.0)
    min_dsr: float = Field(default=0.70, ge=0.0, le=1.0)
    max_pbo: float = Field(default=0.25, ge=0.0, le=1.0)
    min_plateau_pass_rate: float = Field(default=0.50, ge=0.0, le=1.0)
    min_valid_trades: int = Field(default=5, ge=1)
    calendar: str = Field(default="XNYS", min_length=2)
    risk_fraction_per_trade: float = Field(default=0.02, gt=0.0, le=1.0)
    bootstrap_seed: int = Field(default=20261205, ge=0)
    cpcv_groups: int = Field(default=6, ge=2)
    cpcv_test_groups: int = Field(default=2, ge=1)
    cpcv_purge: int = Field(default=5, ge=0)
    cpcv_embargo: int = Field(default=5, ge=0)
    cscv_splits: int = Field(default=8, ge=2)

    @model_validator(mode="after")
    def _coherent_splits(self) -> CampaignPassBars:
        if self.cpcv_test_groups >= self.cpcv_groups:
            raise ValueError("cpcv_test_groups must be < cpcv_groups.")
        if self.cscv_splits % 2:
            raise ValueError("cscv_splits must be even.")
        return self


class PlaceboReport(ImmutableContract):
    """Treatment (net bps of risk) vs its matched placebo control, paired per observation."""

    model_config = ConfigDict(allow_inf_nan=False)
    kind: Literal["neighbor", "time_shift"]
    n_paired: int = Field(ge=0)
    treatment_mean_bps: float
    control_mean_bps: float
    excess_mean_bps: float
    t_stat: float
    bootstrap_p_value: float | None = Field(default=None, ge=0.0, le=1.0)


class CampaignReport(ImmutableContract):
    """Everything one campaign run produced: locked research artifacts plus diagnostics."""

    model_config = ConfigDict(allow_inf_nan=False)
    campaign_id: str = Field(min_length=3)
    run_tag: str = Field(min_length=1)
    prereg_sha256: str = Field(min_length=64, max_length=64)
    ledger_chain_valid: bool
    global_n_trials: int = Field(ge=1)
    holdout_evaluated: bool
    holdout_passed: bool | None
    train_summary: PerformanceSummary
    valid_summary: PerformanceSummary
    valid_trade_summary: TradeSummary
    holdout_summary: PerformanceSummary | None
    impulse_markouts: dict[str, float | None]
    latency_decay: dict[int, float | None]
    neighbor_placebo: PlaceboReport
    time_shift_placebo: PlaceboReport
    greek_pnl: GreekPnlBreakdown | None
    cost_ladder: CostLadder
    lookahead_findings: tuple[str, ...]
    trials: tuple[TrialRecordV1, ...]
    validation_metrics: ValidationMetricsV1
    audit_report: AuditReportV1
    run_manifest: RunManifestV1
    study_summary: StudySummaryV1
