"""Core typed research governance, pre-registration, and validation contracts.

All models are frozen Pydantic v2 contracts (`extra="forbid"`) designed to make
illegal research states unrepresentable at validation time.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from enum import StrEnum
from itertools import pairwise
from typing import Annotated, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

FloatArray = NDArray[np.float64]
_Sha256Hex = Annotated[str, Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")]


def require_aware_utc(dt: datetime) -> datetime:
    """Reject naive datetimes and normalize timezone-aware datetimes to UTC."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Naive datetime is forbidden; all timestamps must be timezone-aware UTC.")
    return dt.astimezone(UTC)


UtcDatetime = Annotated[datetime, AfterValidator(require_aware_utc)]


class ImmutableContract(BaseModel):
    """Base class for all frozen, strict validation contracts."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=False)


class BiTemporalRecord(ImmutableContract):
    """Base contract enforcing event time (`valid_time_utc`) and knowledge time (`known_time_utc`)."""

    valid_time_utc: UtcDatetime = Field(
        description="When the underlying market or world event occurred (UTC)."
    )
    known_time_utc: UtcDatetime = Field(
        description="When the pipeline ingested and could first know this record (UTC)."
    )

    def is_knowable_at(self, as_of_utc: datetime) -> bool:
        """Return True iff this record was known at or before `as_of_utc`."""
        check_ts = require_aware_utc(as_of_utc)
        return self.known_time_utc <= check_ts


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class AuditDecision(StrEnum):
    BLOCKED = "BLOCKED"
    NEEDS_REVISION = "NEEDS_REVISION"
    AUDIT_PASSED_FOR_INCUBATION = "AUDIT_PASSED_FOR_INCUBATION"


class HypothesisCardV1(ImmutableContract):
    """Plain-English economic hypothesis logged BEFORE any pre-registration or backtest."""

    campaign_id: str = Field(min_length=3, description="Unique campaign ID, e.g. 'MOM-2026-001'.")
    title: str = Field(min_length=5)
    target_sleeve: str = Field(
        min_length=1,
        description="Free-form strategy book, sleeve, or portfolio name.",
    )
    economic_mechanism: str = Field(
        min_length=20,
        description="One to three sentences explaining why the edge should exist.",
    )
    counterparty_and_friction: str = Field(
        min_length=15,
        description="Who is on the other side, and why competition does not arbitrage it away.",
    )
    kill_criteria: tuple[str, ...] = Field(
        min_length=2,
        description="Pre-declared falsifiable conditions that immediately kill this hypothesis.",
    )
    required_datasets: tuple[str, ...] = Field(min_length=1)
    author_agent: str = Field(min_length=2)
    created_at_utc: UtcDatetime

    @field_validator("target_sleeve")
    @classmethod
    def _non_blank_sleeve(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("target_sleeve must be a non-blank string.")
        return value


class PreregManifestV1(ImmutableContract):
    """Hash-locked pre-registration spec frozen BEFORE running validation or holdout."""

    campaign_id: str = Field(min_length=3)
    manifest_version: str = Field(min_length=2)
    created_at_utc: UtcDatetime
    universe_spec: str = Field(min_length=5)
    train_start: date
    train_end: date
    valid_start: date
    valid_end: date
    holdout_start: date
    holdout_end: date
    uses_tradable_bid_ask: Literal[True] = Field(
        default=True,
        description="Mid-price-only net P&L is unrepresentable in pre-registered tests.",
    )
    includes_per_leg_fees: Literal[True] = True
    latency_stress_seconds: tuple[int, ...] = Field(default=(1, 5, 60), min_length=1)
    entry_rule_spec: str = Field(min_length=10)
    exit_rule_spec: str = Field(min_length=10)
    pass_bar_spec: str = Field(min_length=10)

    @model_validator(mode="after")
    def _validate_chronological_splits(self) -> PreregManifestV1:
        if not (
            self.train_start
            < self.train_end
            < self.valid_start
            < self.valid_end
            < self.holdout_start
            < self.holdout_end
        ):
            raise ValueError("Splits must be strictly chronological with no overlapping dates.")
        return self

    def compute_sha256(self) -> str:
        """Canonical deterministic SHA-256 hash of the pre-registration manifest."""
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TrialRecordV1(ImmutableContract):
    """Append-only entry in the global Experiment & Negative Space Ledger."""

    trial_id: str = Field(min_length=3)
    campaign_id: str = Field(min_length=3)
    prereg_sha256: _Sha256Hex
    git_commit: str = Field(min_length=7)
    split_evaluated: Literal["TRAIN", "VALID", "HOLDOUT_ONE_SHOT"]
    net_expectancy_bps: float
    net_sharpe: float
    max_drawdown_pct: float = Field(le=0.0, description="Negative fraction, e.g. -0.147.")
    trade_count: int = Field(ge=0)
    passed_prereg_bar: bool
    disposition: Literal["ACTIVE_CANDIDATE", "KILLED_NEGATIVE_SPACE", "PROMOTED_TO_PAPER"]
    notes: str = ""
    recorded_at_utc: UtcDatetime


class ValidationMetricsV1(ImmutableContract):
    """Standardized 10-point validation pack metrics."""

    campaign_id: str = Field(min_length=3)
    global_n_trials: int = Field(ge=1)
    cpcv_median_sharpe: float
    cpcv_p05_sharpe: float
    deflated_sharpe_prob: float = Field(ge=0.0, le=1.0)
    cscv_pbo: float = Field(ge=0.0, le=1.0, description="Probability of Backtest Overfitting.")
    parameter_plateau_pass_rate: float = Field(ge=0.0, le=1.0)
    cost_breakeven_multiple: float = Field(
        ge=0.0, description="Multiple of modeled costs at which net expectancy hits zero."
    )
    placebo_outperformance_tstat: float
    bootstrap_95pct_max_dd_1y: float = Field(le=0.0)


class AuditReportV1(ImmutableContract):
    """Independent skeptic audit enforcing author/auditor separation."""

    audit_id: str = Field(min_length=3)
    campaign_id: str = Field(min_length=3)
    author_model_family: str = Field(min_length=2)
    auditor_model_family: str = Field(min_length=2)
    decision: AuditDecision
    lookahead_checks_passed: bool
    timezone_parity_passed: bool
    bid_ask_cost_checks_passed: bool
    validation_metrics: ValidationMetricsV1
    blocking_findings: tuple[str, ...] = Field(default_factory=tuple)
    audited_at_utc: UtcDatetime

    @model_validator(mode="after")
    def _enforce_cross_model_and_blocking_invariants(self) -> AuditReportV1:
        if self.author_model_family.strip().lower() == self.auditor_model_family.strip().lower():
            raise ValueError(
                "auditor_model_family MUST differ from author_model_family."
            )
        if self.decision == AuditDecision.AUDIT_PASSED_FOR_INCUBATION:
            if not (
                self.lookahead_checks_passed
                and self.timezone_parity_passed
                and self.bid_ask_cost_checks_passed
            ):
                raise ValueError(
                    "Cannot pass audit while lookahead, timezone, or bid/ask checks failed."
                )
            if self.blocking_findings:
                raise ValueError("Cannot pass audit while blocking_findings is non-empty.")
        if self.decision == AuditDecision.BLOCKED and not self.blocking_findings:
            raise ValueError("BLOCKED audit must list at least one blocking finding.")
        return self


class ManifestAmendmentV1(ImmutableContract):
    """One logged change to a frozen pre-registration: prior hash -> new hash, with the reason."""

    amended_at_utc: UtcDatetime
    reason: str = Field(min_length=5)
    prior_prereg_sha256: _Sha256Hex
    new_prereg_sha256: _Sha256Hex


class RunManifestV1(ImmutableContract):
    """Provenance of one study run: amendments chain in time to prereg_sha256; exploratory never PASSes."""

    schema_version: Literal[1] = 1
    study: str = Field(min_length=2)
    run_id: str = Field(min_length=3)
    variant: str = Field(min_length=1)
    timestamp_utc: UtcDatetime
    git_sha: str = Field(min_length=7, pattern=r"^[0-9a-f]{7,64}$")
    git_dirty: bool
    prereg_sha256: _Sha256Hex
    config_sha256: _Sha256Hex
    amendments: tuple[ManifestAmendmentV1, ...] = ()
    python_version: str = Field(min_length=3)
    seed: int = Field(ge=0)
    calendar: str = Field(min_length=2)
    data_start: date
    data_end: date
    split: Literal["train", "valid", "holdout", "full"]
    cost_tier: Literal["mid", "real", "stress"]
    command: str = Field(min_length=1)
    verdict: Literal["PASS", "KILL", "INCONCLUSIVE", "DATA_BLOCKED"]
    status_exploratory: bool = False

    @model_validator(mode="after")
    def _provenance_invariants(self) -> RunManifestV1:
        if self.data_start > self.data_end:
            raise ValueError("data_start must be <= data_end.")
        if self.status_exploratory and self.verdict == "PASS":
            raise ValueError("An exploratory run cannot carry a PASS verdict.")
        if any(
            b.prior_prereg_sha256 != a.new_prereg_sha256 or b.amended_at_utc < a.amended_at_utc
            for a, b in pairwise(self.amendments)
        ):
            raise ValueError("Amendments must chain in time order (prior hash = previous new hash).")
        last = self.amendments[-1] if self.amendments else None
        if last is not None and (
            last.new_prereg_sha256 != self.prereg_sha256 or last.amended_at_utc > self.timestamp_utc
        ):
            raise ValueError("The last amendment must produce prereg_sha256 and predate the run.")
        return self


class StudySummaryV1(ImmutableContract):
    """Headline result of one study variant as of a date; the sample never extends past that date."""

    study: str = Field(min_length=2)
    variant: str = Field(min_length=1)
    as_of_date: date
    sample_start: date
    sample_end: date
    cost_tier: Literal["mid", "real", "stress"]
    sharpe: float = Field(allow_inf_nan=False)
    max_drawdown: float = Field(le=0.0, allow_inf_nan=False)
    t_stat: float = Field(allow_inf_nan=False)
    dsr: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)
    n_trades: int = Field(ge=0)
    verdict: Literal["PASS", "KILL", "INCONCLUSIVE", "DATA_BLOCKED"]
    report_relpath: str = Field(min_length=1)

    @model_validator(mode="after")
    def _window_and_relative_path(self) -> StudySummaryV1:
        if not self.sample_start <= self.sample_end <= self.as_of_date:
            raise ValueError("Need sample_start <= sample_end <= as_of_date (no sample after the as-of date).")
        parts = self.report_relpath.replace("\\", "/").split("/")
        if parts[0] == "" or ":" in parts[0] or ".." in parts:
            raise ValueError("report_relpath must be repository-relative (no root, drive letter or '..').")
        return self
