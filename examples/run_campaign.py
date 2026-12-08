"""Run an offline end-to-end synthetic validation campaign.

No market data or credentials required. Demonstrates:
1. Logging a hypothesis and hash-locked pre-registration manifest.
2. Evaluating TRAIN + VALID while keeping the holdout sealed.
3. Catching a planted `shift(-1)` lookahead bug automatically.
4. Unlocking the one-shot holdout once and blocking a second peek.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, time

import numpy as np

from quant_gatekeeper import (
    CampaignObservation,
    ExperimentLedger,
    HoldoutLockError,
    HypothesisCardV1,
    PreregManifestV1,
    format_campaign_pack,
    reindex_to_calendar,
    run_generic_campaign,
    scan_source_for_lookahead,
)

HORIZONS = ("1m", "5m", "15m", "60m", "close")


def _sessions(start: date, end: date, calendar: str = "XNYS") -> tuple[date, ...]:
    return reindex_to_calendar({}, calendar=calendar, start_date=start, end_date=end)[0]


def _make_obs(
    variant: str,
    day: date,
    net_bps: float,
    idx: int,
    *,
    cost_bps: float = 40.0,
    neighbor: float | None = None,
    shift: float | None = None,
) -> CampaignObservation:
    return CampaignObservation(
        obs_id=f"{variant}-{idx}",
        session_date=day,
        decision_time_utc=datetime.combine(day, time(15, 0), UTC),  # 10:00 ET in winter / 11:00 in summer
        variant_id=variant,
        gross_pnl=(net_bps + cost_bps) / 100.0,
        cost_paid=cost_bps / 100.0,
        risk_unit=100.0,
        placebo_neighbor_bps=neighbor,
        placebo_time_shift_bps=shift,
        markouts_bps={h: net_bps * w for h, w in zip(HORIZONS, (0.2, 0.4, 0.7, 0.9, 1.0), strict=True)},
        latency_net_bps={1: net_bps, 5: net_bps * 0.8, 15: net_bps * 0.6, 60: net_bps * 0.3},
    )


def _synthetic_observations(manifest: PreregManifestV1, *, include_holdout: bool) -> dict[str, list[CampaignObservation]]:
    rng = np.random.default_rng(7)
    train_days = _sessions(manifest.train_start, manifest.train_end)
    data = {
        f"var_{k + 1}": [
            _make_obs(f"var_{k + 1}", day, float(mean + 1000.0 * rng.standard_normal()), i)
            for i, day in enumerate(train_days)
        ]
        for k, mean in enumerate((400.0, 250.0, 100.0, -50.0))
    }

    for start, end, offset, enabled in (
        (manifest.valid_start, manifest.valid_end, 10_000, True),
        (manifest.holdout_start, manifest.holdout_end, 20_000, include_holdout),
    ):
        if not enabled:
            continue
        for i, day in enumerate(_sessions(start, end)):
            net = float(400.0 + 1000.0 * rng.standard_normal())
            neighbor = float(net - 300.0 + 300.0 * rng.standard_normal())
            shift = float(300.0 * rng.standard_normal())
            data["var_1"].append(_make_obs("var_1", day, net, offset + i, neighbor=neighbor, shift=shift))
    return data


def main() -> None:
    hypothesis = HypothesisCardV1(
        campaign_id="DEMO-2026-001",
        title="Synthetic mean-reversion example",
        target_sleeve="us-equities-demo",
        economic_mechanism="Transient liquidity pressure pushes price away from fair value and reverts intraday.",
        counterparty_and_friction="Time-constrained flows absorb finite market-maker inventory capacity.",
        kill_criteria=(
            "Net expectancy below 10 bps after spread and fees.",
            "No statistically significant excess over matched placebo controls.",
        ),
        required_datasets=("synthetic_nbbo",),
        author_agent="demo-researcher",
        created_at_utc=datetime(2026, 1, 1, tzinfo=UTC),
    )
    manifest = PreregManifestV1(
        campaign_id="DEMO-2026-001",
        manifest_version="v1.0",
        created_at_utc=datetime(2026, 1, 2, tzinfo=UTC),
        universe_spec="Synthetic US large-cap basket",
        train_start=date(2024, 1, 2),
        train_end=date(2024, 12, 31),
        valid_start=date(2025, 1, 2),
        valid_end=date(2025, 6, 30),
        holdout_start=date(2025, 7, 1),
        holdout_end=date(2025, 12, 31),
        entry_rule_spec="Enter when synthetic dislocation exceeds 2.0 sigma.",
        exit_rule_spec="Exit after fixed horizon or stop threshold.",
        pass_bar_spec="Default CampaignPassBars thresholds.",
    )
    now = datetime(2026, 12, 6, tzinfo=UTC)

    with ExperimentLedger(":memory:") as ledger:
        # 1. Validation pass (holdout remains sealed)
        valid_report = run_generic_campaign(
            hypothesis=hypothesis,
            manifest=manifest,
            observations_by_variant=_synthetic_observations(manifest, include_holdout=False),
            base_variant_id="var_1",
            ledger=ledger,
            git_commit="abc1234",
            recorded_at_utc=now,
            base_params={"entry_z": 2.0, "stop_mult": 1.5},
            plateau_eval=lambda _params: 50.0,
            author_model_family="human-researcher",
            auditor_model_family="quant-gatekeeper",
        )
        print(format_campaign_pack(valid_report))

        # 2. Catch a planted lookahead bug via AST scan
        planted = 'fwd_ret = df["close"].pct_change().shift(-1)\n'
        findings = scan_source_for_lookahead(planted, "signal.py")
        print(f"Lookahead scan findings: {[(f.location, f.rule) for f in findings]}")

        # 3. One-shot holdout unlock
        holdout_report = run_generic_campaign(
            hypothesis=hypothesis,
            manifest=manifest,
            observations_by_variant=_synthetic_observations(manifest, include_holdout=True),
            base_variant_id="var_1",
            ledger=ledger,
            git_commit="abc1234",
            recorded_at_utc=now,
            base_params={"entry_z": 2.0, "stop_mult": 1.5},
            plateau_eval=lambda _params: 50.0,
            unlock_holdout=True,
        )
        print(
            f"Holdout disposition: {holdout_report.trials[-1].disposition} "
            f"(global N_trials={holdout_report.global_n_trials}, chain_valid={ledger.verify_chain()})"
        )

        # 4. Attempting a second holdout peek fails immediately
        try:
            run_generic_campaign(
                hypothesis=hypothesis,
                manifest=manifest,
                observations_by_variant=_synthetic_observations(manifest, include_holdout=True),
                base_variant_id="var_1",
                ledger=ledger,
                git_commit="abc1234",
                recorded_at_utc=now,
                base_params={"entry_z": 2.0, "stop_mult": 1.5},
                plateau_eval=lambda _params: 50.0,
                unlock_holdout=True,
            )
        except HoldoutLockError as exc:
            print(f"Second holdout blocked as expected: {exc}")


if __name__ == "__main__":
    main()
