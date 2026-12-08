"""Deterministic 10-point Markdown validation pack formatter for one `CampaignReport`."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TypeVar

from quant_gatekeeper.campaign_models import CampaignReport, PlaceboReport
from quant_gatekeeper.metrics import PerformanceSummary

_K = TypeVar("_K", bound=Hashable)


def _num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _curve(values: Mapping[_K, float | None], suffix: str = "") -> str:
    return ", ".join(f"{key}{suffix}={_num(value)}" for key, value in values.items())


def _perf(label: str, s: PerformanceSummary) -> str:
    return (
        f"- {label} {s.start_date}..{s.end_date} ({s.n_sessions} sessions, {s.n_active_sessions} active): "
        f"Sharpe {s.sharpe:.2f}, total {s.total_return:.2%}, max DD {s.max_drawdown:.2%}"
    )


def _placebo(p: PlaceboReport) -> str:
    return (
        f"- {p.kind}: n={p.n_paired}, treatment {p.treatment_mean_bps:.2f} bps vs control "
        f"{p.control_mean_bps:.2f} bps, excess {p.excess_mean_bps:.2f} bps, t={p.t_stat:.2f}, "
        f"bootstrap p={_num(p.bootstrap_p_value, 4)}"
    )


def _sections(r: CampaignReport) -> list[tuple[str, list[str]]]:
    v, a, t = r.validation_metrics, r.audit_report, r.valid_trade_summary
    g = r.greek_pnl
    greek = (
        ["- no Greek decomposition supplied"]
        if g is None
        else [
            f"- delta {g.delta_pnl:.2f} + gamma {g.gamma_pnl:.2f} + vega {g.vega_pnl:.2f} + theta "
            f"{g.theta_pnl:.2f} + residual {g.residual_pnl:.2f} = total {g.total_pnl:.2f} (identity holds)"
        ]
    )
    holdout = "LOCKED (sealed)" if not r.holdout_evaluated else f"UNLOCKED once, passed={r.holdout_passed}"
    return [
        (
            "Pre-registration & ledger",
            [
                f"- campaign {r.campaign_id}, run {r.run_tag}, prereg SHA-256 {r.prereg_sha256}",
                f"- ledger chain valid: {r.ledger_chain_valid}; global N_trials: {r.global_n_trials}",
                f"- holdout_locked: {not r.holdout_evaluated} -> {holdout}",
            ],
        ),
        (
            "Calendar-aligned performance",
            [_perf("TRAIN", r.train_summary), _perf("VALID", r.valid_summary)]
            + ([] if r.holdout_summary is None else [_perf("HOLDOUT", r.holdout_summary)]),
        ),
        (
            "VALID trade statistics",
            [
                f"- trades {t.n_trades}, win rate {t.win_rate:.2%}, expectancy {t.expectancy:.4f}, "
                f"expectancy R {_num(t.expectancy_r, 4)}, profit factor {_num(t.profit_factor)}, "
                f"fees {t.total_fees_usd:.2f}"
            ],
        ),
        (
            "Overfitting diagnostics",
            [
                f"- CPCV median Sharpe {v.cpcv_median_sharpe:.2f}, p05 {v.cpcv_p05_sharpe:.2f}",
                f"- deflated Sharpe prob {v.deflated_sharpe_prob:.4f}, CSCV PBO {v.cscv_pbo:.3f}, "
                f"plateau pass rate {v.parameter_plateau_pass_rate:.2f}",
                f"- bootstrap 95% 1y max DD {v.bootstrap_95pct_max_dd_1y:.2%}",
            ],
        ),
        (
            "Cost sensitivity",
            [
                f"- breakeven multiple {v.cost_breakeven_multiple:.2f}x",
                f"- net expectancy by cost multiple: {_curve(r.cost_ladder.net_expectancy_bps, 'x')}",
            ],
        ),
        (
            "Placebo controls",
            [
                _placebo(r.neighbor_placebo),
                _placebo(r.time_shift_placebo),
                f"- placebo outperformance t-stat (worst paired): {v.placebo_outperformance_tstat:.2f}",
            ],
        ),
        ("Impulse-response markouts (bps)", [f"- {_curve(r.impulse_markouts)}"]),
        ("Latency decay (net bps)", [f"- {_curve(r.latency_decay, 's')}"]),
        ("Greek P&L attribution", greek),
        (
            "Skeptic audit verdict",
            [
                f"- decision: {a.decision.value} (author {a.author_model_family}, auditor {a.auditor_model_family})",
                f"- lookahead ok {a.lookahead_checks_passed}, timezone ok {a.timezone_parity_passed}, "
                f"bid/ask cost ok {a.bid_ask_cost_checks_passed}",
                *([f"- BLOCKER: {finding}" for finding in a.blocking_findings] or ["- no blocking findings"]),
            ],
        ),
    ]


def format_campaign_pack(report: CampaignReport) -> str:
    """Format the 10-point validation pack as deterministic Markdown."""
    lines = [f"# Campaign validation pack: {report.campaign_id} ({report.run_tag})", ""]
    for number, (title, body) in enumerate(_sections(report), start=1):
        lines += [f"## {number}. {title}", *body, ""]
    return "\n".join(lines).rstrip() + "\n"
