# quant-gatekeeper

Pre-registration ledger, overfitting tests, and lookahead checks that keep
overfit trading strategies out of live capital.

`quant-gatekeeper` treats strategy research like a clinical trial. Feed it
pre-computed trade observations (or call the statistical and lookahead helpers
individually) — it ships **no strategy logic, no broker adapters, and no market
data**.

## What it does

- **Tamper-evident trial ledger (`ExperimentLedger`)** — Append-only SQLite
  store with `BEFORE UPDATE` / `BEFORE DELETE` triggers and a SHA-256 hash
  chain. Enforces hypothesis-before-code, hash-locked pre-registration
  manifests, permanent archiving of killed ideas (`KILLED_NEGATIVE_SPACE`),
  global `N_trials` tracking, and a **one-shot holdout lock**
  (`HoldoutLockError` on any second peek, even under a re-versioned manifest).
- **Overfitting & robustness statistics** — Deflated Sharpe Ratio (Bailey &
  López de Prado, 2014), Combinatorial Purged Cross-Validation (`cpcv_splits`,
  `cpcv_path_sharpes`), CSCV Probability of Backtest Overfitting (`cscv_pbo`),
  one-at-a-time parameter plateau checks, transaction-cost sensitivity ladders,
  and seeded moving-block bootstrap max drawdown.
- **Significance tests** — Studentized and Newey-West HAC `t_stat`, seeded
  `paired_block_bootstrap` confidence intervals and two-sided p-values, plus
  Holm-Bonferroni and Benjamini-Hochberg `adjust_pvalues`.
- **Exchange-calendar-aligned metrics** — `reindex_to_calendar` and
  `summarize_returns` zero-fill every idle session on any `exchange_calendars`
  venue (`XNYS`, `XLON`, `XTKS`, etc.), reject weekends/holidays/naive dates,
  and never divide by zero into `inf`/`NaN`.
- **Static & runtime lookahead checks** — Python AST scanning for negative
  `shift()`/`roll()`, naive datetimes, and mid-price-only P&L; runtime checks
  for same-bar fills, pre-decision fills, inside-spread crossing fills, and
  bi-temporal `known_time_utc > decision_time_utc` leaks.
- **Generic campaign runner & 10-point report** — `run_generic_campaign` runs
  all hygiene gates, placebo controls (`neighbor` / `time_shift`), markouts,
  latency decay, optional additive Greek P&L attribution, and cross-author
  audit contracts, then formats a deterministic Markdown report with
  `format_campaign_pack`.

## Install

Python 3.11 or newer.

```bash
git clone https://github.com/maxhe5919/quant-gatekeeper.git
cd quant-gatekeeper
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Runtime dependencies are strictly minimal: `pydantic` (v2), `numpy`, `scipy`,
and `exchange_calendars` (plus `tzdata` on Windows).

## Try it now (offline synthetic demo)

```bash
python examples/run_campaign.py
```

No credentials or external data are required. The script registers a synthetic
campaign, runs `TRAIN` + `VALID` with the holdout sealed, prints the 10-point
Markdown validation pack, unlocks the one-shot holdout once, and verifies that
a second holdout peek raises `HoldoutLockError`.

## Use individual building blocks

### Overfitting & significance checks

```python
import numpy as np
from quant_gatekeeper import (
    adjust_pvalues,
    cost_sensitivity_ladder,
    cscv_pbo,
    deflated_sharpe_ratio,
    paired_block_bootstrap,
    t_stat,
)

rng = np.random.default_rng(7)
returns = rng.normal(0.0008, 0.01, 756)

# Penalize Sharpe for searching across 50 historical trials
dsr = deflated_sharpe_ratio(returns, n_trials=50, trials_sharpe_variance=2.0 / 755)

# CSCV Probability of Backtest Overfitting across a (T x N) variant matrix
variants = rng.normal(0.0, 0.01, (800, 12))
pbo = cscv_pbo(variants, n_splits=8)

# Autocorrelation-robust t-stat & paired moving-block bootstrap
hac_t = t_stat(returns, hac_lags=5)
boot = paired_block_bootstrap(returns, rng.normal(0.0, 0.01, 756), seed=42)
adj_p = adjust_pvalues([0.01, 0.04, 0.03], method="bh")

# How many multiples of modeled cost wipe out gross expectancy?
ladder = cost_sensitivity_ladder(gross_bps=[14.0, 18.0, 10.0], cost_bps=[4.0, 4.0, 4.0])
print(f"DSR={dsr:.3f}, PBO={pbo:.3f}, HAC t={hac_t:.2f}, breakeven={ladder.breakeven_multiple:.1f}x")
```

### Static & runtime lookahead audits

```python
from datetime import UTC, datetime, timedelta
from quant_gatekeeper import (
    Side,
    SimulatedFill,
    check_simulated_fills,
    scan_source_for_lookahead,
)

bad_code = 'fwd = df["close"].pct_change().shift(-1)\n'
print(scan_source_for_lookahead(bad_code, "signal.py"))
# (CausalityFinding(location='signal.py:1', rule='NEGATIVE_SHIFT_LOOKAHEAD', ...),)

bar_close = datetime(2026, 6, 15, 14, 0, tzinfo=UTC)
fill = SimulatedFill(
    decision_time_utc=bar_close + timedelta(seconds=1),
    signal_bar_close_utc=bar_close,
    fill_time_utc=bar_close,  # same-bar fill!
    side=Side.BUY,
    fill_price=100.05,        # inside the spread!
    bid_at_fill=100.00,
    ask_at_fill=100.10,
)
print(check_simulated_fills([fill]))
```

### Calendar-aligned returns (any exchange)

```python
from datetime import date
from quant_gatekeeper import summarize_returns

sparse = {date(2026, 6, 2): 0.012, date(2026, 6, 9): -0.004, date(2026, 6, 16): 0.015}
summary = summarize_returns(sparse, calendar="XNYS", start_date=date(2026, 6, 1), end_date=date(2026, 6, 30))
print(summary.n_sessions, summary.n_active_sessions, round(summary.sharpe, 2))
```

In `run_generic_campaign`, setting `CampaignPassBars(calendar="XTKS")` (or
`XLON`, `XASX`, etc.) automatically validates both session holidays and
`decision_time_utc` date parity in that exchange's local timezone.

### Tamper-evident trial ledger

```python
from quant_gatekeeper import ExperimentLedger

with ExperimentLedger("trials.sqlite") as ledger:
    ledger.register_hypothesis(hypothesis)
    ledger.register_prereg(manifest, manifest.compute_sha256())
    ledger.record_trial(trial)
    assert ledger.verify_chain()
    print("Global N_trials:", ledger.n_trials())
    print("Killed archive:", len(ledger.negative_space()))
```

## Module map

| Module | Responsibility |
| :--- | :--- |
| `quant_gatekeeper.contracts` | Frozen Pydantic v2 models (`HypothesisCardV1`, `PreregManifestV1`, `TrialRecordV1`, `ValidationMetricsV1`, `AuditReportV1`, `RunManifestV1`, `StudySummaryV1`, `BiTemporalRecord`) |
| `quant_gatekeeper.ledger` | Append-only SHA-256 hash-chained SQLite `ExperimentLedger` and one-shot holdout lock |
| `quant_gatekeeper.statistics` | DSR, CPCV splits & stitched OOS paths, CSCV PBO, parameter plateau, cost ladder, block-bootstrap max drawdown |
| `quant_gatekeeper.stats_tests` | Plain & Newey-West HAC `t_stat`, `paired_block_bootstrap`, Holm/BH `adjust_pvalues` |
| `quant_gatekeeper.metrics` | Calendar-aligned `reindex_to_calendar`, `summarize_returns`, `summarize_trades`, `calendar_timezone`, `filter_then_dedup` |
| `quant_gatekeeper.causality` | AST lookahead scanner, simulated-fill audit, bi-temporal knowability verifier |
| `quant_gatekeeper.campaign_*` | `run_generic_campaign`, strict split partitioning, placebo/markout/latency/Greek evaluators, skeptic gate, and 10-point Markdown `format_campaign_pack` |

Everything in the public API is re-exported from the top-level
`quant_gatekeeper` package.

## Design notes & limitations

- **Crossing-fill assumption:** `check_simulated_fills` checks that buys fill
  at or above `ask_at_fill` and sells at or below `bid_at_fill` to rule out
  mid-price P&L illusions. For passive resting limit orders, skip that specific
  check or filter `NON_TRADABLE_FILL_PRICE`.
- **Re-runs with amended manifests:** `run_generic_campaign` auto-registers
  `hypothesis` and `manifest` on the first run for a `campaign_id`
  (`n_trials(campaign_id) == 0`). If you later amend the manifest, call
  `ledger.register_prereg(new_manifest, new_manifest.compute_sha256())` before
  re-running. A new manifest still cannot unlock a second holdout.
- **SQLite backend:** `ExperimentLedger` uses portable SQLite `TEXT`/`INTEGER`
  SQL with `BEGIN IMMEDIATE` write transactions and append-only triggers.
- **Strict typing:** Ships a `py.typed` marker and passes `mypy --strict` with
  the Pydantic plugin.

## Checks

```bash
ruff check .
mypy quant_gatekeeper tests examples
pytest -v
```

## License

[MIT](LICENSE)
