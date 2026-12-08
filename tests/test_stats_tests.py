"""Significance tests vs closed forms: plain / Newey-West t-stats, paired bootstrap, Holm / BH."""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from quant_gatekeeper import BootstrapDiffResult, adjust_pvalues, paired_block_bootstrap, t_stat

LINE = [1.0, 2.0, 3.0, 4.0, 5.0]  # demeaned u = [-2, -1, 0, 1, 2]: gamma0 = 2, gamma1 = 4/5, gamma2 = -1/5


def _ar1(n: int, phi: float, seed: int) -> np.ndarray[Any, np.dtype[np.float64]]:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.001, 0.01, n)
    out = np.empty(n)
    out[0] = shocks[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + shocks[i]
    return out


def test_plain_t_stat_matches_closed_form() -> None:
    assert t_stat(LINE) == pytest.approx(3.0 * math.sqrt(2.0))
    assert t_stat(LINE, null_mean=3.0) == 0.0
    assert t_stat(LINE, null_mean=1.0) == pytest.approx(2.0 / math.sqrt(2.5 / 5))
    x = np.random.default_rng(3).normal(0.2, 1.0, 40)
    assert t_stat(x) == pytest.approx(float(np.mean(x) / (np.std(x, ddof=1) / math.sqrt(40))))


def test_newey_west_t_stat_matches_hand_computed_long_run_variance() -> None:
    lrv_1 = 2.0 + 2.0 * (1.0 - 1.0 / 2.0) * 0.8
    assert t_stat(LINE, hac_lags=1) == pytest.approx(3.0 / math.sqrt(lrv_1 / 5))
    lrv_2 = 2.0 + 2.0 * (2.0 / 3.0) * 0.8 + 2.0 * (1.0 / 3.0) * (-0.2)
    assert t_stat(LINE, hac_lags=2) == pytest.approx(3.0 / math.sqrt(lrv_2 / 5))


def test_hac_t_stat_shrinks_on_positively_autocorrelated_returns() -> None:
    series = _ar1(500, 0.6, seed=20261207)
    assert abs(t_stat(series, hac_lags=10)) < abs(t_stat(series))


def test_constant_series_is_zero_only_at_null_and_otherwise_refused() -> None:
    assert t_stat([0.1] * 6, null_mean=0.1) == 0.0
    with pytest.raises(ValueError, match="Constant series"):
        t_stat([0.1] * 6)
    with pytest.raises(ValueError, match="Constant series"):
        t_stat([0.0, 0.0, 0.0], null_mean=0.01, hac_lags=1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"series": [1.0]},
        {"series": [1.0, float("nan"), 2.0]},
        {"series": [[1.0, 2.0], [3.0, 4.0]]},
        {"series": LINE, "hac_lags": -1},
        {"series": LINE, "hac_lags": 5},
        {"series": LINE, "null_mean": float("inf")},
    ],
)
def test_t_stat_rejects_bad_inputs(kwargs: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        t_stat(**kwargs)


def test_paired_block_bootstrap_requires_explicit_keyword_only_seed() -> None:
    seed = inspect.signature(paired_block_bootstrap).parameters["seed"]
    assert seed.kind is inspect.Parameter.KEYWORD_ONLY and seed.default is inspect.Parameter.empty
    for bad in (None, -1, True, 1.5):
        with pytest.raises(ValueError, match="seed"):
            paired_block_bootstrap(LINE, LINE, seed=bad)  # type: ignore[arg-type]


def test_paired_block_bootstrap_is_deterministic_given_seed() -> None:
    control = _ar1(250, 0.3, seed=1)
    treatment = control + np.random.default_rng(2).normal(0.0005, 0.002, 250)
    first = paired_block_bootstrap(treatment, control, seed=11)
    assert paired_block_bootstrap(treatment, control, seed=11) == first
    assert paired_block_bootstrap(treatment, control, seed=12) != first
    assert first.observed_diff == pytest.approx(float(np.mean(treatment - control)))
    assert first.ci_low < first.observed_diff < first.ci_high
    assert (first.n_resamples, first.block_length, first.seed) == (2000, 5, 11)


def test_paired_block_bootstrap_closed_form_cases() -> None:
    base = np.linspace(-0.01, 0.01, 30)
    shifted = paired_block_bootstrap(base + 0.5, base, n_resamples=999, seed=5)
    assert shifted.observed_diff == pytest.approx(0.5)
    assert shifted.ci_low == pytest.approx(0.5) and shifted.ci_high == pytest.approx(0.5)
    assert shifted.p_value_two_sided == pytest.approx(1 / 1000)
    same = paired_block_bootstrap(base, base, n_resamples=999, seed=5)
    assert (same.observed_diff, same.p_value_two_sided) == (0.0, 1.0)
    noise = np.random.default_rng(9).normal(0.0, 0.01, 30)
    whole = paired_block_bootstrap(base + noise, base, block_length=30, n_resamples=200, seed=5)
    assert whole.ci_low == pytest.approx(whole.observed_diff) == whole.ci_high
    assert whole.p_value_two_sided == pytest.approx(1 / 201)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"control": [1.0, 2.0, 3.0]},
        {"block_length": 0},
        {"block_length": 6},
        {"n_resamples": 0},
        {"confidence": 1.0},
        {"confidence": 0.0},
    ],
)
def test_paired_block_bootstrap_rejects_bad_inputs(kwargs: dict[str, Any]) -> None:
    call: dict[str, Any] = {"treatment": LINE, "control": LINE, "seed": 1, **kwargs}
    with pytest.raises(ValueError):
        paired_block_bootstrap(**call)


def test_bootstrap_result_contract_rejects_inverted_interval_or_bad_p_value() -> None:
    good = {
        "observed_diff": 0.1,
        "ci_low": 0.0,
        "ci_high": 0.2,
        "p_value_two_sided": 0.04,
        "n_resamples": 100,
        "block_length": 5,
        "seed": 1,
    }
    assert BootstrapDiffResult.model_validate(good).p_value_two_sided == 0.04
    for patch in ({"ci_low": 0.3}, {"p_value_two_sided": 1.5}, {"observed_diff": float("nan")}, {"seed": -1}):
        with pytest.raises(ValidationError):
            BootstrapDiffResult.model_validate({**good, **patch})


def test_holm_and_bh_match_hand_computed_adjustments_in_input_order() -> None:
    raw = [0.01, 0.04, 0.03, 0.005]
    assert adjust_pvalues(raw, method="holm") == pytest.approx((0.03, 0.06, 0.06, 0.02))
    assert adjust_pvalues(raw, method="bh") == pytest.approx((0.02, 0.04, 0.04, 0.02))
    assert adjust_pvalues(raw) == adjust_pvalues(raw, method="bh")
    for method in ("holm", "bh"):
        adjusted = adjust_pvalues(raw, method=method)
        assert all(adj >= p for adj, p in zip(adjusted, raw, strict=True))


def test_adjusted_pvalues_clamp_to_one_and_treat_ties_equally() -> None:
    assert adjust_pvalues([0.6, 0.5], method="holm") == (1.0, 1.0)
    assert adjust_pvalues([0.9, 0.95], method="bh") == pytest.approx((0.95, 0.95))
    tied = adjust_pvalues([0.02, 0.5, 0.02], method="holm")
    assert tied[0] == tied[2] == pytest.approx(0.06)
    assert adjust_pvalues([], method="holm") == ()


@pytest.mark.parametrize("p_values", [[1.2], [-0.1], [float("nan")], [[0.1, 0.2]]])
def test_adjust_pvalues_rejects_non_probabilities(p_values: list[Any]) -> None:
    with pytest.raises(ValueError):
        adjust_pvalues(p_values)


def test_adjust_pvalues_rejects_unknown_methods() -> None:
    with pytest.raises(ValueError, match="method"):
        adjust_pvalues([0.1], method="bonferroni")  # type: ignore[arg-type]
