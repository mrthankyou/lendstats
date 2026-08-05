"""Property-based tests on the mathematics, with ``hypothesis``.

These check invariants that must hold for *every* input, not just the ones a
hand-written example happened to cover. Where a property has a documented exception
(a constant series carries no persistence information, for instance) the exception is
encoded in the property rather than excluded from the search space.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from lendstats.metrics.stability import ar1_fit, yield_drawdown
from lendstats.metrics.tail import historical_cvar, historical_var
from lendstats.metrics.utilization import reconstruct_utilization
from lendstats.metrics.yield_ import arithmetic_mean_apy, geometric_mean_apy
from lendstats.nav import daily_factor, nav_index

SETTINGS = settings(max_examples=60, deadline=None)

finite_rates = st.floats(
    min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False, width=32
)
signed_values = st.floats(
    min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False, width=32
)
usd_values = st.floats(
    min_value=0.0, max_value=1e9, allow_nan=False, allow_infinity=False, width=32
)


def _series(values: list[float]) -> pd.Series[float]:
    index = pd.date_range("2024-01-01", periods=len(values), freq="D", name="date")
    return pd.Series(values, index=index, dtype="float64")


# --------------------------------------------------------------------- NAV


@SETTINGS
@given(st.lists(finite_rates, min_size=2, max_size=200))
def test_nav_is_monotone_for_non_negative_rates(values: list[float]) -> None:
    """The property that makes NAV drawdown a meaningless statistic here."""
    nav = nav_index(_series(values)).dropna()
    assert bool(nav.is_monotonic_increasing)


@SETTINGS
@given(st.lists(finite_rates, min_size=2, max_size=200))
def test_nav_starts_at_one_and_is_strictly_positive(values: list[float]) -> None:
    nav = nav_index(_series(values)).dropna()
    assert float(nav.iloc[0]) == 1.0
    assert bool((nav > 0).all())


@SETTINGS
@given(st.lists(finite_rates, min_size=1, max_size=100))
def test_apr_factor_is_never_below_apy_factor(values: list[float]) -> None:
    """(1 + r/365) >= (1 + r)^(1/365) for r >= 0, by concavity of the root."""
    series = _series(values)
    apy = daily_factor(series, compounding="apy")
    apr = daily_factor(series, compounding="apr")
    assert bool((apr >= apy - 1e-12).all())


# --------------------------------------------------------------------- means


@SETTINGS
@given(st.lists(finite_rates, min_size=3, max_size=200))
def test_arithmetic_mean_is_never_below_geometric_mean(values: list[float]) -> None:
    """Jensen's inequality, which is what makes ``mean_gap`` a volatility signal."""
    series = _series(values)
    arithmetic = arithmetic_mean_apy(series)
    geometric = geometric_mean_apy(series)
    assert np.isfinite(arithmetic) and np.isfinite(geometric)
    assert arithmetic >= geometric - 1e-12


# --------------------------------------------------------------------- tail


@SETTINGS
@given(
    st.lists(signed_values, min_size=3, max_size=300),
    st.sampled_from([0.90, 0.95, 0.99]),
)
def test_cvar_never_exceeds_var(values: list[float], level: float) -> None:
    """In returns orientation the expected shortfall is at or below the quantile."""
    series = _series(values)
    var = historical_var(series, level=level)
    cvar = historical_cvar(series, level=level)
    assume(np.isfinite(var) and np.isfinite(cvar))
    assert cvar <= var + 1e-9


@SETTINGS
@given(st.lists(signed_values, min_size=3, max_size=300))
def test_var_lies_within_the_observed_range(values: list[float]) -> None:
    series = _series(values)
    var = historical_var(series, level=0.95)
    assume(np.isfinite(var))
    assert float(series.min()) - 1e-9 <= var <= float(series.max()) + 1e-9


# ---------------------------------------------------------------- persistence


@SETTINGS
@given(
    st.floats(min_value=-0.99, max_value=1.02, allow_nan=False),
    st.integers(min_value=60, max_value=400),
    st.integers(min_value=0, max_value=2**32 - 1),
)
def test_half_life_is_positive_and_finite_only_inside_the_unit_interval(
    phi: float, n: int, seed: int
) -> None:
    """``-ln 2 / ln phi`` is defined only for 0 < phi < 1; everything else is NaN.

    The series carries innovation noise so the fit is well posed - a noiseless AR(1)
    collapses to its mean and becomes degenerate, which the library reports as
    ``NaN`` rather than as an arbitrary persistence estimate.
    """
    rng = np.random.default_rng(seed)
    values = [0.05]
    for _ in range(n):
        values.append(0.05 + phi * (values[-1] - 0.05) + float(rng.normal(0.0, 0.001)))
    fit = ar1_fit(_series(values))
    assume(np.isfinite(fit.phi))
    if 0.0 < fit.phi < 1.0:
        assert fit.half_life_days > 0.0
        assert math.isfinite(fit.half_life_days)
    else:
        assert math.isnan(fit.half_life_days)


@SETTINGS
@given(st.floats(min_value=0.01, max_value=5.0, allow_nan=False))
def test_a_constant_series_never_reports_persistence(level: float) -> None:
    """A flat rate carries no information about mean reversion; it must be NaN."""
    fit = ar1_fit(_series([level] * 120))
    assert math.isnan(fit.phi)
    assert math.isnan(fit.half_life_days)


# --------------------------------------------------------------- utilisation


@SETTINGS
@given(
    st.lists(usd_values, min_size=1, max_size=200),
    st.lists(usd_values, min_size=1, max_size=200),
)
def test_utilisation_is_in_the_unit_interval_or_nan(
    net: list[float], borrowed: list[float]
) -> None:
    """The invariant that makes every downstream utilisation statistic well posed."""
    size = min(len(net), len(borrowed))
    result = reconstruct_utilization(_series(net[:size]), _series(borrowed[:size]))
    values = result.to_numpy()
    finite = values[np.isfinite(values)]
    assert bool(np.all((finite >= 0.0) & (finite <= 1.0)))


@SETTINGS
@given(st.lists(usd_values, min_size=1, max_size=100))
def test_zero_supply_is_nan_not_zero(net: list[float]) -> None:
    zeros = [0.0] * len(net)
    result = reconstruct_utilization(_series(zeros), _series(zeros))
    assert bool(result.isna().all())


# ----------------------------------------------------------------- drawdown


@SETTINGS
@given(st.lists(signed_values, min_size=2, max_size=200))
def test_yield_drawdown_is_never_positive(values: list[float]) -> None:
    frame = yield_drawdown(_series(values))
    absolute = frame["drawdown_abs"].dropna()
    assume(len(absolute) > 0)
    assert float(absolute.max()) <= 1e-9


@SETTINGS
@given(st.lists(signed_values, min_size=2, max_size=200))
def test_running_peak_is_non_decreasing(values: list[float]) -> None:
    peak = yield_drawdown(_series(values))["peak"].dropna()
    assume(len(peak) > 1)
    assert bool(peak.is_monotonic_increasing)
