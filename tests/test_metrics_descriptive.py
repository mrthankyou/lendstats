"""Descriptive statistics: sample vs population, variance, covariance."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from lendstats.metrics.crosssection import correlation_matrix, covariance_matrix
from lendstats.metrics.descriptive import (
    describe_series,
    mean,
    standard_deviation,
    standard_error,
    variance,
)
from lendstats.metrics.stability import rate_volatility, return_volatility
from lendstats.metrics.utilization import utilization_volatility
from lendstats.nav import nav_index
from lendstats.panel import PoolPanel

SIMPLE = pd.Series([1.0, 2.0, 3.0, 4.0])


def _index(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", name="date")


# ------------------------------------------------------------- sample vs population


def test_variance_closed_forms_for_both_estimators() -> None:
    """Mean 2.5; squared deviations sum to 5; /3 sample, /4 population."""
    assert variance(SIMPLE, ddof=1) == pytest.approx(5.0 / 3.0)
    assert variance(SIMPLE, ddof=0) == pytest.approx(5.0 / 4.0)


def test_std_is_the_root_of_the_variance() -> None:
    for ddof in (0, 1):
        assert standard_deviation(SIMPLE, ddof=ddof) == pytest.approx(
            np.sqrt(variance(SIMPLE, ddof=ddof))
        )


def test_sample_and_population_differ_by_n_over_n_minus_one() -> None:
    rng = np.random.default_rng(0)
    for n in (10, 100, 365):
        series = pd.Series(rng.normal(0.05, 0.01, n))
        ratio = variance(series, ddof=1) / variance(series, ddof=0)
        assert ratio == pytest.approx(n / (n - 1))


def test_default_is_the_sample_estimator() -> None:
    assert variance(SIMPLE) == variance(SIMPLE, ddof=1)
    assert standard_deviation(SIMPLE) == standard_deviation(SIMPLE, ddof=1)


def test_standard_error_closed_form() -> None:
    assert standard_error(SIMPLE, ddof=1) == pytest.approx(standard_deviation(SIMPLE, ddof=1) / 2.0)


def test_mean_ignores_nan_and_infinities() -> None:
    assert mean(pd.Series([1.0, np.nan, np.inf, 3.0])) == pytest.approx(2.0)


# --------------------------------------------------------------------- guards


def test_variance_needs_more_observations_than_degrees_of_freedom() -> None:
    single = pd.Series([1.0])
    assert np.isnan(variance(single, ddof=1))
    assert np.isnan(variance(single, ddof=0))  # below the two-observation floor
    pair = pd.Series([1.0, 3.0])
    assert variance(pair, ddof=1) == pytest.approx(2.0)
    assert variance(pair, ddof=0) == pytest.approx(1.0)


def test_negative_ddof_is_rejected_as_nan() -> None:
    assert np.isnan(variance(SIMPLE, ddof=-1))


def test_empty_and_all_nan_series_return_nan_everywhere() -> None:
    for series in (pd.Series(dtype="float64"), pd.Series([np.nan] * 10)):
        assert np.isnan(mean(series))
        assert np.isnan(variance(series))
        assert np.isnan(standard_deviation(series))
        assert np.isnan(standard_error(series))
        stats = describe_series(series)
        assert stats.n_obs == 0
        assert np.isnan(stats.mean)


# ------------------------------------------------------------------ describe_series


def test_describe_series_fields_and_ordering() -> None:
    stats = describe_series(pd.Series([0.04, 0.05, 0.06, 0.05, 0.04]), units="decimal_apy")
    assert stats.n_obs == 5
    assert stats.ddof == 1
    assert stats.mean == pytest.approx(0.048)
    assert stats.minimum <= stats.p05 <= stats.p25 <= stats.median
    assert stats.median <= stats.p75 <= stats.p95 <= stats.maximum
    assert stats.iqr == pytest.approx(stats.p75 - stats.p25)
    assert stats.std == pytest.approx(np.sqrt(stats.variance))
    assert stats.units == "decimal_apy"


def test_describe_series_records_the_estimator_it_used() -> None:
    population = describe_series(SIMPLE, ddof=0)
    assert population.ddof == 0
    assert population.variance == pytest.approx(1.25)
    assert population.variance < describe_series(SIMPLE, ddof=1).variance


def test_shape_statistics_need_enough_points() -> None:
    assert np.isnan(describe_series(pd.Series([1.0, 2.0])).skewness)
    assert np.isnan(describe_series(pd.Series([1.0, 2.0, 3.0])).excess_kurtosis)
    assert np.isfinite(describe_series(pd.Series([1.0, 2.0, 3.0])).skewness)


def test_a_symmetric_series_has_zero_skew_and_a_fat_tailed_one_has_positive_kurtosis() -> None:
    rng = np.random.default_rng(3)
    normal = describe_series(pd.Series(rng.normal(0, 1, 5000)))
    assert normal.skewness == pytest.approx(0.0, abs=0.15)
    assert normal.excess_kurtosis == pytest.approx(0.0, abs=0.3)

    fat = describe_series(pd.Series(rng.standard_t(3, 5000)))
    assert fat.excess_kurtosis > normal.excess_kurtosis


def test_describe_series_serialises() -> None:
    stats = describe_series(SIMPLE, units="usd")
    assert stats.to_dict()["ddof"] == 1
    assert "NaN" not in stats.to_json()


# ----------------------------------------------------------------- covariance


def test_covariance_closed_form_for_a_perfectly_scaled_pair() -> None:
    """B = 2a, so Cov(a,b) = 2 Var(a) and Cov(b,b) = 4 Var(a)."""
    idx = _index(40)
    panel = pd.DataFrame({"a": range(40), "b": range(0, 80, 2)}, index=idx, dtype=float)
    cov = covariance_matrix(panel, min_overlap=10)
    # Differenced: a rises by 1/day, b by 2/day, so both change series are constant.
    assert cov.loc["a", "b"] == pytest.approx(2.0 * cov.loc["a", "a"])
    assert cov.loc["b", "b"] == pytest.approx(4.0 * cov.loc["a", "a"])


def test_covariance_is_symmetric_and_its_diagonal_is_the_variance() -> None:
    rng = np.random.default_rng(7)
    panel = pd.DataFrame(
        {k: np.cumsum(rng.normal(0, 0.001, 200)) for k in ("a", "b", "c")}, index=_index(200)
    )
    cov = covariance_matrix(panel)
    pd.testing.assert_frame_equal(cov, cov.T)
    for key in panel.columns:
        assert cov.loc[key, key] == pytest.approx(variance(panel[key].diff(), ddof=1))


def test_covariance_and_correlation_are_consistent() -> None:
    """corr(i,j) = cov(i,j) / (sd_i · sd_j)."""
    rng = np.random.default_rng(11)
    common = rng.normal(0, 0.001, 300)
    panel = pd.DataFrame(
        {
            "a": np.cumsum(common),
            "b": np.cumsum(common * 0.5 + rng.normal(0, 0.0005, 300)),
        },
        index=_index(300),
    )
    cov = covariance_matrix(panel)
    corr = correlation_matrix(panel)
    implied = cov.loc["a", "b"] / np.sqrt(cov.loc["a", "a"] * cov.loc["b", "b"])
    assert implied == pytest.approx(corr.loc["a", "b"])


def test_covariance_respects_ddof_and_min_overlap() -> None:
    rng = np.random.default_rng(5)
    panel = pd.DataFrame({k: rng.normal(0, 1, 60) for k in ("a", "b")}, index=_index(60))
    sample = covariance_matrix(panel, ddof=1)
    population = covariance_matrix(panel, ddof=0)
    assert abs(population.loc["a", "a"]) < abs(sample.loc["a", "a"])
    assert bool(covariance_matrix(panel.iloc[:5], min_overlap=30).isna().all().all())


def test_covariance_of_an_empty_panel_is_empty() -> None:
    assert covariance_matrix(pd.DataFrame()).empty


def test_level_and_differenced_covariance_differ() -> None:
    """Levels share a trend; changes do not. This is why differenced is the default."""
    idx = _index(200)
    trend = np.linspace(0, 1, 200)
    rng = np.random.default_rng(2)
    panel = pd.DataFrame(
        {"a": trend + rng.normal(0, 0.01, 200), "b": trend + rng.normal(0, 0.01, 200)},
        index=idx,
    )
    assert (
        covariance_matrix(panel, differenced=False).loc["a", "b"]
        > covariance_matrix(panel, differenced=True).loc["a", "b"]
    )


# ------------------------------------------------------------------- ddof plumbing


def test_ddof_reaches_the_domain_volatilities() -> None:
    apy = pd.Series(np.linspace(0.02, 0.09, 120), index=_index(120))
    assert rate_volatility(apy, ddof=0).bps_per_day < rate_volatility(apy).bps_per_day
    nav = nav_index(apy)
    assert return_volatility(nav, ddof=0) < return_volatility(nav)

    u = pd.Series(np.linspace(0.5, 0.95, 120), index=_index(120))
    assert utilization_volatility(u, ddof=0).level_std < utilization_volatility(u).level_std


def test_domain_volatility_defaults_are_unchanged() -> None:
    """The new parameter must not move any existing number."""
    apy = pd.Series(np.linspace(0.02, 0.09, 120), index=_index(120))
    assert rate_volatility(apy).bps_per_day == rate_volatility(apy, ddof=1).bps_per_day
    assert return_volatility(nav_index(apy)) == return_volatility(nav_index(apy), ddof=1)


# -------------------------------------------------------------------- object API


def test_stats_accessor_transforms_and_units(panel: PoolPanel) -> None:
    pool = panel["aave-v3-usdc-ethereum"]

    level = pool.stats.summary("apy_base")
    assert level.units == "decimal_apy"
    assert level.n_obs > 0

    change = pool.stats.summary("apy_base", transform="change")
    assert change.units == "decimal_apy_change"
    assert change.mean == pytest.approx(pool.stats.mean("apy_base", transform="change"))

    returns = pool.stats.summary("nav_base", transform="log_return")
    assert returns.units == "log_return"
    assert returns.n_obs == level.n_obs - 1


def test_stats_accessor_matches_the_domain_functions(panel: PoolPanel) -> None:
    """The generic layer and the labelled one must agree where they overlap."""
    pool = panel["aave-v3-usdc-ethereum"]
    from lendstats.constants import BPS_PER_UNIT, VOL_ANNUALISATION

    generic = pool.stats.std("apy_base", transform="change") * BPS_PER_UNIT
    assert generic == pytest.approx(pool.stability.rate_volatility().bps_per_day)

    generic_return = pool.stats.std("nav_base", transform="log_return") * VOL_ANNUALISATION
    assert generic_return == pytest.approx(pool.stability.return_volatility())


def test_stats_accessor_validates_its_arguments(panel: PoolPanel) -> None:
    pool = panel["aave-v3-usdc-ethereum"]
    with pytest.raises(KeyError, match="unknown field"):
        pool.stats.summary("nope")
    with pytest.raises(ValueError, match="unknown transform"):
        pool.stats.summary("apy_base", transform="detrend")


def test_stats_accessor_variance_and_sem(panel: PoolPanel) -> None:
    pool = panel["aave-v3-usdc-ethereum"]
    assert pool.stats.variance("apy_base") == pytest.approx(pool.stats.std("apy_base") ** 2)
    assert pool.stats.variance("apy_base", ddof=0) < pool.stats.variance("apy_base")
    assert pool.stats.sem("apy_base") < pool.stats.std("apy_base")


def test_panel_covariance_accessor(panel: PoolPanel) -> None:
    cov = panel.cross.covariance(field="apy_base")
    assert cov.shape == (len(panel), len(panel))
    pd.testing.assert_frame_equal(cov, cov.T)
    # Units are rate-squared, so the entries are tiny; this is the documented trap.
    assert abs(float(np.nanmax(cov.to_numpy()))) < 1e-2


def test_panel_dispersion_accepts_ddof(panel: PoolPanel) -> None:
    sample = panel.cross.dispersion(field="apy_base")["std"]
    population = panel.cross.dispersion(field="apy_base", ddof=0)["std"]
    # ddof=0 is defined on days with a single observed market, where ddof=1 is NaN,
    # so compare only where both exist.
    both = pd.concat([sample, population], axis=1, keys=["sample", "population"]).dropna()
    assert len(both) > 100
    assert (both["population"] <= both["sample"] + 1e-12).all()
    assert (both["population"] < both["sample"]).any()


def test_portfolio_variance_is_computable_by_the_caller_but_not_provided(
    panel: PoolPanel,
) -> None:
    """The library supplies the matrix; aggregation stays with the caller."""
    assert not hasattr(panel.cross, "portfolio_variance")

    cov = panel.cross.covariance(field="apy_base").fillna(0.0)
    weights = np.repeat(1.0 / len(panel), len(panel))
    portfolio = float(weights @ cov.to_numpy() @ weights)
    assert np.isfinite(portfolio)
    assert portfolio >= -1e-12


def test_ddof_is_honoured_even_though_pandas_would_ignore_it() -> None:
    """Regression: ``DataFrame.cov`` drops ``ddof`` as soon as any value is missing.

    That path delegates to the pairwise ``nancorr`` routine, which always divides by
    ``n - 1``. Differencing introduces a leading ``NaN`` by construction, so relying
    on the built-in would make ``ddof=0`` silently return the sample estimator in
    every call this library makes.
    """
    rng = np.random.default_rng(5)
    raw = pd.DataFrame({k: rng.normal(0, 1, 60) for k in ("a", "b")}, index=_index(60))

    # Demonstrate the pandas behaviour this guard exists for.
    differenced = raw.diff()
    assert differenced.cov(ddof=0).loc["a", "a"] == differenced.cov(ddof=1).loc["a", "a"]

    sample = covariance_matrix(raw, ddof=1).loc["a", "a"]
    population = covariance_matrix(raw, ddof=0).loc["a", "a"]
    n = int(differenced["a"].notna().sum())

    assert population != sample
    assert population == pytest.approx(sample * (n - 1) / n)


def test_covariance_rejects_a_negative_ddof() -> None:
    panel = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 4.0]}, index=_index(2))
    with pytest.raises(ValueError, match="ddof must be non-negative"):
        covariance_matrix(panel, ddof=-1)


def test_covariance_handles_ragged_histories_pairwise() -> None:
    """A market that lists late must not shrink the other pairs' samples."""
    idx = _index(200)
    rng = np.random.default_rng(13)
    panel = pd.DataFrame(
        {
            "old_a": np.cumsum(rng.normal(0, 0.001, 200)),
            "old_b": np.cumsum(rng.normal(0, 0.001, 200)),
            "new_c": np.concatenate([np.full(150, np.nan), np.cumsum(rng.normal(0, 0.001, 50))]),
        },
        index=idx,
    )
    cov = covariance_matrix(panel, min_overlap=30)
    assert np.isfinite(cov.loc["old_a", "old_b"])
    assert np.isfinite(cov.loc["old_a", "new_c"])
    # The full-history pair must equal what those two alone would give.
    pair_only = covariance_matrix(panel[["old_a", "old_b"]], min_overlap=30)
    assert cov.loc["old_a", "old_b"] == pytest.approx(pair_only.loc["old_a", "old_b"])


def test_shape_statistics_are_nan_for_a_constant_series() -> None:
    """Regression: standardising by a zero spread returns numerical dust.

    SciPy emits a catastrophic-cancellation warning and produces a value computed
    from floating-point noise. Shape is undefined for a point mass, so the library
    reports NaN — consistent with how it treats every other degenerate input.
    """
    constant = pd.Series([0.045] * 200)
    stats = describe_series(constant)

    assert stats.n_obs == 200
    assert stats.mean == pytest.approx(0.045)
    assert stats.variance == pytest.approx(0.0, abs=1e-18)
    assert np.isnan(stats.skewness)
    assert np.isnan(stats.excess_kurtosis)


def test_shape_statistics_survive_a_near_constant_series() -> None:
    """A series with real but tiny variation must still get real shape statistics."""
    rng = np.random.default_rng(21)
    nearly = pd.Series(0.045 + rng.normal(0, 1e-6, 500))
    stats = describe_series(nearly)
    assert np.isfinite(stats.skewness)
    assert np.isfinite(stats.excess_kurtosis)


# ----------------------------------------------------- delegation is a contract


@pytest.mark.parametrize("ddof", [0, 1])
def test_variance_equals_numpy_and_pandas_on_clean_input(ddof: int) -> None:
    """The docs claim these delegate. Pin it, so the claim cannot rot.

    On input where the wrapper's guards are inert — no NaN, no inf, enough points —
    the result must be bit-for-bit what numpy and pandas produce.
    """
    values = np.array([0.041, 0.045, 0.052, 0.038, 0.049, 0.044])
    series = pd.Series(values)

    assert variance(series, ddof=ddof) == float(np.var(values, ddof=ddof))
    assert variance(series, ddof=ddof) == float(series.var(ddof=ddof))


@pytest.mark.parametrize("ddof", [0, 1])
def test_mean_and_std_equal_numpy_on_clean_input(ddof: int) -> None:
    values = np.array([0.041, 0.045, 0.052, 0.038, 0.049, 0.044])
    series = pd.Series(values)

    assert mean(series) == float(np.mean(values))
    assert standard_deviation(series, ddof=ddof) == pytest.approx(
        float(np.std(values, ddof=ddof)), rel=1e-15
    )


def test_the_wrapper_diverges_from_numpy_exactly_where_documented() -> None:
    """The four traps the module docstring names, asserted rather than asserted-about.

    Each is a case where bare numpy/pandas gives an unusable answer and the wrapper
    gives a usable one. If any of these ever agrees with the naive call, the wrapper
    has stopped earning its place.

    The naive calls are invoked deliberately and some of them warn, so those lines
    are wrapped — the suite otherwise escalates ``RuntimeWarning`` to an error, which
    is itself the fourth trap.
    """

    def naive(call):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(call())

    # 1. Defaults disagree: numpy is population, pandas is sample.
    plain = np.array([1.0, 2.0, 3.0, 4.0])
    assert naive(lambda: np.std(plain)) != naive(lambda: pd.Series(plain).std())
    assert standard_deviation(pd.Series(plain)) == pytest.approx(
        naive(lambda: np.std(plain, ddof=1))
    )

    # 2. A missing value poisons np.std; the wrapper skips it.
    with_nan = pd.Series([1.0, 2.0, np.nan, 4.0])
    assert np.isnan(naive(lambda: np.std(with_nan.to_numpy(), ddof=1)))
    assert np.isfinite(standard_deviation(with_nan))

    # 3. pandas skips NaN but not inf; the wrapper excludes both.
    with_inf = pd.Series([1.0, 2.0, np.inf, 4.0])
    assert np.isnan(naive(with_inf.std))
    assert np.isfinite(standard_deviation(with_inf))
    assert standard_deviation(with_inf) == standard_deviation(pd.Series([1.0, 2.0, 4.0]))

    # 4. Too few points: numpy returns NaN *and warns*; the wrapper returns NaN
    #    silently, which is why it can be called from a loop over a ragged panel.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        np.std(np.array([1.0]), ddof=1)
    assert caught, "numpy is expected to warn here"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning from the wrapper fails the test
        assert np.isnan(variance(pd.Series([1.0]), ddof=1))
