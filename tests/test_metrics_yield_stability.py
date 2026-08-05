"""Realised yield and stability metrics, checked against closed forms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendstats.constants import BPS_PER_UNIT, VOL_ANNUALISATION
from lendstats.metrics.stability import (
    apy_autocorrelation,
    apy_half_life,
    ar1_fit,
    max_yield_drawdown,
    rank_stability,
    rate_volatility,
    relative_yield_drawdown,
    return_volatility,
    yield_drawdown,
)
from lendstats.metrics.yield_ import (
    arithmetic_mean_apy,
    calendar_year_summary,
    geometric_mean_apy,
    mean_gap,
    realized_minus_quoted,
    realized_yield,
    rolling_realized_yield,
    yield_summary,
)
from lendstats.nav import nav_index


def _index(n: int, start: str = "2023-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", name="date")


# --------------------------------------------------------------------- yield


def test_realized_yield_recovers_a_constant_rate(flat_apy: pd.Series[float]) -> None:
    nav = nav_index(flat_apy)
    assert realized_yield(nav) == pytest.approx(0.05, rel=1e-9)
    assert realized_yield(nav, window=30) == pytest.approx(0.05, rel=1e-9)
    assert realized_yield(nav, window=365) == pytest.approx(0.05, rel=1e-9)


def test_geometric_mean_apy_equals_realized_yield_with_no_gaps() -> None:
    rng = np.random.default_rng(3)
    apy = pd.Series(rng.uniform(0.01, 0.15, 400), index=_index(400))
    nav = nav_index(apy)
    # The identity holds over the span the NAV actually covers, which excludes the
    # final quote (NAV is non-anticipating).
    assert geometric_mean_apy(apy.iloc[:-1]) == pytest.approx(realized_yield(nav), rel=1e-9)


def test_arithmetic_mean_never_below_geometric_and_gap_grows_with_volatility() -> None:
    calm = pd.Series([0.05, 0.051, 0.049] * 50, index=_index(150))
    wild = pd.Series([0.01, 0.09, 0.05] * 50, index=_index(150))
    assert mean_gap(calm) >= 0
    assert mean_gap(wild) > mean_gap(calm)
    assert arithmetic_mean_apy(wild) > geometric_mean_apy(wild)


def test_mean_gap_is_zero_for_a_constant_series(flat_apy: pd.Series[float]) -> None:
    assert mean_gap(flat_apy) == pytest.approx(0.0, abs=1e-12)


def test_geometric_mean_is_nan_below_minus_one_hundred_percent() -> None:
    assert np.isnan(geometric_mean_apy(pd.Series([-1.5, 0.05, 0.05])))


def test_realized_minus_quoted_is_negative_when_the_rate_decays() -> None:
    apy = pd.Series(np.linspace(0.20, 0.02, 200), index=_index(200))
    nav = nav_index(apy)
    assert realized_minus_quoted(nav, apy, window=90) < 0


def test_realized_minus_quoted_is_zero_for_a_constant_rate(
    flat_apy: pd.Series[float],
) -> None:
    nav = nav_index(flat_apy)
    assert realized_minus_quoted(nav, flat_apy, window=90) == pytest.approx(0.0, abs=1e-9)


def test_rolling_realized_yield_shape_and_values(flat_apy: pd.Series[float]) -> None:
    rolling = rolling_realized_yield(nav_index(flat_apy), 30)
    assert bool(rolling.iloc[:30].isna().all())
    assert float(rolling.iloc[-1]) == pytest.approx(0.05, rel=1e-9)


def test_rolling_window_must_be_positive(flat_apy: pd.Series[float]) -> None:
    with pytest.raises(ValueError, match="positive"):
        rolling_realized_yield(nav_index(flat_apy), 0)


def test_observed_basis_exceeds_calendar_basis_across_a_gap() -> None:
    apy = pd.Series(0.05, index=_index(120))
    apy.iloc[40:70] = np.nan
    nav = nav_index(apy, gap_policy="skip")
    calendar = realized_yield(nav, basis="calendar")
    observed = realized_yield(nav, basis="observed")
    assert calendar < observed
    assert observed == pytest.approx(0.05, rel=1e-6)


def test_unknown_basis_raises(flat_apy: pd.Series[float]) -> None:
    with pytest.raises(ValueError, match="unknown basis"):
        realized_yield(nav_index(flat_apy), basis="lunar")


def test_yield_summary_columns_and_index(flat_apy: pd.Series[float]) -> None:
    summary = yield_summary(nav_index(flat_apy), flat_apy, windows=(7, 30, 90))
    assert summary.index.tolist() == [7, 30, 90]
    assert set(summary.columns) == {
        "realized_yield",
        "quoted_apy_at_start",
        "realized_minus_quoted",
        "n_obs",
    }
    assert summary.loc[30, "realized_yield"] == pytest.approx(0.05, rel=1e-9)


def test_calendar_year_summary_splits_years(flat_apy: pd.Series[float]) -> None:
    summary = calendar_year_summary(nav_index(flat_apy), flat_apy)
    assert summary.index.tolist() == [2023, 2024]
    assert summary.loc[2023, "realized_yield"] == pytest.approx(0.05, rel=1e-6)
    assert 0 < summary.loc[2024, "coverage"] < 1


def test_calendar_year_summary_of_empty_input_has_the_right_columns() -> None:
    empty = pd.Series(dtype="float64", index=pd.DatetimeIndex([]))
    summary = calendar_year_summary(empty, empty)
    assert "realized_yield" in summary.columns
    assert summary.empty


# ----------------------------------------------------------------- stability


def test_rate_volatility_matches_hand_computation() -> None:
    apy = pd.Series([0.05, 0.06, 0.05, 0.06, 0.05])
    changes = apy.diff().dropna()
    result = rate_volatility(apy)
    assert result.bps_per_day == pytest.approx(float(changes.std(ddof=1)) * BPS_PER_UNIT)
    assert result.annualised_bps == pytest.approx(result.bps_per_day * VOL_ANNUALISATION)
    assert result.max_abs_change_bps == pytest.approx(100.0)
    assert result.n_obs == 4


def test_rate_volatility_of_a_constant_series_is_zero(flat_apy: pd.Series[float]) -> None:
    assert rate_volatility(flat_apy).bps_per_day == pytest.approx(0.0)


def test_return_volatility_is_far_smaller_than_rate_volatility() -> None:
    """The headline distinction: a wildly swinging rate still has a placid NAV."""
    rng = np.random.default_rng(11)
    apy = pd.Series(rng.uniform(0.02, 0.12, 600), index=_index(600))
    nav = nav_index(apy)
    assert return_volatility(nav) < 0.01
    assert rate_volatility(apy).annualised_bps > 100


def test_nav_drawdown_is_structurally_zero_but_yield_drawdown_is_not() -> None:
    """Why yield_drawdown exists at all."""
    rng = np.random.default_rng(5)
    apy = pd.Series(rng.uniform(0.01, 0.15, 400), index=_index(400))
    nav = nav_index(apy)
    naive_nav_drawdown = float((nav / nav.cummax() - 1.0).min())
    assert naive_nav_drawdown == pytest.approx(0.0)

    trailing = rolling_realized_yield(nav, 30)
    assert max_yield_drawdown(trailing).max_drawdown_abs < 0


def test_yield_drawdown_values_are_hand_checkable() -> None:
    series = pd.Series([0.10, 0.12, 0.06, 0.08], index=_index(4))
    frame = yield_drawdown(series)
    assert frame["drawdown_abs"].tolist() == pytest.approx([0.0, 0.0, -0.06, -0.04])
    assert frame["drawdown_rel"].iloc[2] == pytest.approx(-0.5)


def test_yield_drawdown_relative_is_nan_for_non_positive_peaks() -> None:
    frame = yield_drawdown(pd.Series([-0.01, -0.02, 0.0], index=_index(3)))
    assert bool(frame["drawdown_rel"].isna().all())


def test_max_yield_drawdown_dates_and_recovery() -> None:
    series = pd.Series([0.05, 0.10, 0.04, 0.06, 0.11], index=_index(5))
    summary = max_yield_drawdown(series)
    assert summary.max_drawdown_abs == pytest.approx(-0.06)
    assert summary.peak_date == pd.Timestamp("2023-01-02")
    assert summary.trough_date == pd.Timestamp("2023-01-03")
    assert summary.recovery_date == pd.Timestamp("2023-01-05")
    assert summary.days_to_recovery == 3


def test_max_yield_drawdown_reports_unrecovered() -> None:
    series = pd.Series([0.10, 0.02, 0.03], index=_index(3))
    assert max_yield_drawdown(series).recovery_date is None


def test_relative_drawdown_cancels_a_universe_wide_decline() -> None:
    pool = pd.Series(np.linspace(0.09, 0.04, 100), index=_index(100))
    benchmark = pd.Series(np.linspace(0.08, 0.03, 100), index=_index(100))
    absolute = max_yield_drawdown(pool).max_drawdown_abs
    relative = float(relative_yield_drawdown(pool, benchmark)["drawdown_abs"].min())
    assert absolute < -0.04
    assert relative == pytest.approx(0.0, abs=1e-12)


def test_ar1_recovers_a_known_phi_and_half_life(ou_apy: pd.Series[float]) -> None:
    fit = ar1_fit(ou_apy)
    assert fit.phi == pytest.approx(0.97, abs=0.02)
    assert fit.half_life_days == pytest.approx(-np.log(2) / np.log(0.97), rel=0.4)
    assert fit.long_run_mean == pytest.approx(0.05, abs=0.01)
    assert fit.r_squared > 0.8


def test_half_life_is_nan_for_a_constant_series(flat_apy: pd.Series[float]) -> None:
    assert np.isnan(apy_half_life(flat_apy))


def test_half_life_is_nan_for_a_random_walk() -> None:
    rng = np.random.default_rng(1)
    walk = pd.Series(np.cumsum(rng.normal(0, 0.001, 800)) + 0.05, index=_index(800))
    fit = ar1_fit(walk)
    assert fit.phi > 0.98
    # phi >= 1 gives NaN; phi just below 1 gives a very long half-life. Either way it
    # must never be negative or imaginary.
    assert np.isnan(fit.half_life_days) or fit.half_life_days > 30


def test_ar1_needs_ten_pairs() -> None:
    fit = ar1_fit(pd.Series([0.05, 0.06, 0.07]))
    assert np.isnan(fit.phi)
    assert fit.n_obs == 2


def test_autocorrelation_of_a_persistent_series_decays_with_lag(
    ou_apy: pd.Series[float],
) -> None:
    acf = apy_autocorrelation(ou_apy, lags=(1, 7, 30))
    assert acf[1] > acf[7] > acf[30]
    assert acf[1] > 0.9


def test_autocorrelation_is_nan_for_a_constant_series(flat_apy: pd.Series[float]) -> None:
    assert bool(apy_autocorrelation(flat_apy).isna().all())


def test_rank_stability_is_one_for_a_frozen_rank() -> None:
    ranks = pd.Series([1.0, 2.0] * 60, index=_index(120))
    result = rank_stability(ranks, horizons=(2,))
    assert result[2] == pytest.approx(1.0)


def test_rank_stability_is_nan_with_too_few_pairs() -> None:
    ranks = pd.Series([1.0, 2.0, 3.0], index=_index(3))
    assert np.isnan(rank_stability(ranks, horizons=(1,))[1])


# ------------------------------------------------------- regressions (audited)


def test_rolling_yield_looks_back_by_date_not_by_row_position() -> None:
    """Regression: a ragged index must not pair two far-apart observations.

    A positional ``shift(window)`` divides Jun-01 by Jan-01 and then annualises as if
    they were two days apart, producing ~44% from a series that grew 0.2% in total.
    """
    idx = pd.to_datetime(["2024-01-01", "2024-01-02", "2024-06-01", "2024-06-02"])
    nav = pd.Series([1.0, 1.001, 1.002, 1.003], index=idx)
    rolling = rolling_realized_yield(nav, 2)

    assert bool(rolling.isna().all()), "no date is two days after an observed date"


def test_rolling_yield_is_unchanged_on_a_contiguous_grid(
    flat_apy: pd.Series[float],
) -> None:
    """Control: the date-based lookback must agree with the positional one on a grid."""
    nav = nav_index(flat_apy)
    rolling = rolling_realized_yield(nav, 30)
    positional = (nav / nav.shift(30)) ** (365 / 30) - 1.0
    pd.testing.assert_series_equal(rolling, positional)


def test_rolling_yield_spans_a_gap_correctly() -> None:
    """A lookback that lands inside a gap is NaN; one that clears it is computed."""
    index = pd.date_range("2024-01-01", periods=120, freq="D")
    apy = pd.Series(0.05, index=index)
    apy.iloc[40:70] = np.nan
    nav = nav_index(apy, gap_policy="skip")
    rolling = rolling_realized_yield(nav, 30)

    assert np.isnan(rolling.loc["2024-02-20"])  # lookback lands in the gap
    assert np.isfinite(rolling.loc["2024-04-25"])  # both endpoints observed
