"""Utilisation, liquidity, tail and cross-section metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendstats.metrics.base import Provenance
from lendstats.metrics.crosssection import (
    correlation_matrix,
    cross_sectional_dispersion,
    cross_sectional_ranks,
    herfindahl,
    spread_summary,
    spread_vs_median,
)
from lendstats.metrics.liquidity import (
    available_liquidity,
    position_coverage,
    reflexivity,
    tvl_drawdown,
    tvl_dynamics,
)
from lendstats.metrics.tail import (
    extreme_influence,
    historical_cvar,
    historical_var,
    slice_periods,
    tail_risk,
    tail_table,
    top_k_concentration,
    top_k_table,
    worst_windows,
)
from lendstats.metrics.utilization import (
    reconstruct_utilization,
    spike_recovery,
    spike_recovery_summary,
    time_above,
    utilization_apy_correlation,
    utilization_levels,
    utilization_volatility,
)


def _index(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", name="date")


# ----------------------------------------------------------------- utilisation


def test_reconstruction_matches_the_documented_formula() -> None:
    net = pd.Series([30.0, 10.0, 0.0])
    borrowed = pd.Series([70.0, 90.0, 0.0])
    u = reconstruct_utilization(net, borrowed)
    assert u.iloc[0] == pytest.approx(0.70)
    assert u.iloc[1] == pytest.approx(0.90)
    assert np.isnan(u.iloc[2])  # zero supply is undefined, not idle


def test_reconstruction_rejects_negative_inputs() -> None:
    u = reconstruct_utilization(pd.Series([-5.0, 10.0]), pd.Series([50.0, -1.0]))
    assert bool(u.isna().all())


def test_reconstruction_is_always_inside_the_unit_interval() -> None:
    rng = np.random.default_rng(4)
    net = pd.Series(rng.uniform(0, 1e6, 500))
    borrowed = pd.Series(rng.uniform(0, 1e6, 500))
    u = reconstruct_utilization(net, borrowed).dropna()
    assert float(u.min()) >= 0.0
    assert float(u.max()) <= 1.0


def test_levels_and_volatility_carry_provenance() -> None:
    u = pd.Series(np.linspace(0.5, 0.95, 100), index=_index(100))
    aggregate = Provenance.aggregate()
    levels = utilization_levels(u, provenance=aggregate)
    assert levels.provenance.is_approximation is True
    assert levels.provenance.granularity == "protocol_chain_asset_aggregate"
    assert levels.current == pytest.approx(0.95)
    assert levels.p05 < levels.p50 < levels.p95

    pool_level = Provenance()
    vol = utilization_volatility(u, provenance=pool_level)
    assert vol.provenance.granularity == "pool"
    assert vol.daily_change_std == pytest.approx(0.0, abs=1e-12)


def test_time_above_counts_days_and_longest_run() -> None:
    u = pd.Series([0.5] * 10 + [0.97] * 5 + [0.5] * 5 + [0.99] * 2, index=_index(22))
    table = time_above(u, (0.95,))
    assert table.loc[0.95, "n_days"] == 7
    assert table.loc[0.95, "fraction_of_days"] == pytest.approx(7 / 22)
    assert table.loc[0.95, "longest_run_days"] == 5
    assert table.loc[0.95, "n_excursions"] == 2


def test_spike_recovery_reports_every_excursion() -> None:
    u = pd.Series([0.5] * 3 + [0.97] * 4 + [0.5] * 3 + [0.99] * 2, index=_index(12))
    excursions = spike_recovery(u, threshold=0.95)
    assert len(excursions) == 2
    assert excursions.loc[0, "days_above"] == 4
    assert bool(excursions.loc[0, "recovered"]) is True
    assert bool(excursions.loc[1, "recovered"]) is False  # still above at the sample end

    summary = spike_recovery_summary(u, threshold=0.95)
    assert summary["n_excursions"] == 2
    assert summary["max_days"] == 4
    assert summary["n_unrecovered"] == 1
    assert summary["is_approximation"] is True


def test_spike_summary_distinguishes_zero_excursions_from_zero_days() -> None:
    calm = pd.Series([0.5] * 50, index=_index(50))
    summary = spike_recovery_summary(calm, threshold=0.95)
    assert summary["n_excursions"] == 0
    assert np.isnan(summary["median_days"])


def test_utilisation_apy_correlation_is_strong_for_a_clean_rate_curve() -> None:
    rng = np.random.default_rng(9)
    u = pd.Series(np.clip(rng.uniform(0.4, 0.98, 400), 0, 1), index=_index(400))
    apy = 0.02 + 0.15 * (u**3) + pd.Series(rng.normal(0, 0.001, 400), index=u.index)
    result = utilization_apy_correlation(u, apy)
    assert result.pearson_level > 0.7
    assert "strongly positive" in result.interpretation


def test_utilisation_apy_correlation_flags_a_weak_relationship() -> None:
    rng = np.random.default_rng(10)
    u = pd.Series(rng.uniform(0.4, 0.9, 300), index=_index(300))
    apy = pd.Series(rng.uniform(0.02, 0.08, 300), index=_index(300))
    result = utilization_apy_correlation(u, apy)
    assert abs(result.pearson_level) < 0.3
    assert "granularity" in result.interpretation


def test_utilisation_correlation_needs_ten_observations() -> None:
    result = utilization_apy_correlation(pd.Series([0.5] * 5), pd.Series([0.05] * 5))
    assert np.isnan(result.pearson_level)
    assert "insufficient" in result.interpretation


# ------------------------------------------------------------------ liquidity


def test_available_liquidity_percentiles_and_min_date() -> None:
    avail = pd.Series([100.0, 50.0, 20.0, 80.0], index=_index(4))
    result = available_liquidity(avail)
    assert result.current == pytest.approx(80.0)
    assert result.minimum == pytest.approx(20.0)
    assert result.min_date == pd.Timestamp("2024-01-03")


def test_position_coverage_ratios_and_exceedances() -> None:
    avail = pd.Series([100.0, 50.0, 20.0], index=_index(3))
    cov = position_coverage(avail, 10.0, thresholds=(0.25, 0.5))
    assert cov.max_ratio == pytest.approx(0.5)
    assert cov.worst_date == pd.Timestamp("2024-01-03")
    assert cov.exceedances["0.25"]["n_days"] == 1
    assert cov.exceedances["0.5"]["n_days"] == 0


def test_position_coverage_rejects_a_non_positive_notional() -> None:
    avail = pd.Series([100.0, 50.0, 20.0], index=_index(3))
    assert np.isnan(position_coverage(avail, 0.0).max_ratio)


def test_tvl_drawdown_is_a_real_decline_not_an_artifact() -> None:
    tvl = pd.Series([100.0, 120.0, 60.0, 90.0], index=_index(4))
    frame = tvl_drawdown(tvl)
    assert frame["drawdown"].tolist() == pytest.approx([0.0, 0.0, -0.5, -0.25])


def test_tvl_dynamics_finds_the_worst_outflows_with_dates() -> None:
    values = [100.0] * 10 + [40.0] + [45.0] * 10
    tvl = pd.Series(values, index=_index(21))
    dynamics = tvl_dynamics(tvl)
    assert dynamics.worst_1d_outflow == pytest.approx(-0.6)
    assert dynamics.worst_1d_date == pd.Timestamp("2024-01-11")
    assert dynamics.max_drawdown == pytest.approx(-0.6)
    assert dynamics.max_drawdown_trough_date == pd.Timestamp("2024-01-11")


def test_reflexivity_detects_yield_leading_flows() -> None:
    rng = np.random.default_rng(6)
    n = 400
    d_apy = rng.normal(0, 0.002, n)
    # Flows follow the rate move with a three-day lag.
    d_tvl = np.zeros(n)
    d_tvl[3:] = 5.0 * d_apy[:-3] + rng.normal(0, 0.0005, n - 3)
    apy = pd.Series(0.05 + np.cumsum(d_apy) * 0.1, index=_index(n))
    tvl = pd.Series(1e6 * np.exp(np.cumsum(d_tvl)), index=_index(n))
    result = reflexivity(tvl, apy)
    assert result.best_apy_lead_days == 3
    assert result.dominant_direction == "apy_leads_tvl"


def test_reflexivity_needs_twenty_observations() -> None:
    tvl = pd.Series([1.0, 2.0, 3.0], index=_index(3))
    apy = pd.Series([0.05, 0.06, 0.07], index=_index(3))
    assert reflexivity(tvl, apy).dominant_direction == "insufficient data"


# ----------------------------------------------------------------------- tail


def test_var_is_the_empirical_quantile_in_returns_orientation() -> None:
    series = pd.Series(np.linspace(-0.10, 0.10, 101))
    assert historical_var(series, level=0.95) == pytest.approx(float(series.quantile(0.05)))
    assert historical_var(series, level=0.95) < 0


def test_cvar_never_exceeds_var() -> None:
    rng = np.random.default_rng(12)
    series = pd.Series(rng.standard_t(3, 2000) / 100)
    for level in (0.90, 0.95, 0.99):
        assert historical_cvar(series, level=level) <= historical_var(series, level=level)


def test_tail_risk_reports_the_tail_count() -> None:
    series = pd.Series(np.linspace(-0.10, 0.10, 200), index=_index(200))
    result = tail_risk(series, level=0.99)
    assert result.n_obs == 200
    assert 1 <= result.n_tail <= 4
    assert result.worst == pytest.approx(-0.10)
    assert result.worst_date == pd.Timestamp("2024-01-01")


def test_tail_table_indexes_by_level() -> None:
    series = pd.Series(np.linspace(-0.10, 0.10, 200), index=_index(200))
    table = tail_table(series, levels=(0.95, 0.99))
    assert table.index.tolist() == [0.95, 0.99]
    assert table.loc[0.99, "var"] <= table.loc[0.95, "var"]


def test_var_needs_three_observations() -> None:
    assert np.isnan(historical_var(pd.Series([0.1, 0.2])))
    assert np.isnan(historical_var(pd.Series([0.1, 0.2, 0.3]), level=1.5))


def test_worst_windows_are_non_overlapping_by_default() -> None:
    values = [100.0] * 10 + [50.0] + [100.0] * 10 + [40.0] + [100.0] * 10
    series = pd.Series(values, index=_index(32))
    worst = worst_windows(series, window=1, n=2)
    assert len(worst) == 2
    assert worst["value"].iloc[0] == pytest.approx(-0.6)
    assert worst["rank"].tolist() == [1, 2]


def test_worst_windows_direction_max_for_utilisation() -> None:
    u = pd.Series([0.5] * 20 + [0.99] * 7 + [0.5] * 20, index=_index(47))
    worst = worst_windows(u, window=7, n=1, aggregate="mean", direction="max")
    assert worst["value"].iloc[0] == pytest.approx(0.99)


def test_worst_windows_validates_inputs() -> None:
    series = pd.Series([1.0, 2.0, 3.0], index=_index(3))
    with pytest.raises(ValueError, match="positive"):
        worst_windows(series, window=0)
    with pytest.raises(ValueError, match="unknown aggregate"):
        worst_windows(series, window=1, aggregate="median")  # type: ignore[arg-type]
    assert worst_windows(series, window=10).empty


def test_slice_periods_are_disjoint_and_contiguous() -> None:
    slices = slice_periods("k", "L", "2024-03-10", "2024-03-13", pad_days=7)
    assert slices.pre == (pd.Timestamp("2024-03-03"), pd.Timestamp("2024-03-09"))
    assert slices.during == (pd.Timestamp("2024-03-10"), pd.Timestamp("2024-03-13"))
    assert slices.post == (pd.Timestamp("2024-03-14"), pd.Timestamp("2024-03-20"))


# ------------------------------------------------------- concentration / influence


def test_uniform_series_has_ratio_one() -> None:
    """Interchangeable days hold exactly their equal share, by construction."""
    flat = pd.Series([0.001] * 100, index=_index(100))
    result = top_k_concentration(flat, k=10)
    assert result.share == pytest.approx(0.10)
    assert result.expected_share == pytest.approx(0.10)
    assert result.ratio == pytest.approx(1.0)
    assert result.total == pytest.approx(0.1)


def test_single_spike_carries_the_whole_total() -> None:
    spiky = pd.Series([0.0] * 99 + [1.0], index=_index(100))
    result = top_k_concentration(spiky, k=1)
    assert result.share == pytest.approx(1.0)
    assert result.ratio == pytest.approx(100.0)
    assert result.dates == (pd.Timestamp("2024-01-01") + pd.Timedelta(days=99),)


def test_concentration_is_nan_on_mixed_signs() -> None:
    """A share of a total is undefined once the parts can cancel."""
    mixed = pd.Series([1.0, -1.0, 2.0, 3.0], index=_index(4))
    result = top_k_concentration(mixed, k=2)
    assert np.isnan(result.share)
    assert np.isnan(result.ratio)
    assert result.dates == ()
    assert result.n_obs == 4


def test_concentration_is_nan_on_a_zero_total() -> None:
    assert np.isnan(top_k_concentration(pd.Series([0.0] * 10), k=3).share)


def test_concentration_clamps_k_and_needs_three_observations() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0], index=_index(4))
    assert top_k_concentration(series, k=99).k == 4
    assert top_k_concentration(series, k=99).share == pytest.approx(1.0)
    assert np.isnan(top_k_concentration(series, k=0).share)
    assert np.isnan(top_k_concentration(pd.Series([1.0, 2.0]), k=1).share)


def test_share_is_monotone_in_k() -> None:
    rng = np.random.default_rng(4)
    series = pd.Series(np.abs(rng.standard_t(3, 500)), index=_index(500))
    table = top_k_table(series, ks=(1, 5, 10, 20))
    assert table.index.tolist() == [1, 5, 10, 20]
    assert table["share"].is_monotonic_increasing
    assert (table["ratio"] > 1.0).all()


def test_fat_tails_concentrate_more_than_thin_ones() -> None:
    """The whole point: a fat-tailed sample puts more of its total in few days."""
    rng = np.random.default_rng(7)
    n = 2000
    thin = pd.Series(np.abs(rng.normal(size=n)), index=_index(n))
    fat = pd.Series(np.abs(rng.standard_t(1.5, n)), index=_index(n))
    assert top_k_concentration(fat, k=10).ratio > top_k_concentration(thin, k=10).ratio


def test_extreme_influence_removes_the_largest_by_magnitude() -> None:
    series = pd.Series([1.0, -1.0, 2.0, -9.0, 1.0, 0.5], index=_index(6))
    result = extreme_influence(series, statistic="std", k=1)
    assert result.dropped_values == (-9.0,)
    assert result.dropped_dates == (pd.Timestamp("2024-01-04"),)
    assert result.reduced < result.full
    assert result.delta == pytest.approx(result.reduced - result.full)
    assert result.relative == pytest.approx(result.delta / abs(result.full))
    assert result.n_obs == 6


def test_extreme_influence_direction_selects_the_right_end() -> None:
    series = pd.Series([1.0, -9.0, 2.0, 8.0, 1.0, 0.5], index=_index(6))
    assert extreme_influence(series, direction="abs", k=1).dropped_values == (-9.0,)
    assert extreme_influence(series, direction="max", k=1).dropped_values == (8.0,)
    assert extreme_influence(series, direction="min", k=1).dropped_values == (-9.0,)


def test_a_single_day_can_own_the_whole_mean() -> None:
    series = pd.Series([0.0] * 99 + [100.0], index=_index(100))
    result = extreme_influence(series, statistic="mean", k=1)
    assert result.full == pytest.approx(1.0)
    assert result.reduced == pytest.approx(0.0)
    assert result.relative == pytest.approx(-1.0)


def test_extreme_influence_accepts_a_callable() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 40.0], index=_index(4))
    result = extreme_influence(series, statistic=lambda s: float(s.max()), k=1)
    assert result.full == pytest.approx(40.0)
    assert result.reduced == pytest.approx(3.0)
    assert result.statistic in {"<lambda>", "custom"}


def test_extreme_influence_needs_a_usable_remainder() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0], index=_index(4))
    assert np.isnan(extreme_influence(series, k=2).full)
    assert np.isnan(extreme_influence(series, k=0).full)
    assert extreme_influence(series, k=1).n_obs == 4


def test_extreme_influence_relative_is_nan_on_a_zero_statistic() -> None:
    series = pd.Series([-1.0, 0.0, 1.0, 0.0, 0.0], index=_index(5))
    result = extreme_influence(series, statistic="sum", k=1)
    assert result.full == pytest.approx(0.0)
    assert np.isnan(result.relative)


def test_extreme_influence_validates_inputs() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=_index(5))
    with pytest.raises(ValueError, match="unknown statistic"):
        extreme_influence(series, statistic="median")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="unknown direction"):
        extreme_influence(series, direction="both")  # type: ignore[arg-type]


def test_duplicate_index_labels_drop_exactly_k() -> None:
    """Positional deletion, so a repeated date cannot silently remove extra rows."""
    index = pd.DatetimeIndex(["2024-01-01"] * 6)
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 99.0], index=index)
    result = extreme_influence(series, statistic="sum", k=1)
    assert result.full == pytest.approx(114.0)
    assert result.reduced == pytest.approx(15.0)


# ------------------------------------------------------------------ cross-section


def _wide() -> pd.DataFrame:
    rng = np.random.default_rng(15)
    index = _index(200)
    common = rng.normal(0, 0.001, 200)
    return pd.DataFrame(
        {
            "a": 0.05 + np.cumsum(common),
            "b": 0.06 + np.cumsum(common),  # perfectly co-moving with a
            "c": 0.04 + np.cumsum(rng.normal(0, 0.001, 200)),
        },
        index=index,
    )


def test_correlation_matrix_on_changes_finds_comovement() -> None:
    matrix = correlation_matrix(_wide(), differenced=True)
    assert matrix.loc["a", "b"] == pytest.approx(1.0)
    assert abs(matrix.loc["a", "c"]) < 0.3
    assert matrix.shape == (3, 3)


def test_correlation_matrix_respects_min_overlap() -> None:
    frame = _wide().iloc[:20]
    matrix = correlation_matrix(frame, min_overlap=30)
    assert bool(matrix.isna().all().all())


def test_ranks_put_the_highest_yield_first() -> None:
    frame = pd.DataFrame({"a": [0.05], "b": [0.09], "c": [0.01]}, index=_index(1))
    ranks = cross_sectional_ranks(frame)
    assert ranks.loc[ranks.index[0]].tolist() == [2.0, 1.0, 3.0]


def test_spread_vs_median_is_zero_for_the_median_market() -> None:
    frame = pd.DataFrame({"a": [0.05], "b": [0.09], "c": [0.01]}, index=_index(1))
    spread = spread_vs_median(frame)
    assert spread.loc[spread.index[0], "a"] == pytest.approx(0.0)
    assert spread.loc[spread.index[0], "b"] == pytest.approx(0.04)


def test_spread_summary_reports_universe_size() -> None:
    summary = spread_summary(_wide(), "a")
    assert summary.universe_size == 3
    assert summary.key == "a"
    assert 0.0 <= summary.fraction_above_median <= 1.0
    with pytest.raises(KeyError, match="not in the panel"):
        spread_summary(_wide(), "zzz")


def test_dispersion_tracks_market_count() -> None:
    frame = _wide().copy()
    frame.loc[frame.index[:50], "c"] = np.nan
    dispersion = cross_sectional_dispersion(frame)
    assert dispersion.loc[dispersion.index[0], "n_markets"] == 2
    assert dispersion.loc[dispersion.index[-1], "n_markets"] == 3
    assert (dispersion["iqr"] >= 0).all()


def test_herfindahl_closed_forms() -> None:
    even = pd.DataFrame({"a": [50.0], "b": [50.0]}, index=_index(1))
    result = herfindahl(even)
    assert result.hhi == pytest.approx(0.5)
    assert result.effective_n == pytest.approx(2.0)

    concentrated = pd.DataFrame({"a": [99.0], "b": [1.0]}, index=_index(1))
    other = herfindahl(concentrated)
    assert other.hhi > 0.9
    assert other.largest_key == "a"
    assert "configured universe only" in other.note


def test_herfindahl_handles_an_empty_or_zero_panel() -> None:
    assert np.isnan(herfindahl(pd.DataFrame()).hhi)
    zero = pd.DataFrame({"a": [0.0], "b": [0.0]}, index=_index(1))
    assert np.isnan(herfindahl(zero).hhi)


def test_worst_window_dates_match_the_rows_actually_aggregated() -> None:
    """Regression: the reported span must equal what the aggregate read.

    A rolling mean over ``window`` observations labelled at its right edge spans
    ``window - 1`` days, not ``window``; a change over ``window`` days spans two
    endpoints ``window`` days apart.
    """
    series = pd.Series(1.0, index=_index(20))
    series.iloc[10:13] = 0.0  # exactly three low days: Jan 11, 12, 13

    mean_window = worst_windows(series, window=3, n=1, aggregate="mean", direction="min")
    assert mean_window.loc[0, "end"] == pd.Timestamp("2024-01-13")
    assert mean_window.loc[0, "start"] == pd.Timestamp("2024-01-11")
    span = (mean_window.loc[0, "end"] - mean_window.loc[0, "start"]).days + 1
    assert span == 3

    change_window = worst_windows(series, window=3, n=1, aggregate="change", direction="min")
    end = change_window.loc[0, "end"]
    assert (end - change_window.loc[0, "start"]).days == 3
