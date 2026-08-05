"""Composition (base vs reward) and data-quality metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendstats.metrics.composition import (
    MIN_DECAY_R2,
    base_floor,
    emission_decay,
    emission_half_life,
    rank_fragility,
    reward_share,
    reward_share_summary,
)
from lendstats.metrics.quality import (
    QualityReport,
    coverage,
    mad_outliers,
    quality_report,
    stale_days,
)
from lendstats.nav import GapRecord


def _index(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", name="date")


# ------------------------------------------------------------------ composition


def test_reward_share_is_the_documented_ratio() -> None:
    base = pd.Series([0.04, 0.02, 0.0])
    reward = pd.Series([0.01, 0.02, 0.0])
    share = reward_share(base, reward)
    assert share.iloc[0] == pytest.approx(0.2)
    assert share.iloc[1] == pytest.approx(0.5)
    assert np.isnan(share.iloc[2])  # zero total APY has no composition


def test_reward_share_summary_detects_a_downward_trend() -> None:
    n = 200
    base = pd.Series(0.04, index=_index(n))
    reward = pd.Series(np.linspace(0.06, 0.0, n), index=_index(n))
    summary = reward_share_summary(base, reward)
    assert summary.trend_per_day < 0
    assert summary.mean > summary.current
    assert summary.days_reward_positive == n - 1


def test_emission_decay_recovers_a_known_half_life() -> None:
    n = 180
    half_life = 60.0
    reward = pd.Series(0.10 * np.exp(-np.log(2) / half_life * np.arange(n)), index=_index(n))
    fit = emission_decay(reward)
    assert fit.reliable is True
    assert fit.half_life_days == pytest.approx(half_life, rel=1e-6)
    assert fit.r_squared > 0.999
    assert fit.implied_reward_apy_in_90d < float(reward.iloc[-1])
    assert emission_half_life(reward) == pytest.approx(half_life, rel=1e-6)


def test_emission_decay_suppresses_a_spurious_half_life() -> None:
    rng = np.random.default_rng(2)
    noisy = pd.Series(np.abs(rng.normal(0.05, 0.05, 200)) + 1e-4, index=_index(200))
    fit = emission_decay(noisy)
    assert fit.reliable is False
    assert np.isnan(emission_half_life(noisy))
    assert fit.r_squared < MIN_DECAY_R2 or fit.slope_per_day >= 0
    assert "spurious" in fit.note or "non-negative" in fit.note


def test_emission_decay_reports_rising_emissions_rather_than_a_half_life() -> None:
    rising = pd.Series(np.linspace(0.01, 0.10, 120), index=_index(120))
    fit = emission_decay(rising)
    assert fit.reliable is False
    assert np.isnan(fit.half_life_days)
    assert "non-negative" in fit.note


def test_emission_decay_needs_ten_positive_observations() -> None:
    fit = emission_decay(pd.Series([0.0] * 50 + [0.01] * 5, index=_index(55)))
    assert fit.reliable is False
    assert fit.n_obs == 5
    assert "fewer than 10" in fit.note


def test_emission_decay_window_restricts_the_fit() -> None:
    n = 400
    reward = pd.Series(0.10 * np.exp(-np.log(2) / 100 * np.arange(n)), index=_index(n))
    full = emission_decay(reward)
    windowed = emission_decay(reward, window=60)
    assert full.n_obs > windowed.n_obs
    assert windowed.half_life_days == pytest.approx(100.0, rel=1e-6)


def test_base_floor_percentiles() -> None:
    base = pd.Series(np.linspace(0.01, 0.11, 101), index=_index(101))
    floor = base_floor(base)
    assert floor.p05 == pytest.approx(0.015, abs=1e-6)
    assert floor.p50 == pytest.approx(0.06, abs=1e-6)
    assert floor.current == pytest.approx(0.11)
    assert floor.p05 <= floor.p25 <= floor.p50


def test_rank_fragility_is_positive_when_rewards_flatter_the_rank() -> None:
    total_rank = pd.Series([1.0, 1.0, 1.0], index=_index(3))
    base_rank = pd.Series([4.0, 4.0, 5.0], index=_index(3))
    frame = rank_fragility(total_rank, base_rank)
    assert frame["fragility"].tolist() == [3.0, 3.0, 4.0]


def test_rank_fragility_is_zero_when_rewards_are_irrelevant() -> None:
    ranks = pd.Series([2.0, 2.0], index=_index(2))
    assert rank_fragility(ranks, ranks)["fragility"].tolist() == [0.0, 0.0]


# --------------------------------------------------------------------- quality


def test_coverage_counts_observed_days_over_calendar_days() -> None:
    series = pd.Series([1.0, None, 3.0], index=_index(3))
    assert coverage(series) == pytest.approx(2 / 3)
    assert coverage(series, end=pd.Timestamp("2024-01-10")) == pytest.approx(2 / 10)


def test_stale_days_measures_distance_from_the_window_end() -> None:
    series = pd.Series([1.0, 2.0], index=_index(2))
    assert stale_days(series) == 0
    assert stale_days(series, end=pd.Timestamp("2024-01-31")) == 29
    assert stale_days(pd.Series(dtype="float64")) == 0


def test_mad_outliers_flags_a_single_spike_and_nothing_else() -> None:
    series = pd.Series([0.05] * 30 + [4.0] + [0.05] * 30, index=_index(61))
    flags = mad_outliers(series, window=15)
    assert bool(flags.iloc[30])
    assert int(flags.sum()) == 1


def test_mad_outliers_does_not_flag_a_sustained_regime_shift() -> None:
    series = pd.Series([0.02] * 60 + [0.09] * 60, index=_index(120))
    flags = mad_outliers(series, window=30, threshold=8.0)
    # A step that the rolling median follows is a regime change, not an artifact.
    assert int(flags.sum()) <= 2


def test_mad_outliers_returns_all_false_for_short_series() -> None:
    assert not mad_outliers(pd.Series([1.0, 2.0])).any()


def test_quality_report_fields() -> None:
    frame = pd.DataFrame(
        {"apy_base": [0.05, 0.05, np.nan, 0.05, 0.05], "available_usd": [1.0] * 5},
        index=_index(5),
    )
    frame.loc["2024-01-03", "available_usd"] = np.nan
    gaps = (GapRecord(pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-03"), 1),)
    report = quality_report(frame, key="demo", gaps=gaps)
    assert report.key == "demo"
    assert report.n_obs == 4
    assert report.n_days == 5
    assert report.coverage == pytest.approx(0.8)
    assert report.first_obs == pd.Timestamp("2024-01-01")
    assert report.last_obs == pd.Timestamp("2024-01-05")
    assert report.max_gap_days == 1
    assert report.fields["apy_base"] == 4


def test_quality_report_on_an_empty_frame_is_a_report_not_an_exception() -> None:
    report = quality_report(pd.DataFrame(), key="dead")
    assert report.n_obs == 0
    assert np.isnan(report.coverage)
    assert "no observations" in report.notes[0]


def test_quality_report_notes_low_coverage_and_staleness() -> None:
    index = pd.date_range("2024-01-01", periods=100, freq="D")
    values = pd.Series(np.nan, index=index)
    values.iloc[:20] = 0.05
    frame = pd.DataFrame({"apy_base": values})
    report = quality_report(frame, key="stale", max_staleness_days=3)
    joined = " ".join(report.notes)
    assert "coverage" in joined
    assert "deprecated" in joined


def test_quality_summary_row_is_flat_and_prefixed() -> None:
    frame = pd.DataFrame({"apy_base": [0.05] * 5}, index=_index(5))
    row = quality_report(frame, key="k").summary_row()
    assert set(row) == {
        "quality_n_obs",
        "quality_coverage",
        "quality_first_obs",
        "quality_last_obs",
        "quality_stale_days",
        "quality_n_gaps",
        "quality_max_gap_days",
        "quality_n_outliers",
    }


def test_quality_report_serialises_to_json() -> None:
    frame = pd.DataFrame({"apy_base": [0.05] * 5}, index=_index(5))
    report: QualityReport = quality_report(frame, key="k")
    payload = report.to_json()
    assert '"key": "k"' in payload
    assert "NaN" not in payload  # non-finite floats become null
