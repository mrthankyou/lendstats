"""Rate-to-index conversion: the foundation. Hand-checked against closed forms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendstats.constants import DAYS_PER_YEAR
from lendstats.nav import (
    annualise_growth,
    daily_factor,
    log_returns,
    nav_index,
    to_daily_grid,
)


def _index(n: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=n, freq="D", name="date")


# ------------------------------------------------------------------ daily factor


def test_apy_convention_matches_closed_form() -> None:
    factor = float(daily_factor(pd.Series([0.05]), compounding="apy").iloc[0])
    assert factor == pytest.approx((1.05) ** (1 / 365))


def test_apr_convention_matches_closed_form() -> None:
    factor = float(daily_factor(pd.Series([0.05]), compounding="apr").iloc[0])
    assert factor == pytest.approx(1 + 0.05 / 365)


def test_apr_exceeds_apy_factor_for_positive_rates() -> None:
    apy = daily_factor(pd.Series([0.40]), compounding="apy").iloc[0]
    apr = daily_factor(pd.Series([0.40]), compounding="apr").iloc[0]
    assert apr > apy


def test_rate_at_or_below_minus_one_is_nan() -> None:
    factors = daily_factor(pd.Series([-1.0, -1.5, -0.5]))
    assert np.isnan(factors.iloc[0])
    assert np.isnan(factors.iloc[1])
    assert np.isfinite(factors.iloc[2])


def test_unknown_compounding_raises() -> None:
    with pytest.raises(ValueError, match="unknown compounding"):
        daily_factor(pd.Series([0.05]), compounding="continuous")  # type: ignore[arg-type]


# ------------------------------------------------------------------ nav index


def test_nav_starts_at_initial_and_is_non_anticipating() -> None:
    apy = pd.Series([0.10, 0.20, 0.30], index=_index(3))
    nav = nav_index(apy)
    assert float(nav.iloc[0]) == 1.0
    assert float(nav.iloc[1]) == pytest.approx(1.10 ** (1 / 365))
    assert float(nav.iloc[2]) == pytest.approx(1.10 ** (1 / 365) * 1.20 ** (1 / 365))
    # The last quoted rate has not earned anything yet.
    assert 0.30 not in {round(float(v), 8) for v in nav}


def test_nav_over_a_full_year_recovers_the_rate() -> None:
    apy = pd.Series(0.05, index=_index(366))
    nav = nav_index(apy)
    assert float(nav.iloc[-1]) == pytest.approx(1.05, rel=1e-9)


def test_nav_is_monotonic_for_non_negative_rates() -> None:
    rng = np.random.default_rng(7)
    apy = pd.Series(rng.uniform(0.0, 0.5, 500), index=_index(500))
    assert bool(nav_index(apy).is_monotonic_increasing)


def test_gap_policy_skip_treats_missing_days_as_zero_accrual() -> None:
    apy = pd.Series([0.10, np.nan, 0.10], index=_index(3))
    nav = nav_index(apy, gap_policy="skip")
    # No level is reported for the unobserved day, but the index resumes after it
    # with the gap contributing a factor of exactly 1.0.
    assert np.isnan(nav.iloc[1])
    assert float(nav.iloc[2]) == pytest.approx(1.10 ** (1 / 365))


def test_gap_policy_break_propagates_nan_forward() -> None:
    apy = pd.Series([0.10, np.nan, 0.10], index=_index(3))
    nav = nav_index(apy, gap_policy="break")
    assert np.isfinite(nav.iloc[0])
    assert np.isnan(nav.iloc[1])
    assert np.isnan(nav.iloc[2])


def test_unknown_gap_policy_raises() -> None:
    with pytest.raises(ValueError, match="unknown gap_policy"):
        nav_index(pd.Series([0.05], index=_index(1)), gap_policy="fudge")  # type: ignore[arg-type]


def test_empty_input_gives_empty_nav() -> None:
    assert nav_index(pd.Series(dtype="float64")).empty


# ------------------------------------------------------------------ returns


def test_log_returns_of_a_constant_rate_are_constant() -> None:
    nav = nav_index(pd.Series(0.05, index=_index(50)))
    returns = log_returns(nav).dropna()
    assert returns.std(ddof=1) == pytest.approx(0.0, abs=1e-15)
    assert float(returns.iloc[0]) == pytest.approx(np.log(1.05) / DAYS_PER_YEAR)


# ------------------------------------------------------------------ annualisation


def test_annualise_growth_closed_forms() -> None:
    assert annualise_growth(1.05, 365) == pytest.approx(0.05)
    assert annualise_growth(1.0, 30) == pytest.approx(0.0)
    assert annualise_growth(1.004, 30) == pytest.approx(1.004 ** (365 / 30) - 1)


@pytest.mark.parametrize(("growth", "days"), [(0.0, 30), (-1.0, 30), (1.05, 0), (np.nan, 30)])
def test_annualise_growth_guards(growth: float, days: float) -> None:
    assert np.isnan(annualise_growth(growth, days))


# ------------------------------------------------------------------ daily grid


def test_short_gap_is_forward_filled_long_gap_is_not() -> None:
    idx = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-10"])
    frame = pd.DataFrame({"apy_base": [0.05, 0.06, 0.07]}, index=idx)
    grid, gaps = to_daily_grid(frame, max_staleness_days=3)

    assert len(grid) == 10
    assert float(grid["apy_base"].loc["2024-01-02"]) == 0.05
    assert [g.length_days for g in gaps] == [6]
    assert gaps[0].start == pd.Timestamp("2024-01-04")
    assert gaps[0].end == pd.Timestamp("2024-01-09")
    assert bool(grid["apy_base"].loc["2024-01-04":"2024-01-09"].isna().all())


def test_a_long_gap_is_never_partially_filled() -> None:
    idx = pd.to_datetime(["2024-01-01", "2024-02-01"])
    frame = pd.DataFrame({"apy_base": [0.05, 0.06]}, index=idx)
    grid, gaps = to_daily_grid(frame, max_staleness_days=3)
    # Not even the first three days of the gap are filled.
    assert bool(grid["apy_base"].loc["2024-01-02":"2024-01-31"].isna().all())
    assert gaps[0].length_days == 30


def test_explicit_bounds_extend_the_grid() -> None:
    idx = pd.to_datetime(["2024-01-10", "2024-01-11"])
    frame = pd.DataFrame({"apy_base": [0.05, 0.06]}, index=idx)
    grid, _ = to_daily_grid(
        frame,
        max_staleness_days=3,
        start=pd.Timestamp("2024-01-01"),
        end=pd.Timestamp("2024-01-20"),
    )
    assert grid.index.min() == pd.Timestamp("2024-01-01")
    assert grid.index.max() == pd.Timestamp("2024-01-20")
    assert bool(grid["apy_base"].loc["2024-01-01":"2024-01-09"].isna().all())


def test_nothing_is_interpolated() -> None:
    idx = pd.to_datetime(["2024-01-01", "2024-01-05"])
    frame = pd.DataFrame({"apy_base": [0.02, 0.10]}, index=idx)
    grid, _ = to_daily_grid(frame, max_staleness_days=5)
    # Forward-filled at 0.02, never a value between 0.02 and 0.10.
    filled = grid["apy_base"].loc["2024-01-02":"2024-01-04"]
    assert set(filled.round(10)) == {0.02}


def test_grid_requires_a_datetime_index() -> None:
    with pytest.raises(TypeError, match="DatetimeIndex"):
        to_daily_grid(pd.DataFrame({"a": [1]}), max_staleness_days=3)


def test_empty_frame_round_trips() -> None:
    frame = pd.DataFrame({"a": pd.Series(dtype="float64")}, index=pd.DatetimeIndex([]))
    grid, gaps = to_daily_grid(frame, max_staleness_days=3)
    assert grid.empty
    assert gaps == []
