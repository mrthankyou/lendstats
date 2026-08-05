"""Golden-file tests.

Two parts.

**Part A - closed forms.** A synthetic 90-day pool whose construction makes every
metric solvable in closed form. Each assertion states the algebra it is checking, so
a failure tells you which identity broke rather than that a number moved. The full
derivation is written out in ``docs/golden_derivation.md``.

The pool::

    days  1-45 : apyBase = 4%,  net = 20e6, borrowed = 80e6  -> U = 0.80
    days 46-90 : apyBase = 8%,  net =  5e6, borrowed = 95e6  -> U = 0.95
    all days   : apyReward = 10% * exp(-ln2/30 * t)          -> half-life exactly 30d

**Part B - regression snapshot.** ``describe()`` over a fixed 90-day window of the
frozen real fixtures, compared against a checked-in JSON. This catches unintended
changes to any metric on real data. Regenerate deliberately with::

    python scripts/write_golden.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lendstats.metrics.composition import base_floor, emission_decay, reward_share
from lendstats.metrics.liquidity import position_coverage, tvl_dynamics
from lendstats.metrics.stability import rate_volatility, return_volatility
from lendstats.metrics.utilization import (
    reconstruct_utilization,
    time_above,
    utilization_apy_correlation,
    utilization_levels,
)
from lendstats.metrics.yield_ import (
    arithmetic_mean_apy,
    geometric_mean_apy,
    mean_gap,
    realized_yield,
)
from lendstats.nav import nav_index
from lendstats.panel import PoolPanel

N_DAYS = 90
HALF = 45
RATE_LOW = 0.04
RATE_HIGH = 0.08
REWARD_START = 0.10
REWARD_HALF_LIFE = 30.0
NET_LOW, NET_HIGH = 5e6, 20e6
BORROWED_LOW, BORROWED_HIGH = 80e6, 95e6

GOLDEN_DIR = Path(__file__).parent / "golden"
GOLDEN_SNAPSHOT = GOLDEN_DIR / "describe_90d.json"
# Chosen so that *every* fixture market is fully covered — including the two
# isolated-market pools, which listed most recently. A window that predates a
# market makes its row all-NaN and weakens the guard.
GOLDEN_START = "2026-01-01"
GOLDEN_END = "2026-03-31"


@pytest.fixture
def synthetic() -> pd.DataFrame:
    """The 90-day pool described in the module docstring."""
    index = pd.date_range("2024-01-01", periods=N_DAYS, freq="D", name="date")
    t = np.arange(N_DAYS, dtype="float64")
    apy_base = np.where(t < HALF, RATE_LOW, RATE_HIGH)
    apy_reward = REWARD_START * np.exp(-math.log(2) / REWARD_HALF_LIFE * t)
    net = np.where(t < HALF, NET_HIGH, NET_LOW)
    borrowed = np.where(t < HALF, BORROWED_LOW, BORROWED_HIGH)
    return pd.DataFrame(
        {
            "apy_base": apy_base,
            "apy_reward": apy_reward,
            "available_usd": net,
            "net_usd": net,
            "borrowed_usd": borrowed,
        },
        index=index,
    )


# ============================================================ Part A: closed forms


def test_arithmetic_mean_apy_is_the_midpoint(synthetic: pd.DataFrame) -> None:
    """45 days at 4% and 45 days at 8% average to exactly 6%."""
    assert arithmetic_mean_apy(synthetic["apy_base"]) == pytest.approx(0.06)


def test_geometric_mean_apy_equals_the_log_average(synthetic: pd.DataFrame) -> None:
    """exp((45 ln 1.04 + 45 ln 1.08) / 90) - 1."""
    expected = math.exp((HALF * math.log(1.04) + HALF * math.log(1.08)) / N_DAYS) - 1.0
    assert geometric_mean_apy(synthetic["apy_base"]) == pytest.approx(expected, rel=1e-12)
    assert expected < 0.06  # Jensen: the geometric mean is the smaller one


def test_mean_gap_equals_arithmetic_minus_geometric(synthetic: pd.DataFrame) -> None:
    expected = 0.06 - (math.exp((HALF * math.log(1.04) + HALF * math.log(1.08)) / N_DAYS) - 1.0)
    assert mean_gap(synthetic["apy_base"]) == pytest.approx(expected, rel=1e-12)
    # Second-order approximation: Var / (2 (1 + mean)). Var of a two-point 4%/8%
    # distribution is 0.02**2 = 4e-4 (population), so the gap is about 1.9 bps.
    assert expected == pytest.approx(4e-4 / (2 * 1.06), rel=0.02)


def test_realized_yield_matches_the_nav_product(synthetic: pd.DataFrame) -> None:
    """NAV_90 uses the 89 factors before the last day: 45 at 4% and 44 at 8%."""
    nav = nav_index(synthetic["apy_base"])
    growth = 1.04 ** (HALF / 365) * 1.08 ** ((N_DAYS - HALF - 1) / 365)
    assert float(nav.iloc[-1]) == pytest.approx(growth, rel=1e-12)
    expected = growth ** (365 / (N_DAYS - 1)) - 1.0
    assert realized_yield(nav) == pytest.approx(expected, rel=1e-12)


def test_rate_volatility_of_a_single_step(synthetic: pd.DataFrame) -> None:
    """89 daily differences: 88 zeros and one +0.04. std with ddof=1 is closed form."""
    n = N_DAYS - 1
    mean = 0.04 / n
    variance = ((0.04 - mean) ** 2 + (n - 1) * mean**2) / (n - 1)
    result = rate_volatility(synthetic["apy_base"])
    assert result.n_obs == n
    assert result.bps_per_day == pytest.approx(math.sqrt(variance) * 10_000, rel=1e-12)
    assert result.max_abs_change_bps == pytest.approx(400.0)
    assert result.mean_abs_change_bps == pytest.approx(0.04 / n * 10_000)


def test_return_volatility_is_two_orders_smaller_than_rate_volatility(
    synthetic: pd.DataFrame,
) -> None:
    """The headline distinction, on a case with hand-checkable inputs.

    Daily log returns are ln(1.04)/365 on 45 days and ln(1.08)/365 on 44 - a spread
    of about 8e-5 - so annualised return volatility is a few tens of basis points
    while rate volatility is hundreds.
    """
    nav = nav_index(synthetic["apy_base"])
    assert return_volatility(nav) < 0.01
    assert rate_volatility(synthetic["apy_base"]).annualised_bps > 50


def test_emission_half_life_is_exactly_thirty_days(synthetic: pd.DataFrame) -> None:
    """log(reward) is exactly linear with slope -ln(2)/30, so the fit is exact."""
    fit = emission_decay(synthetic["apy_reward"])
    assert fit.reliable is True
    assert fit.half_life_days == pytest.approx(REWARD_HALF_LIFE, rel=1e-9)
    assert fit.slope_per_day == pytest.approx(-math.log(2) / REWARD_HALF_LIFE, rel=1e-9)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)
    expected_90 = REWARD_START * math.exp(-math.log(2) / 30 * (N_DAYS - 1 + 90))
    assert fit.implied_reward_apy_in_90d == pytest.approx(expected_90, rel=1e-9)


def test_reward_share_at_the_endpoints(synthetic: pd.DataFrame) -> None:
    """Day 1: 0.10 / (0.04 + 0.10) = 5/7. Day 90: reward has decayed ~8 half-lives."""
    share = reward_share(synthetic["apy_base"], synthetic["apy_reward"])
    assert float(share.iloc[0]) == pytest.approx(0.10 / 0.14, rel=1e-12)
    last_reward = REWARD_START * math.exp(-math.log(2) / 30 * (N_DAYS - 1))
    assert float(share.iloc[-1]) == pytest.approx(
        last_reward / (RATE_HIGH + last_reward), rel=1e-12
    )


def test_base_floor_percentiles_of_a_two_point_distribution(synthetic: pd.DataFrame) -> None:
    """With 45 values at 4% and 45 at 8%, p05 and p25 sit at 4% and p50 interpolates."""
    floor = base_floor(synthetic["apy_base"])
    assert floor.p05 == pytest.approx(RATE_LOW)
    assert floor.p25 == pytest.approx(RATE_LOW)
    assert floor.p50 == pytest.approx(0.06)
    assert floor.current == pytest.approx(RATE_HIGH)


def test_utilisation_levels_are_exact(synthetic: pd.DataFrame) -> None:
    """U = 80/100 = 0.80 for 45 days, then 95/100 = 0.95 for 45 days."""
    u = reconstruct_utilization(synthetic["net_usd"], synthetic["borrowed_usd"])
    assert float(u.iloc[0]) == pytest.approx(0.80)
    assert float(u.iloc[-1]) == pytest.approx(0.95)

    levels = utilization_levels(u)
    assert levels.mean == pytest.approx(0.875)
    assert levels.p50 == pytest.approx(0.875)
    assert levels.minimum == pytest.approx(0.80)
    assert levels.maximum == pytest.approx(0.95)


def test_time_above_thresholds_are_exact(synthetic: pd.DataFrame) -> None:
    """Exactly the second half of the sample sits above 0.90, as one unbroken run."""
    u = reconstruct_utilization(synthetic["net_usd"], synthetic["borrowed_usd"])
    table = time_above(u, (0.90, 0.98))
    assert table.loc[0.90, "fraction_of_days"] == pytest.approx(0.5)
    assert table.loc[0.90, "n_days"] == HALF
    assert table.loc[0.90, "longest_run_days"] == HALF
    assert table.loc[0.90, "n_excursions"] == 1
    assert table.loc[0.98, "n_days"] == 0


def test_utilisation_apy_correlation_is_exactly_one(synthetic: pd.DataFrame) -> None:
    """Both series are the same two-level step function, so Pearson r = 1 exactly."""
    u = reconstruct_utilization(synthetic["net_usd"], synthetic["borrowed_usd"])
    result = utilization_apy_correlation(u, synthetic["apy_base"])
    assert result.pearson_level == pytest.approx(1.0)
    assert result.spearman_level == pytest.approx(1.0)
    assert "strongly positive" in result.interpretation


def test_tvl_dynamics_of_a_single_cliff(synthetic: pd.DataFrame) -> None:
    """Net TVL falls 20e6 -> 5e6 on day 46: a 75% one-day outflow and drawdown."""
    dynamics = tvl_dynamics(synthetic["available_usd"])
    assert dynamics.worst_1d_outflow == pytest.approx(-0.75)
    assert dynamics.worst_1d_date == pd.Timestamp("2024-02-15")
    assert dynamics.max_drawdown == pytest.approx(-0.75)
    assert dynamics.worst_7d_outflow == pytest.approx(-0.75)


def test_position_coverage_closed_form(synthetic: pd.DataFrame) -> None:
    """A $5m position is 25% of 20e6 and 100% of 5e6."""
    coverage = position_coverage(synthetic["available_usd"], 5e6, thresholds=(0.25, 0.99))
    assert coverage.median_ratio == pytest.approx(0.625)  # midpoint of 0.25 and 1.00
    assert coverage.max_ratio == pytest.approx(1.0)
    assert coverage.exceedances["0.25"]["n_days"] == HALF
    assert coverage.exceedances["0.99"]["n_days"] == HALF


# ====================================================== Part B: regression snapshot


def test_describe_snapshot_matches_the_golden_file(panel: PoolPanel) -> None:
    """Guard every metric on real data against unintended change.

    A failure here is not automatically a bug - it means a number moved. Read the
    diff, decide whether the change is intended, and only then regenerate with
    ``python scripts/write_golden.py``.
    """
    if not GOLDEN_SNAPSHOT.exists():  # pragma: no cover - first-run bootstrap
        pytest.skip(f"{GOLDEN_SNAPSHOT} not generated; run scripts/write_golden.py")

    expected = json.loads(GOLDEN_SNAPSHOT.read_text(encoding="utf-8"))
    actual = _snapshot(panel)

    assert set(actual) == set(expected), "the set of markets in the snapshot changed"
    for key, columns in expected.items():
        assert set(actual[key]) == set(columns), f"columns changed for {key}"
        for column, value in columns.items():
            got = actual[key][column]
            if isinstance(value, float) and isinstance(got, float):
                assert got == pytest.approx(value, rel=1e-9, abs=1e-12), f"{key}.{column}"
            else:
                assert got == value, f"{key}.{column}"


def _snapshot(panel: PoolPanel) -> dict[str, dict[str, object]]:
    """Build the comparable snapshot payload. Shared with ``scripts/write_golden.py``."""
    from lendstats.metrics.base import to_jsonable

    universe = panel.config
    sliced = [
        pool.data.slice(pd.Timestamp(GOLDEN_START), pd.Timestamp(GOLDEN_END)) for pool in panel
    ]
    from lendstats.panel import PoolPanel as _PoolPanel

    window = _PoolPanel(sliced, universe)
    frame = window.describe(notional_usd=1_000_000)
    payload: dict[str, dict[str, object]] = {}
    for key, row in frame.iterrows():
        payload[str(key)] = {
            str(column): to_jsonable(value)
            for column, value in row.items()
            if not str(column).startswith("emission_note")
        }
    return payload
