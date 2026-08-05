"""Edge cases: the inputs that break naive implementations.

The design rule under test throughout: *a metric computed on insufficient data
returns ``NaN`` with a populated quality report; it never returns a number that looks
confident, and it never raises.*
"""

from __future__ import annotations

import httpx
import numpy as np
import pandas as pd
import pytest

from lendstats.client import DefiLlamaClient
from lendstats.config import CacheConfig, HttpConfig, MarketConfig, PanelOptions, UniverseConfig
from lendstats.metrics import composition as comp
from lendstats.metrics import crosssection as xs
from lendstats.metrics import liquidity as liq
from lendstats.metrics import stability as stab
from lendstats.metrics import tail as tl
from lendstats.metrics import utilization as util
from lendstats.metrics import yield_ as yld
from lendstats.metrics.quality import quality_report
from lendstats.nav import nav_index, to_daily_grid
from lendstats.panel import PoolPanel, PoolStats
from lendstats.pooldata import build_pool_data
from lendstats.universe import Universe

EMPTY = pd.Series(dtype="float64", index=pd.DatetimeIndex([], name="date"))
SINGLE_OBS = pd.Series([0.05], index=pd.to_datetime(["2024-01-01"]))
ALL_ZERO = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=100, freq="D"))
ALL_NAN = pd.Series(np.nan, index=pd.date_range("2024-01-01", periods=100, freq="D"))


def _nan(value: float) -> bool:
    return bool(np.isnan(value))


# --------------------------------------------------------------- empty inputs


@pytest.mark.parametrize("series", [EMPTY, SINGLE_OBS, ALL_NAN])
def test_scalar_metrics_return_nan_rather_than_raising(series: pd.Series[float]) -> None:
    assert _nan(yld.arithmetic_mean_apy(series))
    assert _nan(yld.geometric_mean_apy(series))
    assert _nan(yld.mean_gap(series))
    assert _nan(yld.realized_yield(nav_index(series)))
    assert _nan(stab.apy_half_life(series))
    assert _nan(stab.return_volatility(nav_index(series)))
    assert _nan(stab.rate_volatility(series).bps_per_day)
    assert _nan(comp.base_floor(series).p05)
    assert _nan(comp.emission_half_life(series))
    assert _nan(util.utilization_levels(series).mean)
    assert _nan(liq.available_liquidity(series).minimum)
    assert _nan(tl.historical_var(series))
    assert _nan(tl.historical_cvar(series))


@pytest.mark.parametrize("series", [EMPTY, SINGLE_OBS, ALL_NAN])
def test_frame_metrics_return_empty_or_all_nan(series: pd.Series[float]) -> None:
    assert util.time_above(series).shape[0] > 0  # one row per threshold, values NaN
    assert util.spike_recovery(series).empty or len(util.spike_recovery(series)) >= 0
    assert tl.worst_windows(series, window=7).empty
    assert stab.yield_drawdown(series).shape[0] == len(series)


def test_all_zero_apy_is_a_valid_flat_pool() -> None:
    nav = nav_index(ALL_ZERO)
    assert bool((nav == 1.0).all())
    assert yld.realized_yield(nav) == pytest.approx(0.0)
    assert stab.return_volatility(nav) == pytest.approx(0.0, abs=1e-12)
    assert stab.rate_volatility(ALL_ZERO).bps_per_day == pytest.approx(0.0)
    # A dead-flat rate carries no persistence information.
    assert _nan(stab.apy_half_life(ALL_ZERO))


def test_reward_share_of_an_all_zero_pool_is_undefined() -> None:
    share = comp.reward_share(ALL_ZERO, ALL_ZERO)
    assert bool(share.isna().all())


def test_a_sixty_day_gap_is_recorded_and_never_bridged() -> None:
    index = pd.date_range("2024-01-01", periods=200, freq="D")
    values = pd.Series(0.05, index=index)
    values.iloc[60:120] = np.nan
    frame = pd.DataFrame({"apy_base": values}).dropna()

    grid, gaps = to_daily_grid(frame, max_staleness_days=3)
    assert len(gaps) == 1
    assert gaps[0].length_days == 60
    assert bool(grid["apy_base"].iloc[60:120].isna().all())

    report = quality_report(grid, key="gappy", gaps=gaps, max_staleness_days=3)
    assert report.max_gap_days == 60
    assert report.coverage == pytest.approx(140 / 200)
    assert any("gap" in note for note in report.notes)


def test_supply_of_zero_gives_nan_utilisation_not_a_division_error() -> None:
    zeros = pd.Series(0.0, index=pd.date_range("2024-01-01", periods=10, freq="D"))
    u = util.reconstruct_utilization(zeros, zeros)
    assert bool(u.isna().all())
    assert _nan(util.utilization_levels(u).mean)


def test_a_pool_appearing_mid_window_is_padded_not_back_filled() -> None:
    index = pd.date_range("2024-02-01", periods=30, freq="D")
    frame = pd.DataFrame({"apy_base": 0.05}, index=index)
    grid, gaps = to_daily_grid(
        frame,
        max_staleness_days=3,
        start=pd.Timestamp("2024-01-01"),
        end=pd.Timestamp("2024-03-01"),
    )
    assert bool(grid["apy_base"].loc["2024-01-01":"2024-01-31"].isna().all())
    assert gaps[0].start == pd.Timestamp("2024-01-01")
    report = quality_report(grid, key="late", gaps=gaps)
    assert report.first_obs == pd.Timestamp("2024-02-01")
    assert report.coverage < 0.6


def test_single_market_universe_cross_section_is_degenerate_not_broken() -> None:
    frame = pd.DataFrame({"only": [0.05, 0.06]}, index=pd.date_range("2024-01-01", periods=2))
    assert xs.spread_vs_median(frame).abs().max().max() == pytest.approx(0.0)
    assert xs.cross_sectional_ranks(frame)["only"].tolist() == [1.0, 1.0]
    concentration = xs.herfindahl(pd.DataFrame({"only": [100.0]}, index=frame.index[:1]))
    assert concentration.hhi == pytest.approx(1.0)
    assert concentration.effective_n == pytest.approx(1.0)


# ------------------------------------------------------------------- pipeline


def _one_market_universe(market: MarketConfig) -> UniverseConfig:
    return UniverseConfig.from_dict({"markets": [market.model_dump(mode="json")]})


def test_a_pool_with_no_observations_yields_an_empty_panel_row(
    market_single: MarketConfig, tmp_path
) -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"data": []}))
    client = DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0),
        cache=CacheConfig(directory=tmp_path),
        transport=transport,
    )
    config = _one_market_universe(market_single)
    panel = Universe(config, client).load()
    pool = panel[market_single.key]
    assert pool.data.is_empty
    row = panel.describe()
    assert len(row) == 1
    assert row.loc[market_single.key, "quality_n_obs"] == 0
    assert "no observations returned" in str(row.loc[market_single.key, "note"])


def test_a_failing_protocol_fetch_does_not_lose_the_yield_series(
    market_single: MarketConfig, panel_options: PanelOptions, tmp_path
) -> None:
    """The yields chart is the primary series and must survive a secondary failure."""
    yields = {
        "data": [
            {"timestamp": f"2024-01-{d:02d}T00:00:00.000Z", "apyBase": 5.0, "tvlUsd": 1e6}
            for d in range(1, 29)
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if "protocol" in str(request.url):
            return httpx.Response(500, json={})
        return httpx.Response(200, json=yields)

    client = DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0, max_attempts=1),
        cache=CacheConfig(directory=tmp_path),
        transport=httpx.MockTransport(handler),
    )
    data = build_pool_data(market_single, client, options=panel_options)
    assert int(data.apy_base.notna().sum()) == 28
    assert bool(data.utilisation.isna().all())
    assert any("protocol TVL unavailable" in note for note in data.notes)


def test_a_missing_token_series_leaves_utilisation_undefined_with_a_note(
    market_single: MarketConfig, panel_options: PanelOptions, tmp_path
) -> None:
    yields = {
        "data": [
            {"timestamp": f"2024-01-{d:02d}T00:00:00.000Z", "apyBase": 5.0, "tvlUsd": 1e6}
            for d in range(1, 29)
        ]
    }
    protocol = {
        "chainTvls": {
            "Ethereum": {"tokensInUsd": [{"date": 1704067200, "tokens": {"DAI": 1.0}}]},
            "Ethereum-borrowed": {"tokensInUsd": [{"date": 1704067200, "tokens": {"DAI": 1.0}}]},
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = protocol if "protocol" in str(request.url) else yields
        return httpx.Response(200, json=body)

    client = DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0),
        cache=CacheConfig(directory=tmp_path),
        transport=httpx.MockTransport(handler),
    )
    data = build_pool_data(market_single, client, options=panel_options)
    assert bool(data.utilisation.isna().all())
    joined = " ".join(data.notes)
    assert "no token series for 'USDC'" in joined
    assert "token_symbol" in joined


def test_requesting_a_window_with_no_observations_is_not_an_error(
    market_single: MarketConfig, panel_options: PanelOptions, tmp_path
) -> None:
    yields = {"data": [{"timestamp": "2024-01-01T00:00:00.000Z", "apyBase": 5.0, "tvlUsd": 1e6}]}
    client = DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0),
        cache=CacheConfig(directory=tmp_path),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=yields)),
    )
    data = build_pool_data(
        market_single, client, options=panel_options, start="2030-01-01", end="2030-06-01"
    )
    assert data.is_empty
    assert "no observations fall inside the requested window" in data.notes[0]


def test_outlier_exclusion_changes_only_the_flagged_days(panel: PoolPanel) -> None:
    pool = next(p for p in panel if p.data.quality.n_outliers > 0)
    clean = pool.without_outliers()
    difference = (pool.data.apy_base.notna()) & (~clean.data.apy_base.notna())
    assert int(difference.sum()) == pool.data.quality.n_outliers
    assert isinstance(clean, PoolStats)


def test_without_outliers_is_a_no_op_when_nothing_is_flagged(panel: PoolPanel) -> None:
    pool = next((p for p in panel if p.data.quality.n_outliers == 0), None)
    if pool is None:  # pragma: no cover - depends on the frozen fixtures
        pytest.skip("every fixture market has at least one flagged observation")
    assert pool.without_outliers().data is pool.data


def test_slicing_recomputes_the_quality_report(panel: PoolPanel) -> None:
    pool = panel["aave-v3-usdc-ethereum"]
    sliced = pool.data.slice(pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-30"))
    assert sliced.quality.n_days == 30
    assert sliced.quality.n_obs <= 30
    assert len(sliced.frame) <= 30


# ------------------------------------------------------- regressions (audited)


def test_a_data_gap_ends_an_excursion_rather_than_bridging_it() -> None:
    """Regression: two excursions either side of a blackout are two, not one.

    ``spike_recovery`` drops unobserved days before scanning for runs, so without a
    calendar-adjacency check the two excursions below sit next to each other in the
    compacted array and merge - inventing a 10-day lock-up that never happened and
    reporting one excursion instead of two.
    """
    index = pd.date_range("2024-01-01", periods=70, freq="D")
    u = pd.Series(np.nan, index=index)
    u.iloc[0:5] = 0.97
    u.iloc[65:70] = 0.97

    excursions = util.spike_recovery(u, threshold=0.95)
    assert len(excursions) == 2
    assert excursions["days_above"].tolist() == [5, 5]
    assert excursions.loc[0, "end"] == pd.Timestamp("2024-01-05")
    assert excursions.loc[1, "start"] == pd.Timestamp("2024-03-06")

    above = util.time_above(u, (0.95,))
    assert above.loc[0.95, "n_excursions"] == 2
    assert above.loc[0.95, "longest_run_days"] == 5

    summary = util.spike_recovery_summary(u, threshold=0.95)
    assert summary["n_excursions"] == 2
    assert summary["max_days"] == 5


def test_a_contiguous_excursion_is_still_one_run() -> None:
    """Control for the regression above: real runs must not be split."""
    index = pd.date_range("2024-01-01", periods=70, freq="D")
    u = pd.Series(0.5, index=index)
    u.iloc[20:30] = 0.97
    excursions = util.spike_recovery(u, threshold=0.95)
    assert len(excursions) == 1
    assert excursions.loc[0, "days_above"] == 10
    assert bool(excursions.loc[0, "recovered"]) is True


def test_an_excursion_ending_at_a_gap_is_not_marked_recovered() -> None:
    index = pd.date_range("2024-01-01", periods=40, freq="D")
    u = pd.Series(np.nan, index=index)
    u.iloc[0:5] = 0.97  # goes quiet mid-excursion; never seen back below
    assert bool(util.spike_recovery(u, threshold=0.95).loc[0, "recovered"]) is False


def test_coverage_is_measured_against_the_requested_window_not_the_rows_returned(
    panel: PoolPanel,
) -> None:
    """Regression: a slice must not report 100% coverage of a window it barely covers.

    ``PoolData.slice`` previously let ``quality_report`` infer the denominator from
    the surviving rows, so a pool that listed midway through the requested window
    reported full coverage - the exact opposite of the library's design rule.
    """
    pool = panel["morpho-blue-steakusdc-ethereum"]
    first = pool.data.quality.first_obs
    assert first is not None

    lo = first - pd.Timedelta(days=80)
    hi = first + pd.Timedelta(days=9)
    sliced = pool.data.slice(lo, hi)

    assert sliced.quality.n_days == 90
    assert sliced.quality.n_obs <= 10
    assert sliced.quality.coverage < 0.15
    assert any("coverage" in note for note in sliced.quality.notes)


def test_a_period_entirely_before_a_pool_existed_is_zero_coverage_not_nan(
    panel: PoolPanel,
) -> None:
    pool = panel["morpho-blue-steakusdc-ethereum"]
    first = pool.data.quality.first_obs
    assert first is not None
    sliced = pool.data.slice(first - pd.Timedelta(days=200), first - pd.Timedelta(days=100))

    assert sliced.quality.n_days == 101
    assert sliced.quality.n_obs == 0
    assert sliced.quality.coverage == 0.0  # 0% of the window, not "undefined"


def test_stress_compare_reports_absence_rather_than_perfect_coverage(
    panel: PoolPanel,
) -> None:
    """The stress path is where short, partly-covered periods are the norm."""
    frame = panel.stress.compare(
        "usdc_depeg_2023_03", keys=["morpho-blue-steakusdc-ethereum"], families=["yield"]
    )
    assert (frame["quality_coverage"] == 0.0).all()
    assert (frame["quality_n_obs"] == 0).all()
