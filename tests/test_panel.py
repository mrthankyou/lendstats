"""Object API and end-to-end panel construction against frozen real responses."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from lendstats.config import UniverseConfig
from lendstats.errors import ConfigError
from lendstats.panel import FAMILIES, PoolPanel
from lendstats.pooldata import FRAME_COLUMNS
from lendstats.universe import Universe

SINGLE = "aave-v3-usdc-ethereum"
ISOLATED = "morpho-blue-steakusdc-ethereum"


# ------------------------------------------------------------------ construction


def test_panel_loads_every_configured_market(panel: PoolPanel, config: UniverseConfig) -> None:
    assert panel.keys == config.keys
    assert len(panel) == len(config.markets)
    assert SINGLE in panel


def test_frame_has_the_documented_columns(panel: PoolPanel) -> None:
    frame = panel[SINGLE].frame
    assert list(frame.columns) == list(FRAME_COLUMNS)
    assert isinstance(frame.index, pd.DatetimeIndex)
    assert frame.index.is_monotonic_increasing
    assert frame.index.is_unique


def test_grid_is_strictly_daily(panel: PoolPanel) -> None:
    index = panel[SINGLE].frame.index
    assert set(np.diff(index.to_numpy()).astype("timedelta64[D]").astype(int)) == {1}


def test_apy_is_decimal_not_percent(panel: PoolPanel) -> None:
    apy = panel[SINGLE].data.apy_base.dropna()
    # A stablecoin supply rate in decimal lives well below 1.0; in percent it would not.
    assert float(apy.median()) < 0.5
    assert float(apy.min()) >= 0.0


def test_utilisation_stays_inside_the_unit_interval(panel: PoolPanel) -> None:
    for pool in panel:
        u = pool.data.utilisation.dropna()
        if u.empty:
            continue
        assert float(u.min()) >= 0.0
        assert float(u.max()) <= 1.0


def test_nav_indices_are_monotonic(panel: PoolPanel) -> None:
    for pool in panel:
        for column in ("nav_base", "nav_total"):
            nav = pool.data.frame[column].dropna()
            if len(nav) > 2:
                assert bool(nav.is_monotonic_increasing), f"{pool.key}/{column}"


def test_supply_equals_net_plus_borrowed(panel: PoolPanel) -> None:
    frame = panel[SINGLE].frame.dropna(subset=["net_usd", "borrowed_usd"])
    assert frame["supply_usd"].to_numpy() == pytest.approx(
        (frame["net_usd"] + frame["borrowed_usd"]).to_numpy()
    )


def test_two_year_universe_is_available(long_panel: PoolPanel) -> None:
    """Definition of done: >=5 USDC markets spanning >=2 years."""
    assert len(long_panel) >= 5
    for pool in long_panel:
        span = pool.data.quality.last_obs - pool.data.quality.first_obs
        assert span >= pd.Timedelta(days=730), f"{pool.key} spans only {span}"


# ------------------------------------------------------------------- granularity


def test_granularity_flags_follow_reserve_model(panel: PoolPanel) -> None:
    single = panel[SINGLE].data.provenance
    assert single.granularity == "pool"
    assert single.is_approximation is False

    isolated = panel[ISOLATED].data.provenance
    assert isolated.granularity == "protocol_chain_asset_aggregate"
    assert isolated.is_approximation is True
    assert "isolated" in (isolated.note or "")


def test_every_utilisation_result_carries_the_flags(panel: PoolPanel) -> None:
    for key, expected in ((SINGLE, False), (ISOLATED, True)):
        accessor = panel[key].utilization
        assert accessor.levels().provenance.is_approximation is expected
        assert accessor.volatility().provenance.is_approximation is expected
        assert accessor.apy_correlation().provenance.is_approximation is expected
        assert accessor.spike_summary()["is_approximation"] is expected


def test_describe_exposes_granularity_as_real_columns(panel: PoolPanel) -> None:
    summary = panel.describe()
    assert "granularity" in summary.columns
    assert "is_approximation" in summary.columns
    assert summary.loc[SINGLE, "granularity"] == "pool"
    assert bool(summary.loc[ISOLATED, "is_approximation"]) is True
    assert set(summary["granularity"]) <= {"pool", "protocol_chain_asset_aggregate"}


# ---------------------------------------------------------------------- describe


def test_describe_is_tidy_and_indexed_by_key(panel: PoolPanel) -> None:
    summary = panel.describe()
    assert summary.index.name == "key"
    assert len(summary) == len(panel)
    assert summary.index.is_unique
    # Every cell must be a scalar, never a Series or DataFrame.
    for value in summary.to_numpy().ravel():
        assert not isinstance(value, pd.Series | pd.DataFrame | dict | list)


def test_describe_families_subset_narrows_the_columns(panel: PoolPanel) -> None:
    full = panel.describe()
    narrow = panel.describe(families=["yield"])
    assert "realized_yield_30d" in narrow.columns
    assert "utilisation_current" not in narrow.columns
    assert len(narrow.columns) < len(full.columns)
    # Quality and provenance survive every subset.
    assert {"granularity", "is_approximation", "quality_coverage"} <= set(narrow.columns)


def test_describe_rejects_an_unknown_family(panel: PoolPanel) -> None:
    with pytest.raises(ValueError, match="unknown metric families"):
        panel.describe(families=["sharpe"])


def test_describe_with_a_notional_adds_coverage_columns(panel: PoolPanel) -> None:
    summary = panel.describe(families=["liquidity"], notional_usd=1_000_000)
    assert "position_coverage_max" in summary.columns
    assert "position_days_above_0.25" in summary.columns
    assert float(summary.loc[SINGLE, "position_notional_usd"]) == 1_000_000


def test_describe_reports_both_with_and_without_flagged_outliers(panel: PoolPanel) -> None:
    summary = panel.describe(families=["yield", "stability"])
    assert "realized_yield_30d_ex_outliers" in summary.columns
    assert "arithmetic_mean_apy_ex_outliers" in summary.columns
    assert "rate_vol_bps_per_day_ex_outliers" in summary.columns


def test_describe_is_invariant_to_config_order(config: UniverseConfig, client) -> None:
    """Property required by the spec: market order must not change any number."""
    forward = Universe(config, client).load()
    reversed_config = config.model_copy(update={"markets": list(reversed(config.markets))})
    backward = Universe(reversed_config, client).load()

    a = forward.describe().sort_index()
    b = backward.describe().sort_index()
    assert list(a.index) == list(b.index)
    numeric = a.select_dtypes(include="number").columns
    pd.testing.assert_frame_equal(a[numeric], b[numeric], check_like=True)


def test_all_families_are_computable(panel: PoolPanel) -> None:
    for family in FAMILIES:
        summary = panel.describe(families=[family])
        assert len(summary) == len(panel)


# --------------------------------------------------------------------- accessors


def test_pool_accessors_return_the_documented_types(panel: PoolPanel) -> None:
    pool = panel[SINGLE]
    assert isinstance(pool.yield_.realized(window=30), float)
    assert isinstance(pool.yield_.summary(), pd.DataFrame)
    assert isinstance(pool.yield_.by_year(), pd.DataFrame)
    assert isinstance(pool.stability.half_life(), float)
    assert isinstance(pool.stability.rate_volatility().bps_per_day, float)
    assert isinstance(pool.utilization.time_above(0.95), pd.DataFrame)
    assert isinstance(pool.liquidity.coverage(1e6).max_ratio, float)
    assert isinstance(pool.tail.apy_change(), pd.DataFrame)
    assert isinstance(pool.quality.report().n_obs, int)


def test_time_above_accepts_a_scalar_or_a_tuple(panel: PoolPanel) -> None:
    pool = panel[SINGLE]
    assert pool.utilization.time_above(0.95).index.tolist() == [0.95]
    assert pool.utilization.time_above((0.9, 0.95)).index.tolist() == [0.9, 0.95]


def test_realized_total_is_at_least_realized_base(panel: PoolPanel) -> None:
    for pool in panel:
        base = pool.yield_.realized(window=180)
        total = pool.yield_.realized(window=180, total=True)
        if np.isfinite(base) and np.isfinite(total):
            assert total >= base - 1e-12


def test_return_volatility_is_tiny_and_rate_volatility_is_not(panel: PoolPanel) -> None:
    pool = panel[SINGLE]
    assert pool.stability.return_volatility() < 0.02
    assert pool.stability.rate_volatility().annualised_bps > 100


def test_cross_sectional_accessors_need_a_panel(panel: PoolPanel) -> None:
    from lendstats.panel import PoolStats

    detached = PoolStats(panel[SINGLE].data, panel=None)
    with pytest.raises(ConfigError, match="requires a PoolPanel"):
        detached.stability.rank_stability()
    with pytest.raises(ConfigError, match="requires a PoolPanel"):
        detached.composition.rank_fragility()
    with pytest.raises(ConfigError, match="no benchmark supplied"):
        detached.stability.relative_drawdown()


def test_worst_windows_rejects_an_unknown_field(panel: PoolPanel) -> None:
    with pytest.raises(ValueError, match="unknown field"):
        panel[SINGLE].tail.worst_windows(field="vibes")


def test_unknown_key_lists_available_keys(panel: PoolPanel) -> None:
    with pytest.raises(KeyError, match="available keys"):
        panel["nope"]


def test_field_panel_rejects_an_unknown_field(panel: PoolPanel) -> None:
    with pytest.raises(KeyError, match="unknown field"):
        panel.field_panel("nope")


# ------------------------------------------------------------------ cross-section


def test_cross_correlation_matrix_is_square_and_symmetric(long_panel: PoolPanel) -> None:
    matrix = long_panel.cross.correlation(field="apy_base", method="spearman")
    assert matrix.shape == (len(long_panel), len(long_panel))
    pd.testing.assert_frame_equal(matrix, matrix.T)
    assert np.allclose(np.diag(matrix.to_numpy()), 1.0, equal_nan=True)


def test_ranks_and_spread_shapes(long_panel: PoolPanel) -> None:
    ranks = long_panel.cross.ranks()
    spread = long_panel.cross.spread()
    assert list(ranks.columns) == long_panel.keys
    assert ranks.max(axis=1).max() <= len(long_panel)
    # The median market has zero spread by construction (odd universe size).
    assert float(spread.median(axis=1).abs().max()) < 1e-12


def test_concentration_is_scoped_to_the_configured_universe(panel: PoolPanel) -> None:
    concentration = panel.cross.concentration()
    assert 0 < concentration.hhi <= 1
    assert concentration.effective_n == pytest.approx(1 / concentration.hhi)
    assert set(concentration.universe_keys) == set(panel.keys)
    assert "not a market-wide" in concentration.note


def test_benchmark_is_the_cross_sectional_median(long_panel: PoolPanel) -> None:
    benchmark = long_panel.benchmark_trailing_yield(window=30)
    columns = pd.DataFrame({k: long_panel[k].yield_.rolling(30) for k in long_panel.keys})
    pd.testing.assert_series_equal(benchmark, columns.median(axis=1, skipna=True))


def test_relative_drawdown_uses_the_universe_median_by_default(long_panel: PoolPanel) -> None:
    frame = long_panel[SINGLE].stability.relative_drawdown()
    assert set(frame.columns) == {"yield", "peak", "drawdown_abs", "drawdown_rel"}
    assert float(frame["drawdown_abs"].min()) <= 0.0


# ----------------------------------------------------------------------- stress


def test_stress_compare_produces_three_periods_per_market(panel: PoolPanel) -> None:
    frame = panel.stress.compare("usdc_depeg_2023_03", keys=[SINGLE])
    assert list(frame.index.get_level_values("period")) == ["pre", "during", "post"]
    assert frame["stress_window"].iloc[0] == "usdc_depeg_2023_03"
    assert frame.loc[(SINGLE, "during"), "period_start"] == pd.Timestamp("2023-03-10")


def test_stress_windows_are_listed_from_config(panel: PoolPanel) -> None:
    keys = [w.key for w in panel.stress.windows()]
    assert "usdc_depeg_2023_03" in keys


def test_stress_compare_rejects_an_unknown_window(panel: PoolPanel) -> None:
    with pytest.raises(ConfigError, match="unknown stress window"):
        panel.stress.compare("not_a_window")


# ------------------------------------------------------------------ serialisation


def test_pool_to_dict_is_json_serialisable(panel: PoolPanel) -> None:
    import json

    payload = panel.to_dict()
    text = json.dumps(payload, allow_nan=False)
    assert SINGLE in json.loads(text)
    entry = payload[SINGLE]
    assert entry["granularity"] == "pool"
    assert entry["quality"]["n_obs"] > 0
    assert entry["fetch"]["yields"]["url"].endswith(entry["pool_id"])


def test_result_objects_expose_to_dict_and_to_json(panel: PoolPanel) -> None:
    pool = panel[SINGLE]
    for result in (
        pool.stability.rate_volatility(),
        pool.stability.ar1(),
        pool.stability.max_drawdown(),
        pool.composition.summary(),
        pool.composition.emission_decay(),
        pool.composition.base_floor(),
        pool.utilization.levels(),
        pool.utilization.volatility(),
        pool.utilization.apy_correlation(),
        pool.liquidity.available(),
        pool.liquidity.dynamics(),
        pool.liquidity.reflexivity(),
        pool.quality.report(),
    ):
        assert isinstance(result.to_dict(), dict)
        assert isinstance(result.to_json(), str)


def test_repr_is_informative(panel: PoolPanel) -> None:
    assert SINGLE in repr(panel)
    assert "granularity" in repr(panel[SINGLE])
