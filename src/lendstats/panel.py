"""The object API: :class:`PoolStats`, :class:`PoolPanel` and their accessors.

This is the ergonomic layer. Everything it computes is a call into
:mod:`lendstats.metrics`, so anything reachable here is also reachable as a pure
function on a ``pd.Series`` - the objects add convenience and provenance plumbing,
never new statistics.

Examples
--------
>>> panel = universe.load(start="2023-01-01")            # doctest: +SKIP
>>> pool = panel["aave-v3-usdc-ethereum"]                # doctest: +SKIP
>>> pool.yield_.realized(window=30)                      # doctest: +SKIP
>>> pool.stability.half_life()                           # doctest: +SKIP
>>> pool.utilization.time_above(0.95)                    # doctest: +SKIP
>>> panel.describe(families=["yield", "liquidity"])      # doctest: +SKIP
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .config import StressWindow, UniverseConfig
from .constants import (
    DEFAULT_ACF_LAGS,
    DEFAULT_COVERAGE_THRESHOLDS,
    DEFAULT_RANK_HORIZONS,
    DEFAULT_TAIL_LEVELS,
    DEFAULT_UTILISATION_THRESHOLDS,
    DEFAULT_WINDOWS,
)
from .errors import ConfigError
from .metrics import composition as comp
from .metrics import crosssection as xs
from .metrics import descriptive as desc
from .metrics import liquidity as liq
from .metrics import stability as stab
from .metrics import tail as tl
from .metrics import utilization as util
from .metrics import yield_ as yld
from .metrics.base import Provenance, as_float, as_int
from .metrics.quality import QualityReport
from .nav import GapRecord, log_returns
from .pooldata import PoolData

__all__ = [
    "FAMILIES",
    "TRAILING_YIELD_WINDOW",
    "PoolPanel",
    "PoolStats",
]

#: Metric families accepted by ``describe(families=...)``. ``"quality"`` is always
#: included regardless of what is requested - a number without its provenance is
#: not a deliverable.
FAMILIES = (
    "yield",
    "stability",
    "composition",
    "utilization",
    "liquidity",
    "tail",
    "crosssection",
)

#: Window used for the trailing-yield series that drives yield drawdown.
TRAILING_YIELD_WINDOW = 30


# ===================================================================== accessors


@dataclass(frozen=True)
class _Accessor:
    """Base for the per-family accessors; holds the pool it reports on."""

    pool: PoolStats


class YieldAccessor(_Accessor):
    """Realised yield statistics. See :mod:`lendstats.metrics.yield_`."""

    def realized(
        self, *, window: int | None = 30, basis: str = "calendar", total: bool = False
    ) -> float:
        """Trailing realised annualised yield.

        Parameters
        ----------
        window
            Trailing days; ``None`` for full history.
        basis
            ``"calendar"`` or ``"observed"``; see
            :func:`lendstats.metrics.yield_.realized_yield`.
        total
            Use ``nav_total`` (base + rewards, an upper bound) instead of the
            honest ``nav_base``.

        Returns
        -------
        float
            Decimal, or ``NaN`` if the window is not covered.
        """
        nav = self.pool.data.nav_total if total else self.pool.data.nav_base
        return yld.realized_yield(nav, window=window, basis=basis)

    def rolling(
        self, window: int = TRAILING_YIELD_WINDOW, *, total: bool = False
    ) -> pd.Series[float]:
        """Trailing realised yield at every date."""
        nav = self.pool.data.nav_total if total else self.pool.data.nav_base
        return yld.rolling_realized_yield(nav, window)

    def summary(
        self, *, windows: tuple[int, ...] = DEFAULT_WINDOWS, total: bool = False
    ) -> pd.DataFrame:
        """Realised yield and realised-minus-quoted spread across several windows."""
        data = self.pool.data
        nav = data.nav_total if total else data.nav_base
        apy = data.apy_total if total else data.apy_base
        return yld.yield_summary(nav, apy, windows=windows)

    def by_year(self, *, total: bool = False) -> pd.DataFrame:
        """Per-calendar-year realised yield and quoted-APY statistics."""
        data = self.pool.data
        nav = data.nav_total if total else data.nav_base
        apy = data.apy_total if total else data.apy_base
        return yld.calendar_year_summary(nav, apy)

    def means(self, *, total: bool = False) -> dict[str, float]:
        """Arithmetic mean, geometric mean, and the gap between them.

        Returns
        -------
        dict
            ``arithmetic_mean_apy``, ``geometric_mean_apy``, ``mean_gap`` - all
            decimal. The gap is a volatility signal; see
            :func:`lendstats.metrics.yield_.mean_gap`.
        """
        apy = self.pool.data.apy_total if total else self.pool.data.apy_base
        return {
            "arithmetic_mean_apy": yld.arithmetic_mean_apy(apy),
            "geometric_mean_apy": yld.geometric_mean_apy(apy),
            "mean_gap": yld.mean_gap(apy),
        }

    def realized_minus_quoted(self, *, window: int = 30, total: bool = False) -> float:
        """How far realised yield fell short of the APY quoted at window start."""
        data = self.pool.data
        nav = data.nav_total if total else data.nav_base
        apy = data.apy_total if total else data.apy_base
        return yld.realized_minus_quoted(nav, apy, window=window)


class StabilityAccessor(_Accessor):
    """Rate stability and persistence. See :mod:`lendstats.metrics.stability`."""

    def rate_volatility(self) -> stab.RateVolatility:
        """Volatility of daily changes in the quoted base APY."""
        return stab.rate_volatility(self.pool.data.apy_base)

    def return_volatility(self, *, total: bool = False) -> float:
        """Annualised volatility of daily NAV log returns. Expect a small number."""
        nav = self.pool.data.nav_total if total else self.pool.data.nav_base
        return stab.return_volatility(nav)

    def drawdown(self, *, window: int = TRAILING_YIELD_WINDOW) -> pd.DataFrame:
        """Trailing-yield drawdown series. **Not** a NAV drawdown; see the docstring."""
        return stab.yield_drawdown(self.pool.yield_.rolling(window))

    def max_drawdown(self, *, window: int = TRAILING_YIELD_WINDOW) -> stab.DrawdownSummary:
        """Worst decline in trailing realised yield from its running peak."""
        return stab.max_yield_drawdown(self.pool.yield_.rolling(window))

    def relative_drawdown(
        self,
        *,
        window: int = TRAILING_YIELD_WINDOW,
        benchmark: pd.Series[float] | None = None,
    ) -> pd.DataFrame:
        """Yield drawdown against a benchmark.

        Parameters
        ----------
        window
            Trailing-yield window.
        benchmark
            Benchmark trailing-yield series. Defaults to the cross-sectional
            **median** trailing yield across the configured universe, which requires
            this pool to be attached to a panel.

        Raises
        ------
        ConfigError
            If no benchmark is given and the pool is not attached to a panel.
        """
        if benchmark is None:
            panel = self.pool.panel
            if panel is None:
                raise ConfigError(
                    "no benchmark supplied and this PoolStats is not attached to a "
                    "PoolPanel; pass benchmark=... explicitly"
                )
            benchmark = panel.benchmark_trailing_yield(window=window)
        return stab.relative_yield_drawdown(self.pool.yield_.rolling(window), benchmark)

    def ar1(self) -> stab.AR1Fit:
        """Full AR(1) / Ornstein-Uhlenbeck fit of the base APY."""
        return stab.ar1_fit(self.pool.data.apy_base)

    def half_life(self) -> float:
        """Implied mean-reversion half-life of the base APY, in days."""
        return stab.apy_half_life(self.pool.data.apy_base)

    def autocorrelation(self, *, lags: tuple[int, ...] = DEFAULT_ACF_LAGS) -> pd.Series[float]:
        """Autocorrelation of the base APY at the given lags."""
        return stab.apy_autocorrelation(self.pool.data.apy_base, lags=lags)

    def rank_stability(
        self,
        *,
        horizons: tuple[int, ...] = DEFAULT_RANK_HORIZONS,
        field: str = "apy_base",
    ) -> pd.Series[float]:
        """Persistence of this pool's cross-sectional rank.

        Raises
        ------
        ConfigError
            If the pool is not attached to a panel - rank is meaningless alone.
        """
        panel = self.pool.panel
        if panel is None:
            raise ConfigError("rank stability requires a PoolPanel for the cross-section")
        ranks = panel.cross.ranks(field=field)
        if self.pool.key not in ranks.columns:
            return pd.Series(dtype="float64").rename_axis("horizon_days")
        return stab.rank_stability(ranks[self.pool.key], horizons=horizons)


class CompositionAccessor(_Accessor):
    """Base-versus-reward decomposition. See :mod:`lendstats.metrics.composition`."""

    def reward_share(self) -> pd.Series[float]:
        """Fraction of total APY coming from incentives, per day."""
        return comp.reward_share(self.pool.data.apy_base, self.pool.data.apy_reward)

    def summary(self) -> comp.RewardShare:
        """Current, average and trend of the reward share."""
        return comp.reward_share_summary(self.pool.data.apy_base, self.pool.data.apy_reward)

    def emission_decay(self, *, window: int | None = None) -> comp.EmissionDecay:
        """Log-linear decay fit of the reward APY, with a reliability flag."""
        return comp.emission_decay(self.pool.data.apy_reward, window=window)

    def emission_half_life(self, *, window: int | None = None) -> float:
        """Reward-APY half-life in days, or ``NaN`` when the fit is unreliable."""
        return comp.emission_half_life(self.pool.data.apy_reward, window=window)

    def base_floor(self) -> comp.BaseFloor:
        """Percentiles of the base APY - what survives if incentives stop."""
        return comp.base_floor(self.pool.data.apy_base)

    def rank_fragility(self) -> pd.DataFrame:
        """Rank on total APY versus rank on base APY alone.

        Raises
        ------
        ConfigError
            If the pool is not attached to a panel.
        """
        panel = self.pool.panel
        if panel is None:
            raise ConfigError("rank fragility requires a PoolPanel for the cross-section")
        total = panel.cross.ranks(field="apy_total")
        base = panel.cross.ranks(field="apy_base")
        key = self.pool.key
        if key not in total.columns or key not in base.columns:
            return pd.DataFrame(columns=["total_rank", "base_rank", "fragility"])
        return comp.rank_fragility(total[key], base[key])


class UtilizationAccessor(_Accessor):
    """Utilisation statistics; every result carries the granularity flags.

    See :mod:`lendstats.metrics.utilization` for what those flags mean and why they
    are the most important caveat in the library.
    """

    @property
    def provenance(self) -> Provenance:
        """Granularity of this market's utilisation reconstruction."""
        return self.pool.data.provenance

    def series(self) -> pd.Series[float]:
        """The reconstructed utilisation series itself."""
        return self.pool.data.utilisation

    def levels(self) -> util.UtilisationLevels:
        """Current level, mean and percentiles."""
        return util.utilization_levels(self.series(), provenance=self.provenance)

    def volatility(self) -> util.UtilisationVolatility:
        """Dispersion of the level and of its daily changes."""
        return util.utilization_volatility(self.series(), provenance=self.provenance)

    def time_above(
        self, thresholds: float | tuple[float, ...] = DEFAULT_UTILISATION_THRESHOLDS
    ) -> pd.DataFrame:
        """Fraction of observed days above each threshold, with run lengths.

        Parameters
        ----------
        thresholds
            A single threshold or a tuple of them.
        """
        values = (thresholds,) if isinstance(thresholds, int | float) else tuple(thresholds)
        return util.time_above(self.series(), values)

    def spikes(self, *, threshold: float = 0.95) -> pd.DataFrame:
        """Every excursion above ``threshold`` with its duration."""
        return util.spike_recovery(self.series(), threshold=threshold)

    def spike_summary(self, *, threshold: float = 0.95) -> dict[str, object]:
        """Distribution of excursion durations above ``threshold``."""
        return util.spike_recovery_summary(
            self.series(), threshold=threshold, provenance=self.provenance
        )

    def apy_correlation(self) -> util.UtilisationCorrelation:
        """Correlation between utilisation and the base APY, with interpretation."""
        return util.utilization_apy_correlation(
            self.series(), self.pool.data.apy_base, provenance=self.provenance
        )


class LiquidityAccessor(_Accessor):
    """Redemption depth and TVL dynamics. See :mod:`lendstats.metrics.liquidity`."""

    def available(self) -> liq.AvailableLiquidity:
        """Distribution of withdrawable liquidity."""
        return liq.available_liquidity(self.pool.data.available_usd)

    def coverage(
        self,
        notional_usd: float,
        *,
        thresholds: tuple[float, ...] = DEFAULT_COVERAGE_THRESHOLDS,
    ) -> liq.PositionCoverage:
        """Historical distribution of ``notional / available_usd``."""
        return liq.position_coverage(
            self.pool.data.available_usd, notional_usd, thresholds=thresholds
        )

    def dynamics(self) -> liq.TvlDynamics:
        """Growth, drawdown and worst-outflow statistics."""
        return liq.tvl_dynamics(self.pool.data.available_usd)

    def drawdown(self) -> pd.DataFrame:
        """TVL drawdown series - this one *is* meaningful; it is capital flight."""
        return liq.tvl_drawdown(self.pool.data.available_usd)

    def reflexivity(self, *, max_lag: int = 14) -> liq.Reflexivity:
        """Lead-lag relationship between capital flows and the rate."""
        return liq.reflexivity(
            self.pool.data.available_usd, self.pool.data.apy_base, max_lag=max_lag
        )


class TailAccessor(_Accessor):
    """Tail risk. See :mod:`lendstats.metrics.tail` for the sign convention."""

    def apy_change(self, *, levels: tuple[float, ...] = DEFAULT_TAIL_LEVELS) -> pd.DataFrame:
        """VaR/CVaR of **daily changes in the base APY**, in decimal rate units.

        Negative numbers are rate falls. A 95% VaR of ``-0.004`` means the worst 5%
        of days saw the quoted rate drop by at least 40 bps.
        """
        return tl.tail_table(self.pool.data.apy_base.diff(), levels=levels, units="decimal_apy")

    def forward_yield(
        self,
        *,
        horizon: int = 30,
        levels: tuple[float, ...] = DEFAULT_TAIL_LEVELS,
    ) -> pd.DataFrame:
        """VaR/CVaR of the **forward realised yield** over ``horizon`` days.

        Parameters
        ----------
        horizon
            Forward window, in days.
        levels
            Confidence levels.

        Notes
        -----
        The forward window is the trailing realised yield shifted back by
        ``horizon`` days, so each observation is the annualised yield actually
        delivered over the ``horizon`` days *following* that date. Windows overlap,
        so the effective sample size is roughly ``n / horizon``, not ``n``; a 99%
        figure over two years of 30-day windows rests on about 24 independent
        observations.
        """
        forward = self.pool.yield_.rolling(horizon).shift(-horizon)
        return tl.tail_table(forward, levels=levels, units="decimal_annualised")

    def worst_windows(
        self,
        *,
        field: str = "realized_yield",
        window: int = 7,
        n: int = 5,
    ) -> pd.DataFrame:
        """The ``n`` worst non-overlapping rolling windows for a field.

        Parameters
        ----------
        field
            ``"realized_yield"`` (lowest trailing yield), ``"tvl"`` (largest
            outflow), or ``"utilisation"`` (highest mean utilisation).
        window
            Window length in days.
        n
            Number of windows.
        """
        data = self.pool.data
        if field == "realized_yield":
            return tl.worst_windows(
                self.pool.yield_.rolling(window),
                window=window,
                n=n,
                aggregate="mean",
                direction="min",
            )
        if field == "tvl":
            return tl.worst_windows(
                data.available_usd, window=window, n=n, aggregate="change", direction="min"
            )
        if field == "utilisation":
            return tl.worst_windows(
                data.utilisation, window=window, n=n, aggregate="mean", direction="max"
            )
        raise ValueError(
            f"unknown field {field!r}; expected 'realized_yield', 'tvl' or 'utilisation'"
        )

    def _influence_series(self, field: str) -> tuple[pd.Series[float], str]:
        data = self.pool.data
        if field == "apy_change":
            return data.apy_base.diff(), "decimal_apy"
        if field == "log_return":
            return log_returns(data.nav_base), "log_growth"
        if field == "tvl_change":
            return data.available_usd.pct_change(), "fraction"
        raise ValueError(
            f"unknown field {field!r}; expected 'apy_change', 'log_return' or 'tvl_change'"
        )

    def concentration(self, *, k: int = 10, total: bool = False) -> tl.TopKConcentration:
        """What share of realised growth was delivered by the best ``k`` days.

        Parameters
        ----------
        k
            Number of best days to aggregate.
        total
            Use ``nav_total`` rather than ``nav_base``. Reward-inclusive growth is an
            upper bound, and it is also the more concentrated series, because
            emissions arrive in bursts.

        Returns
        -------
        TopKConcentration
            Computed on daily log growth of the NAV index, so ``share`` apportions
            the pool's whole compounded growth across its days.

        Notes
        -----
        Read ``ratio``. A pool whose top 10 days out of 900 carry 30 times their
        equal share is a pool whose mean daily yield describes no actual day, and
        whose realised yield over any window that excludes those days is a different
        number entirely.

        All fields are ``NaN`` if the NAV index ever fell — a share of a total is
        undefined once contributions can cancel. For ``nav_base`` that requires a
        negative quoted APY, which is rare but does occur in the source data.
        """
        nav = self.pool.data.nav_total if total else self.pool.data.nav_base
        return tl.top_k_concentration(log_returns(nav), k=k, units="log_growth")

    def concentration_table(
        self,
        *,
        ks: tuple[int, ...] = tl.DEFAULT_TOP_K,
        total: bool = False,
    ) -> pd.DataFrame:
        """:meth:`concentration` at several ``k`` values.

        See :func:`~lendstats.metrics.tail.top_k_table`.
        """
        nav = self.pool.data.nav_total if total else self.pool.data.nav_base
        return tl.top_k_table(log_returns(nav), ks=ks, units="log_growth")

    def extreme_influence(
        self,
        *,
        field: str = "apy_change",
        statistic: tl.StatisticName = "std",
        k: int = 1,
    ) -> tl.ExtremeInfluence:
        """How much of a statistic is the doing of its ``k`` most extreme days.

        Parameters
        ----------
        field
            ``"apy_change"`` (daily change in base APY — the series whose dispersion
            *is* rate volatility), ``"log_return"`` (daily NAV log growth) or
            ``"tvl_change"`` (daily fractional change in available liquidity).
        statistic
            ``"std"``, ``"mean"`` or ``"sum"``.
        k
            Number of extreme days to delete.

        Returns
        -------
        ExtremeInfluence

        Notes
        -----
        The default pairing answers the question worth asking about every volatility
        number this library reports: *is this the series, or is this one day?* A
        ``relative`` of ``-0.5`` says half the rate volatility is a single date —
        check that date against :meth:`QualityAccessor.outliers` before quoting the
        volatility, because a data artifact and a real rate spike look identical here.
        """
        series, units = self._influence_series(field)
        return tl.extreme_influence(series, statistic=statistic, k=k, direction="abs", units=units)


class StatsAccessor(_Accessor):
    """Plain descriptive statistics on any column. See :mod:`lendstats.metrics.descriptive`.

    This is the generic layer: mean, variance, standard deviation and shape for
    whichever series you name, with an explicit sample/population ``ddof``. The
    domain-specific statistics elsewhere on :class:`PoolStats` are usually what you
    want instead - ``yield_.realized()`` rather than the mean of an APY column, and
    ``stability.rate_volatility()`` rather than the standard deviation of one.
    """

    #: Unit labels attached to results, by column.
    UNITS: ClassVar[dict[str, str]] = {
        "apy_base": "decimal_apy",
        "apy_reward": "decimal_apy",
        "apy_total": "decimal_apy",
        "apy_total_reported": "decimal_apy",
        "available_usd": "usd",
        "net_usd": "usd",
        "borrowed_usd": "usd",
        "supply_usd": "usd",
        "utilisation": "utilisation",
        "nav_base": "index",
        "nav_reward": "index",
        "nav_total": "index",
    }

    def series(self, field: str = "apy_base", *, transform: str = "level") -> pd.Series[float]:
        """Return one column, optionally transformed.

        Parameters
        ----------
        field
            Any column of :data:`lendstats.pooldata.FRAME_COLUMNS`.
        transform
            ``"level"``
                The column as-is.
            ``"change"``
                First difference. For a rate column this is the series whose
                dispersion is *rate volatility*.
            ``"log_return"``
                ``log(x_t / x_{t-1})``. Meaningful for a NAV column; this is the
                series whose dispersion is *return volatility*.

        Raises
        ------
        KeyError
            If ``field`` is not a column of the pool's frame.
        ValueError
            If ``transform`` is not one of the three listed.
        """
        frame = self.pool.data.frame
        if field not in frame.columns:
            raise KeyError(f"unknown field {field!r}; available: {list(frame.columns)}")
        values = frame[field]
        if transform == "level":
            return values
        if transform == "change":
            return values.diff()
        if transform == "log_return":
            return log_returns(values)
        raise ValueError(
            f"unknown transform {transform!r}; expected 'level', 'change' or 'log_return'"
        )

    def summary(
        self,
        field: str = "apy_base",
        *,
        transform: str = "level",
        ddof: int = 1,
    ) -> desc.DescriptiveStats:
        """Moments and quantiles of one column.

        Parameters
        ----------
        field, transform
            See :meth:`series`.
        ddof
            ``1`` sample (default), ``0`` population.

        Returns
        -------
        DescriptiveStats
            With ``units`` set from the column, and ``ddof`` recorded.
        """
        units = self.UNITS.get(field, "")
        if transform == "change":
            units = f"{units}_change" if units else "change"
        elif transform == "log_return":
            units = "log_return"
        return desc.describe_series(self.series(field, transform=transform), ddof=ddof, units=units)

    def mean(self, field: str = "apy_base", *, transform: str = "level") -> float:
        """Arithmetic mean of one column."""
        return desc.mean(self.series(field, transform=transform))

    def variance(
        self, field: str = "apy_base", *, transform: str = "level", ddof: int = 1
    ) -> float:
        """Variance of one column, in the square of its units."""
        return desc.variance(self.series(field, transform=transform), ddof=ddof)

    def std(self, field: str = "apy_base", *, transform: str = "level", ddof: int = 1) -> float:
        """Standard deviation of one column, in its own units."""
        return desc.standard_deviation(self.series(field, transform=transform), ddof=ddof)

    def sem(self, field: str = "apy_base", *, transform: str = "level", ddof: int = 1) -> float:
        """Standard error of the mean. A lower bound - the series is autocorrelated."""
        return desc.standard_error(self.series(field, transform=transform), ddof=ddof)


class QualityAccessor(_Accessor):
    """Data-quality provenance. See :mod:`lendstats.metrics.quality`."""

    def report(self) -> QualityReport:
        """The pool's quality report. Read this before trusting anything else."""
        return self.pool.data.quality

    def gaps(self) -> tuple[GapRecord, ...]:
        """Runs of missing days longer than ``max_staleness_days``."""
        return self.pool.data.gaps

    def outliers(self) -> pd.DataFrame:
        """Flagged APY observations with their values.

        Returns
        -------
        pandas.DataFrame
            Indexed by date, columns ``apy_base``, ``apy_reward``. Empty when
            nothing was flagged.
        """
        flags = self.pool.data.outlier_flags
        if flags.empty or not bool(flags.any()):
            return pd.DataFrame(columns=["apy_base", "apy_reward"])
        return self.pool.data.frame.loc[flags.to_numpy(), ["apy_base", "apy_reward"]]


# ===================================================================== PoolStats


class PoolStats:
    """Everything computable about one market.

    Parameters
    ----------
    data
        The market's aligned panel, from :func:`lendstats.pooldata.build_pool_data`.
    panel
        The panel this pool belongs to, when there is one. Required for anything
        cross-sectional (rank stability, rank fragility, the default drawdown
        benchmark).

    Attributes
    ----------
    yield_ : YieldAccessor
    stability : StabilityAccessor
    composition : CompositionAccessor
    utilization : UtilizationAccessor
    liquidity : LiquidityAccessor
    tail : TailAccessor
    stats : StatsAccessor
    quality : QualityAccessor

    Notes
    -----
    ``yield_`` carries a trailing underscore because ``yield`` is a Python keyword.
    """

    def __init__(self, data: PoolData, panel: PoolPanel | None = None) -> None:
        self.data = data
        self.panel = panel
        self.yield_ = YieldAccessor(self)
        self.stability = StabilityAccessor(self)
        self.composition = CompositionAccessor(self)
        self.utilization = UtilizationAccessor(self)
        self.liquidity = LiquidityAccessor(self)
        self.tail = TailAccessor(self)
        self.stats = StatsAccessor(self)
        self.quality = QualityAccessor(self)

    def __repr__(self) -> str:
        q = self.data.quality
        return (
            f"<PoolStats {self.key!r} n_obs={q.n_obs} coverage={q.coverage:.0%} "
            f"granularity={self.data.provenance.granularity}>"
        )

    @property
    def key(self) -> str:
        """Market key."""
        return self.data.key

    @property
    def frame(self) -> pd.DataFrame:
        """The aligned daily frame. Treat as read-only."""
        return self.data.frame

    def without_outliers(self) -> PoolStats:
        """A view of this pool with flagged APY observations excluded."""
        return PoolStats(self.data.without_outliers(), self.panel)

    def describe(
        self,
        *,
        families: Sequence[str] | None = None,
        notional_usd: float | None = None,
    ) -> dict[str, Any]:
        """Compute one flat row of summary metrics.

        Parameters
        ----------
        families
            Subset of :data:`FAMILIES`. ``None`` computes all of them. Quality
            columns and the identity/provenance columns are always present.
        notional_usd
            When given, liquidity coverage statistics for this position size are
            included.

        Returns
        -------
        dict
            Flat mapping of column name to scalar. Every value is a Python scalar,
            ``pd.Timestamp``, ``str``, ``bool`` or ``None`` - never a Series - so
            the result is directly a DataFrame row.

        Raises
        ------
        ValueError
            If ``families`` contains an unknown name.
        """
        selected = _validate_families(families)
        provenance = self.data.provenance
        row: dict[str, Any] = {
            "key": self.key,
            "protocol_slug": self.data.market.protocol_slug,
            "chain": self.data.market.chain,
            "asset": self.data.market.asset,
            "reserve_model": self.data.market.reserve_model,
            "granularity": provenance.granularity,
            "is_approximation": provenance.is_approximation,
        }
        if self.data.is_empty:
            row.update(self.data.quality.summary_row())
            row["note"] = "; ".join(self.data.quality.notes) or "no usable observations"
            return row

        if "yield" in selected:
            row.update(self._describe_yield())
        if "stability" in selected:
            row.update(self._describe_stability())
        if "composition" in selected:
            row.update(self._describe_composition())
        if "utilization" in selected:
            row.update(self._describe_utilization())
        if "liquidity" in selected:
            row.update(self._describe_liquidity(notional_usd))
        if "tail" in selected:
            row.update(self._describe_tail())
        if "crosssection" in selected and self.panel is not None:
            row.update(self._describe_crosssection())

        row.update(self.data.quality.summary_row())
        row["note"] = "; ".join(self.data.quality.notes)
        return row

    # ------------------------------------------------------------- per family

    def _describe_yield(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for window in DEFAULT_WINDOWS:
            out[f"realized_yield_{window}d"] = self.yield_.realized(window=window)
        out["realized_yield_full"] = self.yield_.realized(window=None)
        out["realized_yield_total_30d"] = self.yield_.realized(window=30, total=True)
        out.update(self.yield_.means())
        out["realized_minus_quoted_30d"] = self.yield_.realized_minus_quoted(window=30)
        out["realized_minus_quoted_90d"] = self.yield_.realized_minus_quoted(window=90)
        # Headline metrics, recomputed with suspected artifacts removed.
        clean = self.without_outliers()
        out["realized_yield_30d_ex_outliers"] = clean.yield_.realized(window=30)
        out["arithmetic_mean_apy_ex_outliers"] = clean.yield_.means()["arithmetic_mean_apy"]
        return out

    def _describe_stability(self) -> dict[str, Any]:
        rate_vol = self.stability.rate_volatility()
        fit = self.stability.ar1()
        drawdown = self.stability.max_drawdown()
        acf = self.stability.autocorrelation()
        clean = self.without_outliers()
        out: dict[str, Any] = {
            "rate_vol_bps_per_day": rate_vol.bps_per_day,
            "rate_vol_annualised_bps": rate_vol.annualised_bps,
            "rate_vol_mean_abs_bps": rate_vol.mean_abs_change_bps,
            "rate_vol_bps_per_day_ex_outliers": clean.stability.rate_volatility().bps_per_day,
            "return_vol_annualised": self.stability.return_volatility(),
            "ar1_phi": fit.phi,
            "ar1_r_squared": fit.r_squared,
            "apy_half_life_days": fit.half_life_days,
            "apy_long_run_mean": fit.long_run_mean,
            "yield_drawdown_max_abs": drawdown.max_drawdown_abs,
            "yield_drawdown_max_rel": drawdown.max_drawdown_rel,
            "yield_drawdown_trough_date": drawdown.trough_date,
            "yield_drawdown_days_to_recovery": drawdown.days_to_recovery,
        }
        for lag in DEFAULT_ACF_LAGS:
            out[f"apy_acf_lag{lag}"] = float(acf.get(lag, np.nan))
        return out

    def _describe_composition(self) -> dict[str, Any]:
        share = self.composition.summary()
        decay = self.composition.emission_decay()
        floor = self.composition.base_floor()
        return {
            "reward_share_current": share.current,
            "reward_share_mean": share.mean,
            "reward_share_trend_per_day": share.trend_per_day,
            "reward_days_positive": share.days_reward_positive,
            "emission_half_life_days": decay.half_life_days if decay.reliable else float("nan"),
            "emission_decay_r_squared": decay.r_squared,
            "emission_fit_reliable": decay.reliable,
            "emission_note": decay.note,
            "base_floor_p05": floor.p05,
            "base_floor_p25": floor.p25,
            "base_floor_p50": floor.p50,
            "base_apy_current": floor.current,
        }

    def _describe_utilization(self) -> dict[str, Any]:
        levels = self.utilization.levels()
        vol = self.utilization.volatility()
        correlation = self.utilization.apy_correlation()
        above = self.utilization.time_above()
        spikes = self.utilization.spike_summary(threshold=0.95)
        out: dict[str, Any] = {
            "utilisation_current": levels.current,
            "utilisation_mean": levels.mean,
            "utilisation_p05": levels.p05,
            "utilisation_p50": levels.p50,
            "utilisation_p95": levels.p95,
            "utilisation_max": levels.maximum,
            "utilisation_change_std": vol.daily_change_std,
            "utilisation_apy_pearson": correlation.pearson_level,
            "utilisation_apy_spearman": correlation.spearman_level,
            "utilisation_apy_rolling90_min": correlation.rolling_90d_min,
            "utilisation_spikes_95_n": spikes["n_excursions"],
            "utilisation_spikes_95_median_days": spikes["median_days"],
            "utilisation_spikes_95_max_days": spikes["max_days"],
        }
        for threshold, row in above.iterrows():
            label = f"{as_float(threshold):g}".replace("0.", "")
            out[f"utilisation_frac_above_{label}"] = as_float(row["fraction_of_days"])
            out[f"utilisation_longest_run_above_{label}"] = as_int(row["longest_run_days"])
        return out

    def _describe_liquidity(self, notional_usd: float | None) -> dict[str, Any]:
        available = self.liquidity.available()
        dynamics = self.liquidity.dynamics()
        reflex = self.liquidity.reflexivity()
        out: dict[str, Any] = {
            "available_usd_current": available.current,
            "available_usd_min": available.minimum,
            "available_usd_min_date": available.min_date,
            "available_usd_p05": available.p05,
            "available_usd_p50": available.p50,
            "tvl_growth_30d": dynamics.growth_30d,
            "tvl_growth_365d": dynamics.growth_365d,
            "tvl_max_drawdown": dynamics.max_drawdown,
            "tvl_worst_1d_outflow": dynamics.worst_1d_outflow,
            "tvl_worst_7d_outflow": dynamics.worst_7d_outflow,
            "reflexivity_contemporaneous": reflex.contemporaneous,
            "reflexivity_direction": reflex.dominant_direction,
        }
        if notional_usd is not None:
            coverage = self.liquidity.coverage(notional_usd)
            out["position_notional_usd"] = coverage.notional_usd
            out["position_coverage_current"] = coverage.current_ratio
            out["position_coverage_p95"] = coverage.p95_ratio
            out["position_coverage_max"] = coverage.max_ratio
            for threshold, stats_ in coverage.exceedances.items():
                out[f"position_days_above_{threshold}"] = stats_["n_days"]
        return out

    def _describe_tail(self) -> dict[str, Any]:
        apy_tail = self.tail.apy_change()
        forward = self.tail.forward_yield(horizon=30)
        out: dict[str, Any] = {}
        for level, row in apy_tail.iterrows():
            label = f"{as_float(level):g}".replace("0.", "")
            out[f"apy_change_var_{label}"] = as_float(row["var"])
            out[f"apy_change_cvar_{label}"] = as_float(row["cvar"])
        for level, row in forward.iterrows():
            label = f"{as_float(level):g}".replace("0.", "")
            out[f"fwd_yield_30d_var_{label}"] = as_float(row["var"])
            out[f"fwd_yield_30d_cvar_{label}"] = as_float(row["cvar"])
            out[f"fwd_yield_30d_n_tail_{label}"] = as_int(row["n_tail"])
        concentration = self.tail.concentration(k=10)
        out["growth_top10_share"] = concentration.share
        out["growth_top10_ratio"] = concentration.ratio
        influence = self.tail.extreme_influence(field="apy_change", statistic="std", k=1)
        out["rate_vol_worst_day_influence"] = influence.relative
        return out

    def _describe_crosssection(self) -> dict[str, Any]:
        panel = self.panel
        assert panel is not None  # guarded by the caller
        out: dict[str, Any] = {}
        try:
            spread = panel.cross.spread_summary(self.key, field="apy_base")
            out["spread_vs_median_current"] = spread.current
            out["spread_vs_median_mean"] = spread.mean
            out["spread_fraction_above_median"] = spread.fraction_above_median
            out["universe_size"] = spread.universe_size
        except KeyError:  # pragma: no cover - key is always in its own panel
            pass
        ranks = self.stability.rank_stability()
        for horizon in DEFAULT_RANK_HORIZONS:
            out[f"rank_stability_{horizon}d"] = float(ranks.get(horizon, np.nan))
        fragility = self.composition.rank_fragility()
        if not fragility.empty:
            recent = fragility["fragility"].dropna()
            out["rank_fragility_current"] = float(recent.iloc[-1]) if len(recent) else float("nan")
            out["rank_fragility_mean"] = float(recent.mean()) if len(recent) else float("nan")
        return out

    def to_dict(self, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`describe`, for symmetry with the result objects."""
        return self.describe(**kwargs)


# =============================================================== cross-section


@dataclass(frozen=True)
class CrossAccessor:
    """Universe-wide statistics. See :mod:`lendstats.metrics.crosssection`.

    Everything here is scoped to the configured universe and is not a market-wide
    measurement.
    """

    panel: PoolPanel

    def field(self, name: str) -> pd.DataFrame:
        """Wide frame of one field: rows are dates, columns are market keys."""
        return self.panel.field_panel(name)

    def correlation(
        self,
        *,
        field: str = "apy_base",
        method: str = "pearson",
        differenced: bool = True,
        min_overlap: int = 30,
    ) -> pd.DataFrame:
        """Pairwise correlation matrix across markets for one field."""
        return xs.correlation_matrix(
            self.field(field), method=method, differenced=differenced, min_overlap=min_overlap
        )

    def covariance(
        self,
        *,
        field: str = "apy_base",
        differenced: bool = True,
        ddof: int = 1,
        min_overlap: int = 30,
    ) -> pd.DataFrame:
        """Pairwise covariance matrix across markets for one field.

        Units are the **square** of the field's. See
        :func:`lendstats.metrics.crosssection.covariance_matrix` for why this is not
        a portfolio risk matrix.
        """
        return xs.covariance_matrix(
            self.field(field), differenced=differenced, ddof=ddof, min_overlap=min_overlap
        )

    def ranks(self, *, field: str = "apy_base") -> pd.DataFrame:
        """Cross-sectional ranks (1 = highest) per date."""
        return xs.cross_sectional_ranks(self.field(field))

    def spread(self, *, field: str = "apy_base") -> pd.DataFrame:
        """Each market's value minus the cross-sectional median, per date."""
        return xs.spread_vs_median(self.field(field))

    def spread_summary(self, key: str, *, field: str = "apy_base") -> xs.SpreadSummary:
        """Summary of one market's spread against the universe median."""
        return xs.spread_summary(self.field(field), key)

    def dispersion(self, *, field: str = "apy_base", ddof: int = 1) -> pd.DataFrame:
        """Cross-sectional spread of a field over time."""
        return xs.cross_sectional_dispersion(self.field(field), ddof=ddof)

    def concentration(self, *, as_of: pd.Timestamp | None = None) -> xs.Concentration:
        """HHI of available liquidity across the configured universe."""
        return xs.herfindahl(self.field("available_usd"), as_of=as_of)


@dataclass(frozen=True)
class StressAccessor:
    """Pre / during / post comparison across labelled historical windows.

    The shipped windows are a convenience and are explicitly **not** an
    authoritative event taxonomy - edit them in your config.
    """

    panel: PoolPanel

    def windows(self) -> list[StressWindow]:
        """Labelled windows available in the configuration."""
        return list(self.panel.config.stress_windows)

    def compare(
        self,
        window: str | StressWindow,
        *,
        keys: Sequence[str] | None = None,
        families: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Compare metric families before, during and after a labelled window.

        Parameters
        ----------
        window
            Stress-window key, or a :class:`~lendstats.config.StressWindow`.
        keys
            Markets to include. ``None`` uses the whole panel.
        families
            Metric families to compute for each period. ``None`` uses a compact
            default of yield, stability, utilization and liquidity - the tail and
            cross-section families are excluded because their estimates are not
            meaningful on windows this short.

        Returns
        -------
        pandas.DataFrame
            MultiIndexed by ``(key, period)`` where period is ``pre``, ``during``
            or ``post``, with one column per metric plus the period bounds.

        Notes
        -----
        Each period is analysed independently on the sliced data, so trailing
        statistics such as ``realized_yield_30d`` are ``NaN`` when the period is
        shorter than the window they need. That is the honest outcome: a 5-day
        stress window does not contain a 30-day realised yield. Read
        ``realized_yield_full``, which annualises whatever the period does contain.

        Periods are short, so **every statistic here has a wide sampling error**.
        The comparison is for spotting order-of-magnitude changes, not for
        significance testing.
        """
        spec = self.panel.config.stress_window(window) if isinstance(window, str) else window
        slices = tl.slice_periods(spec.key, spec.label, spec.start, spec.end, pad_days=spec.padding)
        chosen = list(keys) if keys is not None else self.panel.keys
        selected = (
            list(families)
            if families is not None
            else ["yield", "stability", "utilization", "liquidity"]
        )

        rows: list[dict[str, Any]] = []
        for key in chosen:
            pool = self.panel[key]
            for period_name in ("pre", "during", "post"):
                lo, hi = getattr(slices, period_name)
                sliced = PoolStats(pool.data.slice(lo, hi), panel=None)
                row = sliced.describe(families=selected)
                row.update(
                    {
                        "key": key,
                        "period": period_name,
                        "period_start": lo,
                        "period_end": hi,
                        "stress_window": spec.key,
                        "stress_label": spec.label,
                    }
                )
                rows.append(row)
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows).set_index(["key", "period"])
        lead = ["stress_window", "stress_label", "period_start", "period_end"]
        ordered = lead + [c for c in frame.columns if c not in lead]
        return frame[ordered]


# ===================================================================== PoolPanel


class PoolPanel:
    """A universe of markets loaded over a common window.

    Parameters
    ----------
    pools
        Built :class:`~lendstats.pooldata.PoolData` per market, in configuration
        order.
    config
        The universe configuration these pools came from.

    Attributes
    ----------
    cross : CrossAccessor
    stress : StressAccessor

    Notes
    -----
    Every result is invariant to the order in which markets appear in the config:
    cross-sectional statistics operate on named columns, and ``describe()`` sorts
    nothing implicitly but produces the same values per key regardless of position.
    This is asserted by the test suite.
    """

    def __init__(self, pools: Sequence[PoolData], config: UniverseConfig) -> None:
        self.config = config
        self._pools: dict[str, PoolStats] = {
            data.key: PoolStats(data, panel=self) for data in pools
        }
        self.cross = CrossAccessor(self)
        self.stress = StressAccessor(self)

    def __repr__(self) -> str:
        return f"<PoolPanel {len(self._pools)} markets: {', '.join(self.keys)}>"

    def __len__(self) -> int:
        return len(self._pools)

    def __iter__(self) -> Iterator[PoolStats]:
        return iter(self._pools.values())

    def __contains__(self, key: object) -> bool:
        return key in self._pools

    def __getitem__(self, key: str) -> PoolStats:
        """Return one market's :class:`PoolStats`.

        Raises
        ------
        KeyError
            With the list of available keys, because a typo here is the most common
            way to use this API wrong.
        """
        try:
            return self._pools[key]
        except KeyError:
            raise KeyError(f"{key!r} is not in this panel; available keys: {self.keys}") from None

    @property
    def keys(self) -> list[str]:
        """Market keys, in configuration order."""
        return list(self._pools)

    def items(self) -> Iterator[tuple[str, PoolStats]]:
        """Iterate over ``(key, PoolStats)`` pairs."""
        return iter(self._pools.items())

    def field_panel(self, name: str) -> pd.DataFrame:
        """Wide frame of one column across markets.

        Parameters
        ----------
        name
            A column of :data:`lendstats.pooldata.FRAME_COLUMNS`.

        Returns
        -------
        pandas.DataFrame
            Rows are the union of all markets' dates, columns are market keys.

        Raises
        ------
        KeyError
            If ``name`` is not a known column.
        """
        series: dict[str, pd.Series[float]] = {}
        for key, pool in self._pools.items():
            frame = pool.data.frame
            if name not in frame.columns:
                raise KeyError(f"unknown field {name!r}; available: {list(frame.columns)}")
            series[key] = frame[name]
        if not series:
            return pd.DataFrame()
        return pd.DataFrame(series).sort_index()

    def benchmark_trailing_yield(self, *, window: int = TRAILING_YIELD_WINDOW) -> pd.Series[float]:
        """Cross-sectional **median** trailing realised yield across the universe.

        Used as the default benchmark for
        :meth:`StabilityAccessor.relative_drawdown`. Median rather than mean so a
        single incentive-inflated pool cannot move the benchmark it is measured
        against.
        """
        columns = {key: pool.yield_.rolling(window) for key, pool in self._pools.items()}
        if not columns:
            return pd.Series(dtype="float64")
        return pd.DataFrame(columns).median(axis=1, skipna=True)

    def describe(
        self,
        *,
        families: Sequence[str] | None = None,
        notional_usd: float | None = None,
        keys: Sequence[str] | None = None,
    ) -> pd.DataFrame:
        """Tidy summary: one row per market, one column per metric.

        Parameters
        ----------
        families
            Subset of :data:`FAMILIES`; ``None`` computes all.
        notional_usd
            Include position-coverage statistics for this size.
        keys
            Restrict to these markets.

        Returns
        -------
        pandas.DataFrame
            Indexed by ``key``. Always includes ``granularity`` and
            ``is_approximation`` as real columns, plus the ``quality_*`` columns and
            a ``note`` column carrying accumulated warnings.

        Notes
        -----
        Column order is stable: identity and provenance first, then metric families
        in the order of :data:`FAMILIES`, then quality. Markets with no usable data
        still get a row - dropping them would hide exactly the thing you need to
        know.

        Examples
        --------
        >>> summary = panel.describe(families=["yield", "stability"])   # doctest: +SKIP
        >>> summary[["realized_yield_30d", "granularity"]]              # doctest: +SKIP
        """
        chosen = list(keys) if keys is not None else self.keys
        rows = [self[key].describe(families=families, notional_usd=notional_usd) for key in chosen]
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows).set_index("key")
        lead = [
            c
            for c in (
                "protocol_slug",
                "chain",
                "asset",
                "reserve_model",
                "granularity",
                "is_approximation",
            )
            if c in frame.columns
        ]
        trailing = [c for c in frame.columns if c.startswith("quality_") or c == "note"]
        middle = [c for c in frame.columns if c not in lead and c not in trailing]
        return frame[lead + middle + trailing]

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable provenance for every market in the panel."""
        return {key: pool.data.to_dict() for key, pool in self._pools.items()}


def _validate_families(families: Sequence[str] | None) -> set[str]:
    """Normalise and validate a ``families`` argument."""
    if families is None:
        return set(FAMILIES)
    unknown = sorted(set(families) - set(FAMILIES))
    if unknown:
        raise ValueError(f"unknown metric families {unknown}; available: {list(FAMILIES)}")
    return set(families)
