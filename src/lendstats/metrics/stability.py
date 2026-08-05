"""Yield stability: how much the rate moves, and how long moves persist.

Two different volatilities live here and they must not be confused.

*Rate volatility* is the standard deviation of daily **changes in the quoted APY**.
It measures **reinvestment-rate instability**: the risk that the rate you are
earning is not the rate you will be earning next month. It is quoted in basis points
per day, and annualised for comparability.

*Return volatility* is the annualised standard deviation of daily **log returns of
the NAV index**. It measures the dispersion of realised outcomes. For a stablecoin
lending pool it is *tiny* - a pool oscillating violently between 2% and 12% APY still
has a NAV that rises every single day, so its return volatility is on the order of
tens of basis points a year while its rate volatility is enormous.

Reporting only return volatility would make every lending pool look risk-free.
Reporting only rate volatility would confuse rate uncertainty with capital risk.
The library reports both, always, and labels them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..constants import (
    BPS_PER_UNIT,
    DEFAULT_ACF_LAGS,
    DEFAULT_RANK_HORIZONS,
    MIN_OBS_FOR_STATISTIC,
    VOL_ANNUALISATION,
)
from ..nav import log_returns
from .base import ResultMixin, as_float, finite, is_degenerate

__all__ = [
    "AR1Fit",
    "DrawdownSummary",
    "RateVolatility",
    "apy_autocorrelation",
    "apy_half_life",
    "ar1_fit",
    "max_yield_drawdown",
    "rank_stability",
    "rate_volatility",
    "relative_yield_drawdown",
    "return_volatility",
    "yield_drawdown",
]


@dataclass(frozen=True, slots=True)
class RateVolatility(ResultMixin):
    """Volatility of the *quoted rate*, in several units.

    Attributes
    ----------
    bps_per_day
        Standard deviation of one-day APY changes, in basis points.
    annualised_bps
        ``bps_per_day * sqrt(365)``. The scaling assumes independent daily changes;
        rate changes are in fact positively autocorrelated (see :func:`ar1_fit`), so
        this **under-states** true annual dispersion. Treat it as a comparable index
        across pools rather than a forecast.
    mean_abs_change_bps
        Mean absolute daily change - robust to the fat tails that inflate the
        standard deviation.
    max_abs_change_bps
        Largest single-day move observed, in basis points.
    n_obs
        Number of finite daily changes used.
    """

    bps_per_day: float
    annualised_bps: float
    mean_abs_change_bps: float
    max_abs_change_bps: float
    n_obs: int


@dataclass(frozen=True, slots=True)
class AR1Fit(ResultMixin):
    """First-order autoregressive fit of a rate series.

    Attributes
    ----------
    phi
        Slope of ``x_t`` on ``x_{t-1}``, i.e. the persistence coefficient.
    intercept
        Fitted intercept; ``intercept / (1 - phi)`` is the implied long-run mean.
    long_run_mean
        ``intercept / (1 - phi)`` when ``0 < phi < 1``, else ``NaN``.
    half_life_days
        ``-ln(2) / ln(phi)`` when ``0 < phi < 1``, else ``NaN``.
    r_squared
        Coefficient of determination of the regression.
    stderr
        Standard error of ``phi``.
    n_obs
        Number of ``(x_{t-1}, x_t)`` pairs used.
    """

    phi: float
    intercept: float
    long_run_mean: float
    half_life_days: float
    r_squared: float
    stderr: float
    n_obs: int


@dataclass(frozen=True, slots=True)
class DrawdownSummary(ResultMixin):
    """Worst decline of a trailing-yield series from its running peak.

    Attributes
    ----------
    max_drawdown_abs
        Largest peak-to-trough fall in rate units (decimal, so ``-0.03`` is a
        three-percentage-point fall in annualised yield). Non-positive.
    max_drawdown_rel
        The same fall as a fraction of the peak, in ``[-1, 0]`` for positive peaks.
    peak_date, trough_date
        Dates of the running peak and of the trough that followed it.
    recovery_date
        First date on which the series regained the peak, or ``None`` if it never did
        within the sample.
    days_to_trough, days_to_recovery
        Elapsed calendar days. ``days_to_recovery`` is ``None`` when unrecovered.
    n_obs
        Number of finite observations in the input.
    """

    max_drawdown_abs: float
    max_drawdown_rel: float
    peak_date: pd.Timestamp | None
    trough_date: pd.Timestamp | None
    recovery_date: pd.Timestamp | None
    days_to_trough: int | None
    days_to_recovery: int | None
    n_obs: int


def rate_volatility(apy: pd.Series[float], *, ddof: int = 1) -> RateVolatility:
    """Volatility of daily changes in the quoted APY.

    Formula
    -------
    ``sigma_daily = std(diff(apy), ddof=1)`` expressed in basis points;
    ``sigma_annual = sigma_daily * sqrt(365)``.

    Parameters
    ----------
    apy
        Quoted APY as a decimal, on a daily index.
    ddof
        Delta degrees of freedom for the standard deviation: ``1`` for the sample
        estimator (default), ``0`` for the population one. See
        :mod:`lendstats.metrics.descriptive`.

    Returns
    -------
    RateVolatility

    Assumptions
    -----------
    Daily changes are treated as independent for the annualisation. They are not:
    APY series are strongly mean-reverting at short horizons (see
    :func:`ar1_fit`), so the ``sqrt(365)`` scaling under-states annual dispersion.
    The daily figure is the primitive; the annualised figure is a comparison index.

    Failure modes
    -------------
    Returns all-``NaN`` with fewer than three finite differences. Gaps in the input
    produce ``NaN`` differences which are dropped rather than bridged, so a change
    is never computed across a blackout.

    Examples
    --------
    >>> import pandas as pd
    >>> apy = pd.Series([0.05, 0.06, 0.05, 0.06, 0.05])
    >>> round(rate_volatility(apy).bps_per_day, 1)
    115.5
    """
    changes = finite(apy.diff())
    if len(changes) < MIN_OBS_FOR_STATISTIC:
        return RateVolatility(
            bps_per_day=float("nan"),
            annualised_bps=float("nan"),
            mean_abs_change_bps=float("nan"),
            max_abs_change_bps=float("nan"),
            n_obs=len(changes),
        )
    daily_bps = float(changes.std(ddof=int(ddof))) * BPS_PER_UNIT
    return RateVolatility(
        bps_per_day=daily_bps,
        annualised_bps=daily_bps * VOL_ANNUALISATION,
        mean_abs_change_bps=float(changes.abs().mean()) * BPS_PER_UNIT,
        max_abs_change_bps=float(changes.abs().max()) * BPS_PER_UNIT,
        n_obs=len(changes),
    )


def return_volatility(nav: pd.Series[float], *, ddof: int = 1) -> float:
    """Annualised standard deviation of daily NAV log returns.

    Formula
    -------
    ``std(log(NAV_t / NAV_{t-1}), ddof=1) * sqrt(365)``.

    Parameters
    ----------
    nav
        Daily NAV index from :func:`lendstats.nav.nav_index`.
    ddof
        Delta degrees of freedom for the standard deviation: ``1`` for the sample
        estimator (default), ``0`` for the population one. See
        :mod:`lendstats.metrics.descriptive`.

    Returns
    -------
    float
        Annualised volatility as a decimal, or ``NaN`` with fewer than three finite
        daily returns.

    Notes
    -----
    **This number is small and that is not a mistake.** A lending NAV rises on every
    day the rate is positive, so its return volatility reflects only the *variation*
    in the daily accrual, not any capital fluctuation. A pool swinging between 2% and
    12% APY has a return volatility of a few basis points a year. If you want the
    quantity that captures "this rate is unstable", you want
    :func:`rate_volatility`.

    Do not divide a realised yield by this number and call it a Sharpe ratio. The
    denominator omits every risk that actually threatens a lender - smart-contract
    failure, bad debt, oracle error, a depeg of the underlying, and inability to
    withdraw at high utilisation. None of those appear in an APY series, so no ratio
    computed from an APY series can price them. This library reports components and
    leaves aggregation to you deliberately.
    """
    returns = finite(log_returns(nav))
    if len(returns) < MIN_OBS_FOR_STATISTIC:
        return float("nan")
    return float(returns.std(ddof=int(ddof)) * VOL_ANNUALISATION)


def yield_drawdown(trailing_yield: pd.Series[float]) -> pd.DataFrame:
    """Decline of a trailing realised-yield series from its running peak.

    Formula
    -------
    ``peak_t = cummax(y_t)``; ``drawdown_abs_t = y_t - peak_t``;
    ``drawdown_rel_t = (y_t - peak_t) / peak_t`` (``NaN`` where ``peak_t <= 0``).

    Parameters
    ----------
    trailing_yield
        A **trailing realised yield** series, normally
        ``rolling_realized_yield(nav, 30)``. Not a NAV index.

    Returns
    -------
    pandas.DataFrame
        Columns ``yield``, ``peak``, ``drawdown_abs``, ``drawdown_rel``.

    Warnings
    --------
    **Do not port the naive NAV-drawdown metric here.** A lending NAV index is
    monotonically non-decreasing whenever rates are non-negative, so its maximum
    drawdown is exactly zero for essentially every pool in the universe, essentially
    always. Computing it produces a column of zeros that looks like a risk
    measurement and is not one - it is an artifact of the instrument's construction.
    The meaningful analogue, implemented here, is the decline in *trailing realised
    yield* from its running peak: it answers "how far below its own best recent
    performance has this pool fallen", which is a real and answerable question about
    a rate instrument.

    Failure modes
    -------------
    ``drawdown_rel`` is undefined and returned as ``NaN`` where the running peak is
    zero or negative. Near-zero peaks make it numerically explosive; prefer
    ``drawdown_abs`` for pools whose yield approaches zero.

    Examples
    --------
    >>> import pandas as pd
    >>> y = pd.Series([0.10, 0.12, 0.06, 0.08])
    >>> yield_drawdown(y)["drawdown_abs"].tolist()
    [0.0, 0.0, -0.06, -0.04]
    """
    values = pd.to_numeric(trailing_yield, errors="coerce").astype("float64")
    peak = values.cummax()
    absolute = values - peak
    relative = pd.Series(np.nan, index=values.index, dtype="float64")
    usable = peak > 0
    relative[usable] = absolute[usable] / peak[usable]
    return pd.DataFrame(
        {"yield": values, "peak": peak, "drawdown_abs": absolute, "drawdown_rel": relative}
    )


def max_yield_drawdown(trailing_yield: pd.Series[float]) -> DrawdownSummary:
    """Summarise the worst decline in a trailing-yield series.

    Parameters
    ----------
    trailing_yield
        See :func:`yield_drawdown`.

    Returns
    -------
    DrawdownSummary

    Notes
    -----
    "Recovery" means the series regained its prior peak value, not that the pool
    recovered in any economic sense - the peak may itself have been an artifact.
    """
    frame = yield_drawdown(trailing_yield)
    absolute = frame["drawdown_abs"].dropna()
    if len(absolute) < MIN_OBS_FOR_STATISTIC:
        return DrawdownSummary(
            max_drawdown_abs=float("nan"),
            max_drawdown_rel=float("nan"),
            peak_date=None,
            trough_date=None,
            recovery_date=None,
            days_to_trough=None,
            days_to_recovery=None,
            n_obs=len(absolute),
        )
    trough_date = absolute.idxmin()
    peak_value = as_float(frame.loc[trough_date, "peak"])
    before = frame.loc[:trough_date, "yield"]
    peak_candidates = before[before >= peak_value]
    peak_date = peak_candidates.index[0] if len(peak_candidates) else before.index[0]
    after = frame.loc[trough_date:, "yield"]
    recovered = after[after >= peak_value]
    recovery_date = recovered.index[0] if len(recovered) else None
    return DrawdownSummary(
        max_drawdown_abs=float(absolute.loc[trough_date]),
        max_drawdown_rel=as_float(frame.loc[trough_date, "drawdown_rel"]),
        peak_date=pd.Timestamp(peak_date),
        trough_date=pd.Timestamp(trough_date),
        recovery_date=pd.Timestamp(recovery_date) if recovery_date is not None else None,
        days_to_trough=int((pd.Timestamp(trough_date) - pd.Timestamp(peak_date)).days),
        days_to_recovery=(
            int((pd.Timestamp(recovery_date) - pd.Timestamp(peak_date)).days)
            if recovery_date is not None
            else None
        ),
        n_obs=len(absolute),
    )


def relative_yield_drawdown(
    trailing_yield: pd.Series[float],
    benchmark: pd.Series[float],
) -> pd.DataFrame:
    """Yield drawdown measured against a benchmark rather than against zero.

    Formula
    -------
    ``spread_t = y_t - benchmark_t``, then :func:`yield_drawdown` applied to the
    spread.

    Parameters
    ----------
    trailing_yield
        The pool's trailing realised yield.
    benchmark
        Benchmark trailing yield on a compatible index; the default supplied by the
        object API is the cross-sectional **median** trailing yield across the
        configured universe (median, not mean, so one incentive-inflated pool cannot
        drag the benchmark).

    Returns
    -------
    pandas.DataFrame
        As :func:`yield_drawdown`, computed on the spread. ``drawdown_rel`` is
        usually meaningless here because the spread crosses zero; read
        ``drawdown_abs``.

    Notes
    -----
    This isolates pool-specific deterioration from a universe-wide rate decline.
    A pool that fell from 9% to 4% while the whole market fell from 8% to 3% has a
    large absolute yield drawdown and essentially no relative one.
    """
    aligned_benchmark = benchmark.reindex(trailing_yield.index)
    spread = pd.to_numeric(trailing_yield, errors="coerce") - pd.to_numeric(
        aligned_benchmark, errors="coerce"
    )
    return yield_drawdown(spread)


def ar1_fit(apy: pd.Series[float]) -> AR1Fit:
    """Fit an AR(1) / Ornstein-Uhlenbeck model to a rate series.

    Formula
    -------
    Regress ``x_t = alpha + phi * x_{t-1} + eps_t`` by ordinary least squares. The
    discrete AR(1) is the exact solution of the OU process
    ``dx = theta (mu - x) dt + sigma dW`` sampled at unit intervals, with
    ``phi = exp(-theta * dt)``. Hence

    ``half_life = ln(2) / theta = -ln(2) / ln(phi)``   (in days, since ``dt`` = 1 day)

    and ``mu = alpha / (1 - phi)``.

    Parameters
    ----------
    apy
        Quoted APY as a decimal on a daily index. Pairs containing a ``NaN`` on
        either side are dropped, so a gap breaks the pairing rather than bridging it.

    Returns
    -------
    AR1Fit

    Assumptions
    -----------
    Stationarity, homoskedastic Gaussian innovations, and a constant sampling
    interval of one day. Rate series routinely violate the second (volatility
    clusters around utilisation spikes) and occasionally the first (a protocol that
    changes its interest-rate curve has a structural break, not a mean reversion).
    The fit is descriptive; ``r_squared`` and ``stderr`` are returned so you can see
    when it is not worth reading.

    Failure modes
    -------------
    ``phi >= 1`` (a unit root or explosive fit) and ``phi <= 0`` (period-2
    oscillation) both give ``half_life_days = NaN`` rather than a negative or
    imaginary number. ``phi`` estimated by OLS is biased **downward** in small
    samples by roughly ``(1 + 3*phi)/n``, which biases the half-life downward too -
    with 90 observations and a true ``phi`` of 0.98 the bias is around 4%.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> rng = np.random.default_rng(0)
    >>> x = [0.05]
    >>> for _ in range(2000):
    ...     x.append(0.05 + 0.97 * (x[-1] - 0.05) + rng.normal(0, 0.001))
    >>> fit = ar1_fit(pd.Series(x))
    >>> 0.94 < fit.phi < 0.99
    True
    >>> 10 < fit.half_life_days < 40
    True
    """
    series = pd.to_numeric(apy, errors="coerce").astype("float64")
    pairs = pd.DataFrame({"lag": series.shift(1), "value": series}).dropna()
    n = len(pairs)
    if n < max(MIN_OBS_FOR_STATISTIC, 10):
        return AR1Fit(
            phi=float("nan"),
            intercept=float("nan"),
            long_run_mean=float("nan"),
            half_life_days=float("nan"),
            r_squared=float("nan"),
            stderr=float("nan"),
            n_obs=n,
        )
    lagged = pairs["lag"].to_numpy()
    if is_degenerate(lagged):
        # A perfectly constant series carries no information about persistence.
        return AR1Fit(
            phi=float("nan"),
            intercept=float("nan"),
            long_run_mean=float("nan"),
            half_life_days=float("nan"),
            r_squared=float("nan"),
            stderr=float("nan"),
            n_obs=n,
        )
    result = stats.linregress(lagged, pairs["value"].to_numpy())
    phi = float(result.slope)
    intercept = float(result.intercept)
    return AR1Fit(
        phi=phi,
        intercept=intercept,
        long_run_mean=intercept / (1.0 - phi) if 0.0 < phi < 1.0 else float("nan"),
        half_life_days=_half_life(phi),
        r_squared=float(result.rvalue) ** 2,
        stderr=float(result.stderr),
        n_obs=n,
    )


def apy_half_life(apy: pd.Series[float]) -> float:
    """Implied mean-reversion half-life of the quoted APY, in days.

    Formula
    -------
    ``-ln(2) / ln(phi)`` where ``phi`` is the AR(1) coefficient; see :func:`ar1_fit`.

    Returns
    -------
    float
        Days, or ``NaN`` when ``phi`` is outside ``(0, 1)`` or the fit is impossible.

    Notes
    -----
    This answers the question that actually matters when sizing a position: *does
    today's APY tell me anything about next month's?* A half-life of 3 days means
    today's headline rate is noise by the end of the week. A half-life of 120 days
    means the current level is a reasonable planning assumption for a quarter.

    A ``NaN`` here is frequently the interesting result: it means the series has no
    stable level to revert to, either because it is trending (unit root) or because
    a structural break dominates the sample.

    Examples
    --------
    >>> import pandas as pd
    >>> float(apy_half_life(pd.Series([0.05] * 50)))  # constant: no information
    nan
    """
    return _half_life(ar1_fit(apy).phi)


def _half_life(phi: float) -> float:
    """Convert an AR(1) coefficient to a half-life in days, or ``NaN``."""
    if not np.isfinite(phi) or not 0.0 < phi < 1.0:
        return float("nan")
    return float(-np.log(2.0) / np.log(phi))


def apy_autocorrelation(
    apy: pd.Series[float],
    *,
    lags: tuple[int, ...] = DEFAULT_ACF_LAGS,
) -> pd.Series[float]:
    """Autocorrelation of the quoted APY at several lags.

    Parameters
    ----------
    apy
        Quoted APY on a daily index.
    lags
        Lags in days. Defaults to 1, 7 and 30 - respectively "is tomorrow like
        today", "is next week like this week", and "is next month like this month".

    Returns
    -------
    pandas.Series
        Indexed by lag. ``NaN`` where fewer than ten overlapping pairs survive.

    Notes
    -----
    Pearson autocorrelation on overlapping pairs. Overlap makes the sampling
    distribution wide at long lags: at lag 30 with a year of data there are only
    about 11 non-overlapping blocks, so a reading of 0.4 is not distinguishable from
    0.1 at any conventional confidence level. Compare across pools rather than
    against a threshold.
    """
    series = pd.to_numeric(apy, errors="coerce").astype("float64")
    values: dict[int, float] = {}
    for lag in lags:
        pairs = pd.DataFrame({"a": series, "b": series.shift(lag)}).dropna()
        if len(pairs) < 10 or is_degenerate(pairs["a"]) or is_degenerate(pairs["b"]):
            values[int(lag)] = float("nan")
        else:
            values[int(lag)] = float(pairs["a"].corr(pairs["b"]))
    return pd.Series(values, name="autocorrelation").rename_axis("lag")


def rank_stability(
    ranks: pd.Series[float],
    *,
    horizons: tuple[int, ...] = DEFAULT_RANK_HORIZONS,
) -> pd.Series[float]:
    """Persistence of a pool's cross-sectional rank.

    Formula
    -------
    For each horizon ``k``, the Spearman correlation between the pool's rank at
    ``t`` and its rank at ``t + k``, over all ``t`` with both observed.

    Parameters
    ----------
    ranks
        The pool's cross-sectional rank through time, from
        :func:`lendstats.metrics.crosssection.cross_sectional_ranks`. Rank 1 is the
        highest APY.
    horizons
        Forward horizons in days.

    Returns
    -------
    pandas.Series
        Indexed by horizon, values in ``[-1, 1]``. ``NaN`` with fewer than ten
        overlapping pairs.

    Notes
    -----
    A pool whose rank persists is one whose advantage is structural. A pool whose
    rank at ``t + 30`` is uncorrelated with its rank at ``t`` is one where "currently
    the highest-yielding USDC pool" carries no information about next month.

    Because rank depends on the composition of the universe, this statistic is only
    comparable within one configured universe and changes if you add or remove
    markets. It is not a market-wide measurement.
    """
    series = pd.to_numeric(ranks, errors="coerce").astype("float64")
    values: dict[int, float] = {}
    for horizon in horizons:
        pairs = pd.DataFrame({"now": series, "later": series.shift(-horizon)}).dropna()
        if len(pairs) < 10 or is_degenerate(pairs["now"]) or is_degenerate(pairs["later"]):
            values[int(horizon)] = float("nan")
        else:
            values[int(horizon)] = float(pairs["now"].corr(pairs["later"], method="spearman"))
    return pd.Series(values, name="rank_stability").rename_axis("horizon_days")
