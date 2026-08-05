"""Liquidity and redemption depth: how much room there was to get out.

Everything here is **descriptive**. The library reports the empirical distribution of
withdrawable liquidity and of a position's size relative to it. It does not simulate
an exit path, model slippage, estimate rate impact, or tell you how large a position
can be - those are modelling questions and they belong to a downstream package
(see the non-goals in the README).

``available_usd`` is DefiLlama's ``tvlUsd`` for the pool, which for a lending pool is
**net** TVL: supply minus borrows, i.e. the liquidity a lender could actually
withdraw on that day. It is not the size of the market. A pool with $1bn supplied and
$990m borrowed reports $10m here, and that $10m is the number that matters when you
want your money back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..constants import DEFAULT_COVERAGE_THRESHOLDS, MIN_OBS_FOR_STATISTIC
from .base import ResultMixin, as_float, finite, is_degenerate

__all__ = [
    "AvailableLiquidity",
    "PositionCoverage",
    "Reflexivity",
    "TvlDynamics",
    "available_liquidity",
    "position_coverage",
    "reflexivity",
    "tvl_drawdown",
    "tvl_dynamics",
]


@dataclass(frozen=True, slots=True)
class AvailableLiquidity(ResultMixin):
    """Distribution of withdrawable liquidity.

    Attributes
    ----------
    current
        Most recent ``available_usd``.
    minimum
        Smallest value observed in the window - the day it would have been hardest
        to exit.
    p05, p25, p50, p75
        Percentiles in USD.
    mean
        Arithmetic mean in USD; reported for completeness and usually less useful
        than ``p05`` for a liquidity question.
    min_date
        Date of ``minimum``.
    n_obs
        Finite observations used.
    """

    current: float
    minimum: float
    p05: float
    p25: float
    p50: float
    p75: float
    mean: float
    min_date: pd.Timestamp | None
    n_obs: int


@dataclass(frozen=True, slots=True)
class PositionCoverage(ResultMixin):
    """How large a given notional would have been relative to available liquidity.

    Attributes
    ----------
    notional_usd
        The position size supplied by the caller.
    current_ratio
        ``notional / available_usd`` on the most recent day.
    median_ratio, p95_ratio, max_ratio
        Distribution of that ratio over the window.
    worst_date
        Date of ``max_ratio``.
    exceedances
        Per-threshold counts and dates: mapping from threshold to
        ``{"n_days", "fraction_of_days", "first_date", "last_date"}``.
    n_obs
        Finite observations used.

    Notes
    -----
    A ratio above 1.0 means the position was larger than everything withdrawable
    that day: a full exit was arithmetically impossible without a borrower repaying
    first. A ratio of 0.25 is the conventional point at which one's own withdrawal
    starts to be a market event rather than a transaction - but that is a
    convention, not a result, which is why the thresholds are a parameter.
    """

    notional_usd: float
    current_ratio: float
    median_ratio: float
    p95_ratio: float
    max_ratio: float
    worst_date: pd.Timestamp | None
    exceedances: dict[str, dict[str, object]]
    n_obs: int


@dataclass(frozen=True, slots=True)
class TvlDynamics(ResultMixin):
    """Growth, decline and outflow statistics of available liquidity.

    Attributes
    ----------
    growth_30d, growth_90d, growth_365d
        Fractional change over the trailing window, ``NaN`` if the window is not
        covered.
    max_drawdown
        Largest peak-to-trough fall in available liquidity as a fraction of the
        peak, in ``[-1, 0]``.
    max_drawdown_peak_date, max_drawdown_trough_date
        Dates bounding that fall.
    worst_1d_outflow, worst_7d_outflow
        Largest one-day and seven-day declines as a fraction of the starting level.
        Negative numbers.
    worst_1d_date, worst_7d_date
        End dates of those windows.
    n_obs
        Finite observations used.

    Notes
    -----
    Unlike NAV drawdown, TVL drawdown *is* meaningful: it is capital flight, and it
    is not an artifact of how the index was constructed. But it conflates two very
    different causes - lenders withdrawing, and borrowers drawing down (which
    reduces net TVL while supply is unchanged). Read it next to utilisation: falling
    net TVL with rising utilisation is borrowing demand, while falling net TVL with
    flat utilisation is lenders leaving.
    """

    growth_30d: float
    growth_90d: float
    growth_365d: float
    max_drawdown: float
    max_drawdown_peak_date: pd.Timestamp | None
    max_drawdown_trough_date: pd.Timestamp | None
    worst_1d_outflow: float
    worst_7d_outflow: float
    worst_1d_date: pd.Timestamp | None
    worst_7d_date: pd.Timestamp | None
    n_obs: int


@dataclass(frozen=True, slots=True)
class Reflexivity(ResultMixin):
    """Lead-lag relationship between capital flows and the rate.

    Attributes
    ----------
    contemporaneous
        Correlation of same-day ``dTVL`` and ``dAPY``.
    apy_leads_tvl
        Mapping from lag (days) to ``corr(dAPY_{t-lag}, dTVL_t)``. Large values mean
        **yield attracts capital**: a rate move is followed by a flow.
    tvl_leads_apy
        Mapping from lag (days) to ``corr(dTVL_{t-lag}, dAPY_t)``. Large *negative*
        values mean **capital suppresses yield**: an inflow is followed by a rate
        fall, which is the mechanical behaviour of a utilisation-driven rate curve.
    best_apy_lead_days, best_tvl_lead_days
        Lag with the largest absolute correlation in each direction.
    dominant_direction
        Which direction has the larger absolute peak correlation:
        ``"apy_leads_tvl"``, ``"tvl_leads_apy"``, or ``"inconclusive"``.
    n_obs
        Overlapping daily changes used.

    Notes
    -----
    Both mechanisms operate simultaneously in a real pool, so this decomposes an
    equilibrium rather than identifying a cause. Correlation at a lag is not
    Granger causality and is certainly not causation; treat the direction as a
    description of the data's shape.
    """

    contemporaneous: float
    apy_leads_tvl: dict[int, float]
    tvl_leads_apy: dict[int, float]
    best_apy_lead_days: int | None
    best_tvl_lead_days: int | None
    dominant_direction: str
    n_obs: int


def available_liquidity(available_usd: pd.Series[float]) -> AvailableLiquidity:
    """Distribution of withdrawable liquidity over the window.

    Parameters
    ----------
    available_usd
        Net TVL in USD on a daily index.

    Returns
    -------
    AvailableLiquidity
        All fields ``NaN`` with fewer than three finite observations.
    """
    clean = finite(available_usd)
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC:
        nan = float("nan")
        return AvailableLiquidity(nan, nan, nan, nan, nan, nan, nan, None, n)
    quantiles = clean.quantile([0.05, 0.25, 0.50, 0.75])
    return AvailableLiquidity(
        current=float(clean.iloc[-1]),
        minimum=float(clean.min()),
        p05=float(quantiles.loc[0.05]),
        p25=float(quantiles.loc[0.25]),
        p50=float(quantiles.loc[0.50]),
        p75=float(quantiles.loc[0.75]),
        mean=float(clean.mean()),
        min_date=pd.Timestamp(clean.idxmin()),
        n_obs=n,
    )


def position_coverage(
    available_usd: pd.Series[float],
    notional_usd: float,
    *,
    thresholds: tuple[float, ...] = DEFAULT_COVERAGE_THRESHOLDS,
) -> PositionCoverage:
    """Historical distribution of ``notional / available_usd``.

    Formula
    -------
    ``ratio_t = notional_usd / available_usd_t``.

    Parameters
    ----------
    available_usd
        Net TVL in USD on a daily index.
    notional_usd
        Position size in USD. Must be positive.
    thresholds
        Ratios at which exceedance counts and dates are reported.

    Returns
    -------
    PositionCoverage

    Notes
    -----
    This is a **backward-looking count of days**, not a probability. "Exceeded 0.5 on
    41 days" is a statement about the observed sample; it becomes a statement about
    the future only under an assumption of stationarity that this library does not
    make on your behalf.

    Days on which available liquidity was zero or missing are excluded rather than
    reported as infinite coverage; they appear in ``quality`` as missing
    observations.

    Failure modes
    -------------
    Returns all-``NaN`` for a non-positive notional or fewer than three finite
    observations.

    Examples
    --------
    >>> import pandas as pd
    >>> avail = pd.Series([100.0, 50.0, 20.0], index=pd.date_range("2024-01-01", periods=3))
    >>> cov = position_coverage(avail, 10.0)
    >>> round(cov.max_ratio, 2)
    0.5
    """
    clean = finite(available_usd)
    clean = clean[clean > 0]
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC or not np.isfinite(notional_usd) or notional_usd <= 0:
        nan = float("nan")
        return PositionCoverage(float(notional_usd), nan, nan, nan, nan, None, {}, n)

    ratio = float(notional_usd) / clean
    exceedances: dict[str, dict[str, object]] = {}
    for threshold in thresholds:
        hits = ratio[ratio > float(threshold)]
        exceedances[f"{threshold:g}"] = {
            "n_days": len(hits),
            "fraction_of_days": float(len(hits)) / float(n),
            "first_date": pd.Timestamp(hits.index.min()) if len(hits) else None,
            "last_date": pd.Timestamp(hits.index.max()) if len(hits) else None,
        }
    return PositionCoverage(
        notional_usd=float(notional_usd),
        current_ratio=float(ratio.iloc[-1]),
        median_ratio=float(ratio.median()),
        p95_ratio=float(ratio.quantile(0.95)),
        max_ratio=float(ratio.max()),
        worst_date=pd.Timestamp(ratio.idxmax()),
        exceedances=exceedances,
        n_obs=n,
    )


def tvl_drawdown(available_usd: pd.Series[float]) -> pd.DataFrame:
    """Decline of available liquidity from its running peak.

    Formula
    -------
    ``drawdown_t = (tvl_t - cummax(tvl)_t) / cummax(tvl)_t``.

    Parameters
    ----------
    available_usd
        Net TVL in USD.

    Returns
    -------
    pandas.DataFrame
        Columns ``tvl``, ``peak``, ``drawdown``. ``drawdown`` is ``NaN`` where the
        running peak is zero or negative.

    Notes
    -----
    This is the one drawdown in this library that maps onto the familiar
    price-series notion, because TVL is a level that can genuinely fall. Contrast
    :func:`lendstats.metrics.stability.yield_drawdown`.
    """
    values = pd.to_numeric(available_usd, errors="coerce").astype("float64")
    peak = values.cummax()
    drawdown = pd.Series(np.nan, index=values.index, dtype="float64")
    usable = peak > 0
    drawdown[usable] = (values[usable] - peak[usable]) / peak[usable]
    return pd.DataFrame({"tvl": values, "peak": peak, "drawdown": drawdown})


def tvl_dynamics(available_usd: pd.Series[float]) -> TvlDynamics:
    """Growth, drawdown and worst-outflow statistics for available liquidity.

    Parameters
    ----------
    available_usd
        Net TVL in USD on a daily index.

    Returns
    -------
    TvlDynamics

    Notes
    -----
    Outflows are measured as fractional changes over fixed 1-day and 7-day windows,
    so a slow bleed of 2% a day for a month registers as a modest 7-day figure and a
    large drawdown. Read both.
    """
    clean = finite(available_usd)
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC:
        nan = float("nan")
        return TvlDynamics(nan, nan, nan, nan, None, None, nan, nan, None, None, n)

    drawdown_frame = tvl_drawdown(clean)
    drawdown = drawdown_frame["drawdown"].dropna()
    if drawdown.empty:
        trough_date = None
        peak_date = None
        max_drawdown = float("nan")
    else:
        trough_date = pd.Timestamp(drawdown.idxmin())
        max_drawdown = float(drawdown.min())
        peak_value = as_float(drawdown_frame.loc[trough_date, "peak"])
        before = drawdown_frame.loc[:trough_date, "tvl"]
        candidates = before[before >= peak_value]
        peak_date = pd.Timestamp(candidates.index[0]) if len(candidates) else None

    change_1d = clean.pct_change(1)
    change_7d = clean.pct_change(7)
    worst_1d = finite(change_1d)
    worst_7d = finite(change_7d)

    return TvlDynamics(
        growth_30d=_trailing_growth(clean, 30),
        growth_90d=_trailing_growth(clean, 90),
        growth_365d=_trailing_growth(clean, 365),
        max_drawdown=max_drawdown,
        max_drawdown_peak_date=peak_date,
        max_drawdown_trough_date=trough_date,
        worst_1d_outflow=float(worst_1d.min()) if len(worst_1d) else float("nan"),
        worst_7d_outflow=float(worst_7d.min()) if len(worst_7d) else float("nan"),
        worst_1d_date=pd.Timestamp(worst_1d.idxmin()) if len(worst_1d) else None,
        worst_7d_date=pd.Timestamp(worst_7d.idxmin()) if len(worst_7d) else None,
        n_obs=n,
    )


def reflexivity(
    available_usd: pd.Series[float],
    apy_base: pd.Series[float],
    *,
    max_lag: int = 14,
) -> Reflexivity:
    """Lead-lag cross-correlation between capital flows and the rate.

    Formula
    -------
    On daily fractional TVL changes ``dT`` and daily APY changes ``dA``::

        apy_leads_tvl[k] = corr(dA_{t-k}, dT_t)      k = 1 .. max_lag
        tvl_leads_apy[k] = corr(dT_{t-k}, dA_t)      k = 1 .. max_lag

    Parameters
    ----------
    available_usd
        Net TVL in USD on a daily index.
    apy_base
        Decimal base APY on the same index. Use base, not total: reward APY is set
        by governance and does not respond to flows through the rate curve.
    max_lag
        Largest lag examined, in days.

    Returns
    -------
    Reflexivity

    Notes
    -----
    The two directions have opposite expected signs, which is what makes the
    decomposition readable. Capital chasing yield gives a **positive**
    ``apy_leads_tvl``; capital suppressing yield gives a **negative**
    ``tvl_leads_apy``, because deposits raise supply, lower utilisation and so lower
    the rate.

    Failure modes
    -------------
    Multiple-comparison pressure: with ``max_lag=14`` there are 28 correlations, so
    the largest one is upward-biased by construction. ``dominant_direction`` is
    reported as ``"inconclusive"`` when neither peak exceeds 0.1 in absolute value.
    Overlapping daily changes are also autocorrelated, so nominal significance
    levels do not apply. Read the profile, not the peak.
    """
    tvl_change = pd.to_numeric(available_usd, errors="coerce").pct_change()
    apy_change = pd.to_numeric(apy_base, errors="coerce").reindex(available_usd.index).diff()
    pairs = pd.DataFrame({"dT": tvl_change, "dA": apy_change}).replace([np.inf, -np.inf], np.nan)
    usable = pairs.dropna()
    n = len(usable)
    if n < 20:
        return Reflexivity(float("nan"), {}, {}, None, None, "insufficient data", n)

    contemporaneous = _corr(usable["dT"], usable["dA"])
    apy_leads: dict[int, float] = {}
    tvl_leads: dict[int, float] = {}
    for lag in range(1, int(max_lag) + 1):
        apy_leads[lag] = _corr(pairs["dA"].shift(lag), pairs["dT"])
        tvl_leads[lag] = _corr(pairs["dT"].shift(lag), pairs["dA"])

    best_apy = _argmax_abs(apy_leads)
    best_tvl = _argmax_abs(tvl_leads)
    peak_apy = abs(apy_leads.get(best_apy, float("nan"))) if best_apy else float("nan")
    peak_tvl = abs(tvl_leads.get(best_tvl, float("nan"))) if best_tvl else float("nan")

    if (
        not (np.isfinite(peak_apy) or np.isfinite(peak_tvl))
        or max(_nan_to_zero(peak_apy), _nan_to_zero(peak_tvl)) < 0.1
    ):
        direction = "inconclusive"
    elif _nan_to_zero(peak_apy) >= _nan_to_zero(peak_tvl):
        direction = "apy_leads_tvl"
    else:
        direction = "tvl_leads_apy"

    return Reflexivity(
        contemporaneous=contemporaneous,
        apy_leads_tvl=apy_leads,
        tvl_leads_apy=tvl_leads,
        best_apy_lead_days=best_apy,
        best_tvl_lead_days=best_tvl,
        dominant_direction=direction,
        n_obs=n,
    )


# ------------------------------------------------------------------- helpers


def _trailing_growth(series: pd.Series[float], days: int) -> float:
    """Fractional change over the trailing ``days``, or ``NaN`` if not covered."""
    if series.empty:
        return float("nan")
    right = series.index.max()
    left = right - pd.Timedelta(days=days)
    window = series[series.index >= left]
    if len(window) < 2 or window.index.min() > left + pd.Timedelta(days=max(days // 10, 1)):
        return float("nan")
    start = float(window.iloc[0])
    if start <= 0:
        return float("nan")
    return float(window.iloc[-1] / start - 1.0)


def _corr(a: pd.Series[float], b: pd.Series[float]) -> float:
    """Pearson correlation on the overlapping finite subset, or ``NaN``."""
    pairs = pd.DataFrame({"a": a, "b": b}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(pairs) < 10 or is_degenerate(pairs["a"]) or is_degenerate(pairs["b"]):
        return float("nan")
    return float(pairs["a"].corr(pairs["b"]))


def _argmax_abs(values: dict[int, float]) -> int | None:
    """Key with the largest absolute finite value, or ``None``."""
    finite_items = {k: v for k, v in values.items() if np.isfinite(v)}
    if not finite_items:
        return None
    return max(finite_items, key=lambda k: abs(finite_items[k]))


def _nan_to_zero(value: float) -> float:
    return 0.0 if not np.isfinite(value) else value
