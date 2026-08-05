"""Yield composition: how much of the headline is base rate and how much is subsidy.

Base yield is paid by borrowers and persists as long as there is borrowing demand.
Reward yield is paid by a treasury and persists as long as the treasury chooses to
pay it. They are different instruments wearing the same number, and separating them
is most of what "is this yield real" means in practice.

Nothing here recommends anything. It measures how much of a quoted rate is
subsidy, how fast the subsidy has been decaying, what remains if it stops, and
whether the pool's apparent ranking depends on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..constants import DAYS_PER_YEAR, MIN_OBS_FOR_STATISTIC
from .base import ResultMixin, finite, is_degenerate

__all__ = [
    "BaseFloor",
    "EmissionDecay",
    "RewardShare",
    "base_floor",
    "emission_decay",
    "emission_half_life",
    "rank_fragility",
    "reward_share",
    "reward_share_summary",
]

#: Below this R^2 the exponential-decay fit is reported but marked unreliable.
MIN_DECAY_R2 = 0.30


@dataclass(frozen=True, slots=True)
class RewardShare(ResultMixin):
    """Summary of how much of the headline APY is incentive.

    Attributes
    ----------
    current
        Most recent ``apyReward / (apyBase + apyReward)``.
    mean, median
        Averages over the window.
    trend_per_day
        OLS slope of reward share against time, per day. Negative means the pool has
        been weaning off incentives.
    trend_r_squared
        Fit quality of that trend. A low value means the share is moving, but not
        in a straight line - read the series, not the slope.
    days_reward_positive
        Number of days with a strictly positive reward APY.
    n_obs
        Finite observations used.
    """

    current: float
    mean: float
    median: float
    trend_per_day: float
    trend_r_squared: float
    days_reward_positive: int
    n_obs: int


@dataclass(frozen=True, slots=True)
class EmissionDecay(ResultMixin):
    """Log-linear decay fit of the reward APY.

    Attributes
    ----------
    slope_per_day
        Slope of ``log(apyReward)`` against time, per day. Negative means decaying.
    half_life_days
        ``-ln(2) / slope`` when the slope is negative, else ``NaN``.
    r_squared
        Fit quality.
    reliable
        ``True`` only when ``r_squared >= 0.30``, the slope is negative and finite,
        and at least ten positive reward observations entered the fit.
    implied_reward_apy_in_90d
        Extrapolated reward APY 90 days past the last observation, decimal. Reported
        only when ``reliable``; otherwise ``NaN``.
    n_obs
        Positive reward observations used.
    note
        Why the fit is or is not reliable.
    """

    slope_per_day: float
    half_life_days: float
    r_squared: float
    reliable: bool
    implied_reward_apy_in_90d: float
    n_obs: int
    note: str


@dataclass(frozen=True, slots=True)
class BaseFloor(ResultMixin):
    """Percentiles of the base APY - the yield that survives if incentives stop.

    Attributes
    ----------
    p05, p25, p50
        5th, 25th and 50th percentiles of ``apyBase`` over the window, decimal.
    current
        Most recent base APY.
    fraction_below_p25_last_30d
        Share of the last 30 days spent below the full-window 25th percentile, a
        crude check on whether the pool is currently in its own lower tail.
    n_obs
        Finite observations used.
    """

    p05: float
    p25: float
    p50: float
    current: float
    fraction_below_p25_last_30d: float
    n_obs: int


def reward_share(
    apy_base: pd.Series[float],
    apy_reward: pd.Series[float],
) -> pd.Series[float]:
    """Fraction of total APY that comes from incentives.

    Formula
    -------
    ``apyReward_t / (apyBase_t + apyReward_t)``.

    Parameters
    ----------
    apy_base, apy_reward
        Decimal APY series on a common daily index.

    Returns
    -------
    pandas.Series
        Values in ``[0, 1]`` for non-negative inputs. ``NaN`` where the denominator
        is zero or either input is missing.

    Failure modes
    -------------
    Undefined when total APY is zero - a genuinely dead pool has no composition. A
    negative base APY (an upstream artifact) can push the ratio outside ``[0, 1]``;
    such values are returned as computed rather than clipped, so they remain visible
    as the data errors they are.
    """
    base = pd.to_numeric(apy_base, errors="coerce").astype("float64")
    reward = pd.to_numeric(apy_reward, errors="coerce").astype("float64")
    total = base + reward
    share = pd.Series(np.nan, index=base.index, dtype="float64")
    usable = total.notna() & (total != 0.0)
    share[usable] = reward[usable] / total[usable]
    return share


def reward_share_summary(
    apy_base: pd.Series[float],
    apy_reward: pd.Series[float],
) -> RewardShare:
    """Current level, average and trend of the reward share.

    Parameters
    ----------
    apy_base, apy_reward
        Decimal APY series on a common daily index.

    Returns
    -------
    RewardShare

    Notes
    -----
    The trend is a straight-line OLS fit against day index. It is a summary, not a
    forecast: incentive programmes end in steps, not slopes, and a programme that
    terminates on a governance vote will show a gentle negative trend right up until
    the day it goes to zero. Read ``trend_r_squared`` and the raw series.
    """
    share = finite(reward_share(apy_base, apy_reward))
    reward = finite(apy_reward)
    n = len(share)
    if n < MIN_OBS_FOR_STATISTIC:
        return RewardShare(
            current=float("nan"),
            mean=float("nan"),
            median=float("nan"),
            trend_per_day=float("nan"),
            trend_r_squared=float("nan"),
            days_reward_positive=int((reward > 0).sum()),
            n_obs=n,
        )
    day_index = _day_index(share.index)
    slope, r2 = _ols(day_index, share.to_numpy())
    return RewardShare(
        current=float(share.iloc[-1]),
        mean=float(share.mean()),
        median=float(share.median()),
        trend_per_day=slope,
        trend_r_squared=r2,
        days_reward_positive=int((reward > 0).sum()),
        n_obs=n,
    )


def emission_decay(
    apy_reward: pd.Series[float],
    *,
    window: int | None = None,
) -> EmissionDecay:
    """Fit exponential decay to the reward APY and report its half-life.

    Formula
    -------
    OLS of ``log(apyReward_t)`` on ``t`` (days). Under a constant-emission budget
    with a growing deposit base, or a linearly tapering emission schedule, the
    reward APY decays roughly exponentially, so::

        log(reward_t) = a + b * t,   half_life = -ln(2) / b   for b < 0

    Parameters
    ----------
    apy_reward
        Decimal reward APY on a daily index. Non-positive observations are excluded
        from the fit (the logarithm is undefined) but counted in the diagnostics.
    window
        Trailing window in days; ``None`` fits the full history.

    Returns
    -------
    EmissionDecay

    Assumptions
    -----------
    A single exponential regime over the fitted window. Real programmes are
    piecewise: an epoch ends, a new proposal passes, emissions step up. Fitting one
    exponential across a step produces a slope that describes neither regime, which
    is exactly what a low ``r_squared`` is there to tell you.

    Failure modes
    -------------
    ``reliable`` is ``False`` - and the 90-day extrapolation is suppressed - when
    the fit explains less than 30% of the variation, when the slope is non-negative
    (emissions flat or rising, so there is no half-life to report), or when fewer
    than ten positive observations are available. **A half-life from an unreliable
    fit is a spurious number and must not be quoted**; this is why the flag exists
    rather than a bare float.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> idx = pd.date_range("2024-01-01", periods=120)
    >>> decaying = pd.Series(0.10 * np.exp(-np.log(2) / 60 * np.arange(120)), index=idx)
    >>> fit = emission_decay(decaying)
    >>> fit.reliable, round(fit.half_life_days, 1)
    (True, 60.0)
    """
    series = pd.to_numeric(apy_reward, errors="coerce").astype("float64")
    if window is not None and len(series) > 0:
        right = series.index.max()
        series = series[series.index >= right - pd.Timedelta(days=int(window))]

    positive = series[series > 0].dropna()
    n = len(positive)
    if n < 10:
        return EmissionDecay(
            slope_per_day=float("nan"),
            half_life_days=float("nan"),
            r_squared=float("nan"),
            reliable=False,
            implied_reward_apy_in_90d=float("nan"),
            n_obs=n,
            note=(
                "fewer than 10 positive reward observations; "
                "this pool has little or no incentive history to fit"
            ),
        )

    day_index = _day_index(positive.index)
    log_reward = np.log(positive.to_numpy())
    if is_degenerate(day_index):
        return EmissionDecay(
            slope_per_day=float("nan"),
            half_life_days=float("nan"),
            r_squared=float("nan"),
            reliable=False,
            implied_reward_apy_in_90d=float("nan"),
            n_obs=n,
            note="all observations share one date",
        )
    result = stats.linregress(day_index, log_reward)
    slope = float(result.slope)
    r2 = float(result.rvalue) ** 2
    half_life = float(-np.log(2.0) / slope) if slope < 0 else float("nan")
    reliable = bool(slope < 0 and np.isfinite(half_life) and r2 >= MIN_DECAY_R2)

    if reliable:
        horizon = float(day_index[-1]) + 90.0
        implied = float(np.exp(result.intercept + slope * horizon))
        note = f"exponential decay fit, R^2={r2:.2f}"
    else:
        implied = float("nan")
        if slope >= 0:
            note = (
                f"slope is non-negative ({slope:+.2e}/day): emissions are flat or "
                "rising, so no half-life is defined"
            )
        else:
            note = (
                f"poor fit (R^2={r2:.2f} < {MIN_DECAY_R2}); the half-life implied by "
                "this slope would be spurious and is suppressed"
            )
    return EmissionDecay(
        slope_per_day=slope,
        half_life_days=half_life,
        r_squared=r2,
        reliable=reliable,
        implied_reward_apy_in_90d=implied,
        n_obs=n,
        note=note,
    )


def emission_half_life(apy_reward: pd.Series[float], *, window: int | None = None) -> float:
    """Half-life of the reward APY in days, or ``NaN`` if the fit is unreliable.

    Thin wrapper over :func:`emission_decay` that returns ``NaN`` rather than a
    number whenever ``EmissionDecay.reliable`` is ``False``. Use the full result
    when you need to know *why* it is ``NaN``.
    """
    fit = emission_decay(apy_reward, window=window)
    return fit.half_life_days if fit.reliable else float("nan")


def base_floor(apy_base: pd.Series[float]) -> BaseFloor:
    """Percentiles of the base APY: what remains when incentives stop.

    Parameters
    ----------
    apy_base
        Decimal base APY on a daily index.

    Returns
    -------
    BaseFloor

    Notes
    -----
    The 5th percentile is not a floor in any guaranteed sense - it is the level the
    pool spent 5% of the observed window below. If the window contains no period of
    weak borrowing demand, it will be optimistic. Check ``quality.first_obs``: a
    pool whose history begins after the last rate trough has never been tested.
    """
    clean = finite(apy_base)
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC:
        return BaseFloor(
            p05=float("nan"),
            p25=float("nan"),
            p50=float("nan"),
            current=float("nan"),
            fraction_below_p25_last_30d=float("nan"),
            n_obs=n,
        )
    p05, p25, p50 = (float(clean.quantile(q)) for q in (0.05, 0.25, 0.50))
    last_30 = clean.iloc[-30:]
    return BaseFloor(
        p05=p05,
        p25=p25,
        p50=p50,
        current=float(clean.iloc[-1]),
        fraction_below_p25_last_30d=float((last_30 < p25).mean()) if len(last_30) else float("nan"),
        n_obs=n,
    )


def rank_fragility(
    total_rank: pd.Series[float],
    base_rank: pd.Series[float],
) -> pd.DataFrame:
    """Gap between a pool's rank on total APY and its rank on base APY alone.

    Formula
    -------
    ``fragility_t = rank_base_t - rank_total_t``, where rank 1 is the highest yield.

    Parameters
    ----------
    total_rank, base_rank
        The pool's cross-sectional ranks on ``apyBase + apyReward`` and on
        ``apyBase`` alone, from
        :func:`lendstats.metrics.crosssection.cross_sectional_ranks`.

    Returns
    -------
    pandas.DataFrame
        Columns ``total_rank``, ``base_rank``, ``fragility``. A **large positive**
        fragility means the pool ranks far better on headline APY than on base APY:
        it looks good because of emissions.

    Notes
    -----
    Rank-based rather than level-based on purpose. A pool can have a large reward
    share and still be the best base-rate pool in the universe, in which case losing
    its incentives costs it nothing in relative terms. Fragility isolates the pools
    for which that is not true.

    Only comparable within one configured universe; see
    :func:`lendstats.metrics.stability.rank_stability`.
    """
    total = pd.to_numeric(total_rank, errors="coerce").astype("float64")
    base = pd.to_numeric(base_rank, errors="coerce").astype("float64")
    return pd.DataFrame({"total_rank": total, "base_rank": base.reindex(total.index)}).assign(
        fragility=lambda f: f["base_rank"] - f["total_rank"]
    )


# ------------------------------------------------------------------- helpers


def _day_index(index: pd.Index) -> np.ndarray:
    """Convert a DatetimeIndex to float days since its first entry."""
    if isinstance(index, pd.DatetimeIndex):
        return (index - index[0]).days.to_numpy().astype("float64")
    return np.arange(len(index), dtype="float64")


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Return ``(slope, r_squared)`` of a simple OLS fit, or ``(nan, nan)``."""
    if len(x) < MIN_OBS_FOR_STATISTIC or is_degenerate(x) or is_degenerate(y):
        return float("nan"), float("nan")
    result = stats.linregress(x, y)
    return float(result.slope), float(result.rvalue) ** 2


def annualise_daily_rate(daily: float) -> float:
    """Convert a per-day rate to an annualised decimal, for reward-budget arithmetic.

    Formula
    -------
    ``(1 + daily) ** 365 - 1``.
    """
    return float((1.0 + daily) ** DAYS_PER_YEAR - 1.0)
