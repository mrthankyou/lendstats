"""Realised yield: what a deposit actually earned, not what was advertised.

Every function here derives from the NAV index (:mod:`lendstats.nav`), never from
averaging the APY column. Averaging quoted APYs answers "what was the typical
advertised rate", which is a different - and consistently more flattering - question
than "what did a deposit earn".

The two are related exactly, not approximately. With no gaps::

    realised_yield = exp(mean(log(1 + apy))) - 1 = geometric mean APY
    arithmetic mean APY - geometric mean APY  >=  0        (Jensen)

so the arithmetic mean of a quoted APY series is an upper bound on realised yield,
and the size of the gap is itself a volatility measurement. That gap is reported by
:func:`mean_gap`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..constants import DAYS_PER_YEAR, DEFAULT_WINDOWS, MIN_OBS_FOR_STATISTIC
from ..nav import annualise_growth
from .base import finite

__all__ = [
    "arithmetic_mean_apy",
    "calendar_year_summary",
    "geometric_mean_apy",
    "mean_gap",
    "realized_minus_quoted",
    "realized_yield",
    "rolling_realized_yield",
    "yield_summary",
]

YieldBasis = str  # "calendar" | "observed"


def realized_yield(
    nav: pd.Series[float],
    *,
    window: int | None = None,
    basis: YieldBasis = "calendar",
    end: pd.Timestamp | None = None,
) -> float:
    """Trailing realised annualised yield from a NAV index.

    Formula
    -------
    ``(NAV_end / NAV_start) ** (365 / days) - 1``, where ``days`` is the elapsed
    calendar days between the two NAV observations.

    Parameters
    ----------
    nav
        Daily NAV index from :func:`lendstats.nav.nav_index`.
    window
        Trailing window in days. ``None`` uses the full history.
    basis
        ``"calendar"``
            Annualise over elapsed calendar days. Days lost to a data gap earned
            nothing under ``gap_policy="skip"``, so this **understates** yield across
            a gap - a signed, bounded, documented bias.
        ``"observed"``
            Annualise over the number of *observed* days only, which imputes the
            gap by assuming it behaved like the observed days. Use when you believe
            the gap is a reporting failure rather than a real halt in accrual.
    end
        Right edge of the window. Defaults to the last NAV observation.

    Returns
    -------
    float
        Annualised yield as a decimal, or ``NaN`` if the window contains fewer than
        two usable NAV points or the elapsed span is zero.

    Assumptions
    -----------
    Continuous reinvestment at the quoted rate, no deposit or withdrawal fees, no
    gas, and - if the NAV is ``nav_total`` - costless harvesting and sale of reward
    tokens. See :mod:`lendstats.nav`.

    Failure modes
    -------------
    Short windows amplify artifacts: a 7-day window applies an exponent of 52.1, so
    one bad day moves the answer by fifty times its own size. Always read
    ``quality.n_outliers`` next to a 7-day number.

    Examples
    --------
    >>> import pandas as pd
    >>> from lendstats.nav import nav_index
    >>> idx = pd.date_range("2024-01-01", periods=366)
    >>> nav = nav_index(pd.Series(0.05, index=idx))
    >>> round(realized_yield(nav), 6)
    0.05
    """
    clean = nav.dropna()
    if len(clean) < 2:
        return float("nan")
    right = pd.Timestamp(end).normalize() if end is not None else clean.index.max()
    clean = clean[clean.index <= right]
    if len(clean) < 2:
        return float("nan")

    if window is not None:
        left = right - pd.Timedelta(days=int(window))
        clean = clean[clean.index >= left]
        if len(clean) < 2:
            return float("nan")

    start_value = float(clean.iloc[0])
    end_value = float(clean.iloc[-1])
    if basis == "observed":
        days = float(len(clean) - 1)
    elif basis == "calendar":
        days = float((clean.index[-1] - clean.index[0]).days)
    else:
        raise ValueError(f"unknown basis {basis!r}; expected 'calendar' or 'observed'")
    if start_value <= 0.0 or days <= 0.0:
        return float("nan")
    return annualise_growth(end_value / start_value, days)


def rolling_realized_yield(
    nav: pd.Series[float],
    window: int,
) -> pd.Series[float]:
    """Trailing realised annualised yield at every date.

    Parameters
    ----------
    nav
        NAV index. Any ``DatetimeIndex`` is accepted: the lookback is taken **by
        calendar date**, not by row position, so a ragged or partially observed index
        yields ``NaN`` where the date ``window`` days earlier was not observed rather
        than silently pairing two far-apart rows. Gaps present as ``NaN`` propagate as
        ``NaN``.
    window
        Trailing window in **days**.

    Returns
    -------
    pandas.Series
        Annualised yield as a decimal, on the input's index. ``NaN`` for the first
        ``window`` days and wherever the lookback date is unobserved.

    Notes
    -----
    This is the series that :func:`lendstats.metrics.stability.yield_drawdown`
    operates on, and the one to plot when someone asks "how has the yield moved".
    The quoted-APY series is noisier and forward-looking; this one is what was
    actually delivered.

    Failure modes
    -------------
    With a non-``DatetimeIndex`` the lookback falls back to a positional shift, in
    which case ``window`` means *rows* and the caller is responsible for the rows
    being one day apart.
    """
    if window <= 0:
        raise ValueError("window must be a positive number of days")
    if len(nav) <= 1:
        return pd.Series(np.nan, index=nav.index, dtype="float64")

    if isinstance(nav.index, pd.DatetimeIndex):
        # Look back by date. A positional shift would, on a ragged index, divide two
        # observations months apart and then annualise as if they were `window` days
        # apart - a wrong answer that looks entirely plausible.
        grid = pd.date_range(nav.index.min(), nav.index.max(), freq="D")
        on_grid = nav.reindex(grid)
        ratio = (on_grid / on_grid.shift(window)).reindex(nav.index)
    else:
        if len(nav) <= window:
            return pd.Series(np.nan, index=nav.index, dtype="float64")
        ratio = nav / nav.shift(window)

    positive = ratio.where(ratio > 0)
    return positive ** (DAYS_PER_YEAR / float(window)) - 1.0


def arithmetic_mean_apy(apy: pd.Series[float]) -> float:
    """Simple mean of the quoted APY series.

    Returns
    -------
    float
        ``mean(apy)``, or ``NaN`` with fewer than three finite observations.

    Notes
    -----
    Reported because it is what most dashboards show, and because its distance from
    :func:`geometric_mean_apy` is informative. It is **not** an estimate of what a
    deposit earned; see :func:`mean_gap`.
    """
    clean = finite(apy)
    if len(clean) < MIN_OBS_FOR_STATISTIC:
        return float("nan")
    return float(clean.mean())


def geometric_mean_apy(apy: pd.Series[float]) -> float:
    """Geometric mean of the quoted APY series.

    Formula
    -------
    ``exp(mean(log(1 + apy))) - 1``.

    Returns
    -------
    float
        Decimal rate, or ``NaN`` with fewer than three finite observations or if any
        observation is at or below ``-100%``.

    Notes
    -----
    With complete data this is *identically* the realised yield of the NAV index
    over the same span - the ``1/365`` exponent inside the daily factor and the
    ``365/N`` exponent in the annualisation cancel exactly. It is reported
    separately because the identity breaks in the presence of gaps, and the size of
    the break is a useful diagnostic.
    """
    clean = finite(apy)
    if len(clean) < MIN_OBS_FOR_STATISTIC:
        return float("nan")
    gross = clean + 1.0
    if bool((gross <= 0.0).any()):
        return float("nan")
    return float(np.exp(np.log(gross).mean()) - 1.0)


def mean_gap(apy: pd.Series[float]) -> float:
    """Arithmetic minus geometric mean APY - a volatility signal in rate units.

    Formula
    -------
    ``arithmetic_mean_apy(apy) - geometric_mean_apy(apy)``.

    Returns
    -------
    float
        Non-negative decimal (Jensen's inequality), or ``NaN``.

    Notes
    -----
    To second order the gap is ``Var(apy) / (2 * (1 + mean(apy)))``, so it scales
    with the *square* of rate dispersion. A pool advertising 8% with a 60 bps gap has
    been far more erratic than one advertising 8% with a 3 bps gap, and a deposit in
    the first earned meaningfully less than the headline.

    Failure modes
    -------------
    Dominated by outliers, because the arithmetic mean is. Compare against the
    flagged-excluded variant in :meth:`lendstats.panel.PoolStats.describe`.
    """
    return arithmetic_mean_apy(apy) - geometric_mean_apy(apy)


def realized_minus_quoted(
    nav: pd.Series[float],
    apy: pd.Series[float],
    *,
    window: int,
    end: pd.Timestamp | None = None,
) -> float:
    """How badly the APY quoted at the start of a window would have misled you.

    Formula
    -------
    ``realized_yield(nav, window) - apy[start_of_window]``.

    Parameters
    ----------
    nav
        Daily NAV index.
    apy
        Quoted APY series on the same index.
    window
        Trailing window in days.
    end
        Right edge; defaults to the last NAV observation.

    Returns
    -------
    float
        Decimal. **Negative** means the pool delivered less than it advertised at
        the moment of deposit, which is the common case for incentive-heavy pools.

    Notes
    -----
    This is the single most direct answer to "can I trust the number on the
    dashboard". Computed across many start dates it becomes a distribution; see
    :func:`yield_summary`, which reports it per window.

    Failure modes
    -------------
    Returns ``NaN`` if the start date of the window has no quote (a gap edge). One
    observation is one draw: a single window straddling a rate spike says little.
    """
    realised = realized_yield(nav, window=window, end=end)
    if not np.isfinite(realised):
        return float("nan")
    clean_nav = nav.dropna()
    if clean_nav.empty:
        return float("nan")
    right = pd.Timestamp(end).normalize() if end is not None else clean_nav.index.max()
    left = right - pd.Timedelta(days=int(window))
    quoted_window = apy[(apy.index >= left)].dropna()
    if quoted_window.empty:
        return float("nan")
    return float(realised - float(quoted_window.iloc[0]))


def yield_summary(
    nav: pd.Series[float],
    apy: pd.Series[float],
    *,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    basis: YieldBasis = "calendar",
) -> pd.DataFrame:
    """Trailing realised yield and quoted-vs-realised spread across several windows.

    Parameters
    ----------
    nav
        Daily NAV index.
    apy
        Quoted APY series on the same index.
    windows
        Trailing windows in days.
    basis
        See :func:`realized_yield`.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``window_days`` with columns:

        ``realized_yield``
            Annualised realised yield, decimal.
        ``quoted_apy_at_start``
            The APY quoted at the left edge of the window, decimal.
        ``realized_minus_quoted``
            Their difference; negative means over-promised.
        ``n_obs``
            NAV observations inside the window.

    Examples
    --------
    >>> import pandas as pd
    >>> from lendstats.nav import nav_index
    >>> idx = pd.date_range("2023-01-01", periods=400)
    >>> apy = pd.Series(0.05, index=idx)
    >>> yield_summary(nav_index(apy), apy, windows=(30, 90)).index.tolist()
    [30, 90]
    """
    rows: list[dict[str, float | int]] = []
    clean_nav = nav.dropna()
    right = clean_nav.index.max() if not clean_nav.empty else None
    for window in windows:
        realised = realized_yield(nav, window=window, basis=basis)
        quoted = float("nan")
        n_obs = 0
        if right is not None:
            left = right - pd.Timedelta(days=int(window))
            in_window = clean_nav[clean_nav.index >= left]
            n_obs = len(in_window)
            quoted_slice = apy[apy.index >= left].dropna()
            if not quoted_slice.empty:
                quoted = float(quoted_slice.iloc[0])
        rows.append(
            {
                "window_days": int(window),
                "realized_yield": realised,
                "quoted_apy_at_start": quoted,
                "realized_minus_quoted": realised - quoted,
                "n_obs": n_obs,
            }
        )
    return pd.DataFrame(rows).set_index("window_days")


def calendar_year_summary(
    nav: pd.Series[float],
    apy: pd.Series[float],
) -> pd.DataFrame:
    """Per-calendar-year realised yield and quoted-APY statistics.

    Parameters
    ----------
    nav
        Daily NAV index.
    apy
        Quoted APY series on the same index.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``year`` with columns ``realized_yield``, ``mean_apy``,
        ``geometric_mean_apy``, ``mean_gap``, ``min_apy``, ``max_apy``, ``n_obs``,
        ``coverage``.

    Notes
    -----
    Partial years (the first and last in a series) are included and their partial
    coverage is reported in the ``coverage`` column - they are annualised, so a
    two-month stub year is a genuine annualised rate over those two months, not a
    two-month return. Read ``coverage`` before comparing years.
    """
    rows: list[dict[str, float | int]] = []
    if nav.dropna().empty:
        return pd.DataFrame(
            columns=[
                "realized_yield",
                "mean_apy",
                "geometric_mean_apy",
                "mean_gap",
                "min_apy",
                "max_apy",
                "n_obs",
                "coverage",
            ],
            index=pd.Index([], name="year", dtype="int64"),
        )
    index = pd.DatetimeIndex(nav.index)
    for year in sorted({int(y) for y in index.year}):
        mask = index.year == year
        nav_year = nav[mask]
        apy_year = apy.reindex(nav.index)[mask]
        days_in_year = 366 if pd.Timestamp(year=year, month=12, day=31).dayofyear == 366 else 365
        n_obs = int(apy_year.notna().sum())
        rows.append(
            {
                "year": year,
                "realized_yield": realized_yield(nav_year),
                "mean_apy": arithmetic_mean_apy(apy_year),
                "geometric_mean_apy": geometric_mean_apy(apy_year),
                "mean_gap": mean_gap(apy_year),
                "min_apy": float(apy_year.min()) if n_obs else float("nan"),
                "max_apy": float(apy_year.max()) if n_obs else float("nan"),
                "n_obs": n_obs,
                "coverage": n_obs / float(days_in_year),
            }
        )
    return pd.DataFrame(rows).set_index("year")
