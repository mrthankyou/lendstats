"""Tail risk and stress-window slicing.

Sign convention
---------------
Everything here is in **returns orientation**: the series is expressed so that
*larger is better*, and a loss is a negative number. Under that convention, for a
confidence level ``alpha``::

    VaR_alpha  = quantile(x, 1 - alpha)          # e.g. the 5th percentile at 95%
    CVaR_alpha = mean(x | x <= VaR_alpha)        # average of everything worse

so both are typically **negative**, and ``CVaR_alpha <= VaR_alpha`` always holds.
If you prefer losses expressed as positive numbers, negate. The convention is stated
here rather than inferred because getting it backwards silently reverses the ranking
of every pool.

Estimation
----------
Non-parametric throughout: the empirical quantile of the observed sample, with no
distributional assumption. This is honest about what is in the data and useless
about what is not. A 99% VaR estimated from 300 observations is determined by the
worst three days, so its standard error is enormous; a 99% VaR from a sample that
happens to exclude every stress episode is not a tail measurement at all. Read
``n_obs`` and ``n_tail`` on every result, and use the stress-window slicing to look
at the episodes directly rather than trusting a quantile to have captured them.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..constants import DEFAULT_TAIL_LEVELS, MIN_OBS_FOR_STATISTIC
from .base import ResultMixin, as_timestamp, finite

__all__ = [
    "PeriodSlices",
    "TailRisk",
    "WorstWindow",
    "historical_cvar",
    "historical_var",
    "slice_periods",
    "tail_risk",
    "tail_table",
    "worst_windows",
]

WorstDirection = Literal["min", "max"]


@dataclass(frozen=True, slots=True)
class TailRisk(ResultMixin):
    """Historical VaR and CVaR of a series, in returns orientation.

    Attributes
    ----------
    level
        Confidence level, e.g. ``0.95``.
    var
        Empirical ``1 - level`` quantile. Negative for a loss.
    cvar
        Mean of observations at or below ``var``. Always ``<= var``.
    worst
        Minimum observation in the sample.
    worst_date
        Date of that observation.
    n_obs
        Finite observations used.
    n_tail
        Observations in the tail averaged by ``cvar``. **If this is below about 10,
        the CVaR is an average of a handful of points and should be quoted with the
        count attached, not on its own.**
    units
        Units of ``var`` / ``cvar``, echoed for downstream labelling.
    """

    level: float
    var: float
    cvar: float
    worst: float
    worst_date: pd.Timestamp | None
    n_obs: int
    n_tail: int
    units: str = "decimal"


@dataclass(frozen=True, slots=True)
class WorstWindow(ResultMixin):
    """One of the worst rolling windows in a series.

    Attributes
    ----------
    start, end
        Inclusive bounds of the window.
    value
        The aggregated value over the window.
    rank
        1 is the worst.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    value: float
    rank: int


@dataclass(frozen=True, slots=True)
class PeriodSlices(ResultMixin):
    """A labelled stress window and its surrounding context periods.

    Attributes
    ----------
    key, label
        Identifiers of the stress window.
    pre, during, post
        ``(start, end)`` bounds of the three periods, inclusive.
    pad_days
        Length of the pre and post periods.
    """

    key: str
    label: str
    pre: tuple[pd.Timestamp, pd.Timestamp]
    during: tuple[pd.Timestamp, pd.Timestamp]
    post: tuple[pd.Timestamp, pd.Timestamp]
    pad_days: int


def historical_var(series: pd.Series[float], *, level: float = 0.95) -> float:
    """Non-parametric Value at Risk in returns orientation.

    Formula
    -------
    ``quantile(x, 1 - level)`` using linear interpolation between order statistics.

    Parameters
    ----------
    series
        Observations, oriented so that larger is better.
    level
        Confidence level in ``(0, 1)``, e.g. ``0.95``.

    Returns
    -------
    float
        Usually negative. ``NaN`` with fewer than three finite observations or an
        out-of-range level.

    Failure modes
    -------------
    Purely in-sample: the estimate cannot exceed the worst observation ever seen,
    so a young pool always looks safe. There is no extreme-value extrapolation here
    by design - fitting a GPD tail to 200 days of a rate series produces a
    confident-looking number with no support in the data.
    """
    clean = finite(series)
    if len(clean) < MIN_OBS_FOR_STATISTIC or not 0.0 < level < 1.0:
        return float("nan")
    return float(clean.quantile(1.0 - level))


def historical_cvar(series: pd.Series[float], *, level: float = 0.95) -> float:
    """Non-parametric Conditional VaR (expected shortfall), returns orientation.

    Formula
    -------
    ``mean(x | x <= VaR_level)``.

    Parameters
    ----------
    series
        Observations, oriented so that larger is better.
    level
        Confidence level in ``(0, 1)``.

    Returns
    -------
    float
        Always ``<= historical_var(series, level=level)``. ``NaN`` when VaR is
        ``NaN`` or the tail is empty.

    Notes
    -----
    Because the empirical quantile interpolates, the tail set is non-empty whenever
    at least one observation is at or below the quantile - which is guaranteed for
    the minimum. The count is reported by :func:`tail_risk` as ``n_tail``.
    """
    clean = finite(series)
    var = historical_var(clean, level=level)
    if not np.isfinite(var):
        return float("nan")
    tail = clean[clean <= var]
    if tail.empty:
        return float("nan")
    return float(tail.mean())


def tail_risk(
    series: pd.Series[float],
    *,
    level: float = 0.95,
    units: str = "decimal",
) -> TailRisk:
    """VaR, CVaR and worst observation of a series, with tail counts attached.

    Parameters
    ----------
    series
        Observations in returns orientation.
    level
        Confidence level.
    units
        Free-text unit label carried onto the result.

    Returns
    -------
    TailRisk

    Examples
    --------
    >>> import pandas as pd
    >>> x = pd.Series([-0.05, -0.02, 0.0, 0.01, 0.02] * 20)
    >>> r = tail_risk(x, level=0.95)
    >>> r.cvar <= r.var
    True
    """
    clean = finite(series)
    var = historical_var(clean, level=level)
    cvar = historical_cvar(clean, level=level)
    tail = clean[clean <= var] if np.isfinite(var) else clean.iloc[0:0]
    return TailRisk(
        level=float(level),
        var=var,
        cvar=cvar,
        worst=float(clean.min()) if len(clean) else float("nan"),
        worst_date=as_timestamp(clean.idxmin()) if len(clean) else None,
        n_obs=len(clean),
        n_tail=len(tail),
        units=units,
    )


def tail_table(
    series: pd.Series[float],
    *,
    levels: tuple[float, ...] = DEFAULT_TAIL_LEVELS,
    units: str = "decimal",
) -> pd.DataFrame:
    """VaR/CVaR at several confidence levels as a tidy frame.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``level`` with columns ``var``, ``cvar``, ``worst``,
        ``worst_date``, ``n_obs``, ``n_tail``, ``units``.
    """
    rows: list[dict[str, object]] = []
    for level in levels:
        result = tail_risk(series, level=level, units=units)
        # Built field by field rather than via ``to_dict``: the JSON view encodes
        # non-finite floats as None, which is right for JSON and wrong for a frame
        # whose consumers expect NaN.
        rows.append(
            {
                "level": result.level,
                "var": result.var,
                "cvar": result.cvar,
                "worst": result.worst,
                "worst_date": result.worst_date,
                "n_obs": result.n_obs,
                "n_tail": result.n_tail,
                "units": result.units,
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("level")


def worst_windows(
    series: pd.Series[float],
    *,
    window: int,
    n: int = 5,
    aggregate: Literal["sum", "mean", "change"] = "change",
    direction: WorstDirection = "min",
    non_overlapping: bool = True,
) -> pd.DataFrame:
    """The ``n`` worst rolling windows in a series, with dates attached.

    Parameters
    ----------
    series
        Daily series.
    window
        Window length in days.
    n
        Number of windows to return.
    aggregate
        ``"change"``
            Fractional change across the window, ``x_t / x_{t-window} - 1``. Use for
            level series such as TVL.
        ``"mean"``
            Rolling mean of the window. Use for rate or utilisation series.
        ``"sum"``
            Rolling sum. Use for series of daily changes.
    direction
        ``"min"`` for series where small is bad (yield, TVL); ``"max"`` for series
        where large is bad (utilisation).
    non_overlapping
        When ``True`` (default), greedily select windows that do not overlap, so
        that "the five worst weeks" are five distinct weeks rather than five shifted
        views of one bad week. This is the difference between a useful table and a
        misleading one.

    Returns
    -------
    pandas.DataFrame
        Columns ``start``, ``end``, ``value``, ``rank`` sorted worst first.
        ``[start, end]`` is inclusive and matches exactly what the aggregate read:
        for ``"mean"`` and ``"sum"`` that is the ``window`` observations ending at
        ``end``; for ``"change"`` it is the two endpoints ``window`` days apart.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([100.0] * 10 + [50.0] + [100.0] * 10,
    ...               index=pd.date_range("2024-01-01", periods=21))
    >>> worst_windows(s, window=1, n=1)["value"].round(2).tolist()
    [-0.5]
    """
    if window <= 0:
        raise ValueError("window must be a positive number of days")
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    if len(values) <= window:
        return pd.DataFrame(columns=["start", "end", "value", "rank"])

    if aggregate == "change":
        rolled = values / values.shift(window) - 1.0
        # x_t / x_{t-window} reads two endpoints `window` days apart.
        span_days = int(window)
    elif aggregate == "mean":
        rolled = values.rolling(window).mean()
        # A rolling window of `window` observations labelled at its right edge spans
        # `window - 1` days, not `window`.
        span_days = int(window) - 1
    elif aggregate == "sum":
        rolled = values.rolling(window).sum()
        span_days = int(window) - 1
    else:
        raise ValueError(f"unknown aggregate {aggregate!r}")

    rolled = finite(rolled.replace([np.inf, -np.inf], np.nan))
    if rolled.empty:
        return pd.DataFrame(columns=["start", "end", "value", "rank"])

    ordered = rolled.sort_values(ascending=(direction == "min"))
    chosen: list[tuple[pd.Timestamp, pd.Timestamp, float]] = []
    for end_date, value in ordered.items():
        end_ts = as_timestamp(end_date)
        if end_ts is None:  # pragma: no cover - a daily index always has dates
            continue
        start_ts = end_ts - pd.Timedelta(days=span_days)
        if non_overlapping and any(not (end_ts < s or start_ts > e) for s, e, _ in chosen):
            continue
        chosen.append((start_ts, end_ts, float(value)))
        if len(chosen) >= n:
            break

    return pd.DataFrame(
        [{"start": s, "end": e, "value": v, "rank": i + 1} for i, (s, e, v) in enumerate(chosen)]
    )


def slice_periods(
    key: str,
    label: str,
    start: dt.date | pd.Timestamp,
    end: dt.date | pd.Timestamp,
    *,
    pad_days: int,
) -> PeriodSlices:
    """Build pre / during / post bounds around a labelled stress window.

    Parameters
    ----------
    key, label
        Identifiers copied onto the result.
    start, end
        Inclusive bounds of the stress episode.
    pad_days
        Length of the ``pre`` and ``post`` periods, in days.

    Returns
    -------
    PeriodSlices

    Notes
    -----
    ``pre`` ends the day before ``start`` and ``post`` begins the day after ``end``,
    so the three periods are disjoint and jointly cover a contiguous span. Nothing
    here asserts that the labelled window is the *correct* boundary of the episode -
    that is a judgement, it lives in your config, and the shipped defaults are
    explicitly not authoritative.
    """
    during_start = pd.Timestamp(start).normalize()
    during_end = pd.Timestamp(end).normalize()
    pad = pd.Timedelta(days=int(pad_days))
    one_day = pd.Timedelta(days=1)
    return PeriodSlices(
        key=key,
        label=label,
        pre=(during_start - pad, during_start - one_day),
        during=(during_start, during_end),
        post=(during_end + one_day, during_end + pad),
        pad_days=int(pad_days),
    )
