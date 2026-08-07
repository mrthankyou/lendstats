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

Concentration and influence
---------------------------
:func:`top_k_concentration` and :func:`extreme_influence` answer a different question
from VaR: not *how bad is the tail* but *how much of this number is one day's doing*.
They are the practical form of the fat-tail warning — a mean built from a series where
the top ten days supply half the total is describing an average day that never
happened. Both are exact arithmetic on the sample with no distributional assumption,
so unlike a tail quantile they are as reliable as the data itself.

Note that :func:`top_k_concentration` is the one function here that is **not** in
returns orientation: it apportions a total across days and therefore requires
non-negative contributions. See its docstring.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ..constants import DEFAULT_TAIL_LEVELS, MIN_OBS_FOR_STATISTIC
from .base import ResultMixin, as_timestamp, finite

__all__ = [
    "ExtremeInfluence",
    "PeriodSlices",
    "TailRisk",
    "TopKConcentration",
    "WorstWindow",
    "extreme_influence",
    "historical_cvar",
    "historical_var",
    "slice_periods",
    "tail_risk",
    "tail_table",
    "top_k_concentration",
    "top_k_table",
    "worst_windows",
]

WorstDirection = Literal["min", "max"]

#: Which end of the sample :func:`extreme_influence` deletes.
ExtremeDirection = Literal["abs", "max", "min"]

#: Named statistics accepted by :func:`extreme_influence`.
StatisticName = Literal["mean", "std", "sum"]

#: Default ``k`` values tabulated by :func:`top_k_table`.
DEFAULT_TOP_K = (1, 5, 10, 20)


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


@dataclass(frozen=True, slots=True)
class TopKConcentration(ResultMixin):
    """How much of a total was supplied by its largest few contributions.

    Attributes
    ----------
    k
        Number of largest observations aggregated. Clamped to ``n_obs``, so compare
        it against ``k`` as requested if you passed a large value.
    n_obs
        Finite observations used.
    share
        ``top_total / total``, in ``[0, 1]``. The fraction of the whole that the top
        ``k`` days account for.
    expected_share
        ``k / n_obs`` — the share those days would hold if every day contributed
        equally. The reference point ``share`` should be read against.
    ratio
        ``share / expected_share``. **The headline number.** 1.0 means the top days
        are unremarkable; 10.0 means they carry ten times their equal share.
    total, top_total
        Denominator and numerator of ``share``, in the input's units.
    dates
        Index labels of the top ``k`` observations, largest first.
    units
        Free-text label for the input's units, echoed for display.

    Notes
    -----
    Every field is ``NaN`` (and ``dates`` empty) unless the series is non-negative
    with a strictly positive total. A share of a total is only meaningful when the
    parts cannot cancel: with signs mixed, a "share" can exceed 1 or go negative and
    means nothing. Pass a series of daily contributions — log growth, accrual, volume
    — not a series of returns that can go either way.
    """

    k: int
    n_obs: int
    share: float
    expected_share: float
    ratio: float
    total: float
    top_total: float
    dates: tuple[pd.Timestamp, ...]
    units: str = ""


@dataclass(frozen=True, slots=True)
class ExtremeInfluence(ResultMixin):
    """How much a statistic depends on its most extreme observations.

    Attributes
    ----------
    statistic
        Name of the statistic recomputed.
    k
        Number of observations deleted.
    direction
        Which extreme was deleted: ``"abs"`` largest by magnitude, ``"max"`` largest
        signed, ``"min"`` smallest signed.
    n_obs
        Finite observations in the full sample.
    full
        The statistic on the whole sample.
    reduced
        The statistic with the ``k`` extreme observations removed.
    delta
        ``reduced - full``, in the input's units.
    relative
        ``delta / abs(full)``. **The headline number.** ``-0.42`` means deleting
        those observations cuts the statistic by 42%, so 42% of it was their doing.
        ``NaN`` when ``full`` is zero or non-finite.
    dropped_dates, dropped_values
        What was deleted, most extreme first. Go and look at these dates.
    units
        Free-text label for the input's units, echoed for display.

    Notes
    -----
    This is a jackknife restricted to the tail rather than averaged over every
    leave-one-out sample. The average is not the question — a fat-tailed series has a
    tiny influence for almost every point and an enormous one for a handful, and it is
    the handful that decides whether the number can be quoted.

    A large ``relative`` is not an error. It is the finding: the statistic is a
    description of those specific days, not of the series.
    """

    statistic: str
    k: int
    direction: str
    n_obs: int
    full: float
    reduced: float
    delta: float
    relative: float
    dropped_dates: tuple[pd.Timestamp, ...]
    dropped_values: tuple[float, ...]
    units: str = ""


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


def _empty_concentration(k: int, n: int, units: str) -> TopKConcentration:
    nan = float("nan")
    return TopKConcentration(
        k=int(k),
        n_obs=n,
        share=nan,
        expected_share=nan,
        ratio=nan,
        total=nan,
        top_total=nan,
        dates=(),
        units=units,
    )


def top_k_concentration(
    series: pd.Series[float],
    *,
    k: int = 10,
    units: str = "",
) -> TopKConcentration:
    """What share of a total came from its largest ``k`` contributions.

    Formula
    -------
    With ``x`` sorted descending and ``n`` finite observations::

        share          = sum(x[:k]) / sum(x)
        expected_share = k / n
        ratio          = share / expected_share

    Parameters
    ----------
    series
        Daily **contributions to a total**, all non-negative — daily log growth of a
        NAV index, daily accrual, traded volume. Not a returns series.
    k
        Number of largest observations to aggregate. Clamped to the sample size.
    units
        Free-text unit label carried onto the result.

    Returns
    -------
    TopKConcentration
        All fields ``NaN`` when the series has fewer than three finite observations,
        when ``k < 1``, when any observation is negative, or when the total is not
        strictly positive.

    Interpretation
    --------------
    ``ratio`` is the number to read. On a series whose days are interchangeable it
    sits near 1. On a fat-tailed series it does not, and the distance is a direct
    measure of how much the *mean* of that series is a fiction: if ten days out of
    900 supply half the total, the "average day" describes nothing that happened.

    This is the assumption-free version of the question ``excess_kurtosis`` answers
    badly. It is exact arithmetic on the observed sample, so unlike a moment estimate
    it does not degrade as the tail gets fatter.

    Failure modes
    -------------
    In-sample and period-dependent, like everything else here: the answer is about
    the window you passed, and a window that excludes the interesting days will report
    that nothing interesting happened. It says nothing about whether the concentration
    will persist.

    Requiring non-negativity is a real restriction, not a formality. On a series with
    mixed signs the parts cancel, the denominator can approach zero, and ``share``
    becomes unbounded and meaningless — so ``NaN`` is returned rather than a number.

    Examples
    --------
    >>> import pandas as pd
    >>> flat = pd.Series([1.0] * 100)
    >>> round(top_k_concentration(flat, k=10).ratio, 3)
    1.0
    >>> spiky = pd.Series([0.0] * 99 + [1.0])
    >>> c = top_k_concentration(spiky, k=1)
    >>> c.share, round(c.ratio, 1)
    (1.0, 100.0)
    """
    clean = finite(series)
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC or int(k) < 1:
        return _empty_concentration(k, n, units)
    if bool((clean < 0.0).any()):
        return _empty_concentration(k, n, units)

    total = float(clean.sum())
    if not total > 0.0:
        return _empty_concentration(k, n, units)

    k_eff = min(int(k), n)
    top = clean.nlargest(k_eff)
    top_total = float(top.sum())
    share = top_total / total
    expected_share = k_eff / n
    dates = tuple(ts for ts in (as_timestamp(label) for label in top.index) if ts is not None)
    return TopKConcentration(
        k=k_eff,
        n_obs=n,
        share=share,
        expected_share=expected_share,
        ratio=share / expected_share,
        total=total,
        top_total=top_total,
        dates=dates,
        units=units,
    )


def top_k_table(
    series: pd.Series[float],
    *,
    ks: tuple[int, ...] = DEFAULT_TOP_K,
    units: str = "",
) -> pd.DataFrame:
    """Concentration at several ``k`` values as a tidy frame.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``k`` with columns ``n_obs``, ``share``, ``expected_share``,
        ``ratio``, ``total``, ``top_total``, ``units``. ``dates`` is omitted; call
        :func:`top_k_concentration` for the one ``k`` you care about to get it.

    Notes
    -----
    Read down the ``share`` column rather than at any single row. A share that climbs
    steeply for the first few ``k`` and then flattens is the signature worth acting
    on — it says the total has a small number of authors.
    """
    rows: list[dict[str, object]] = []
    for k in ks:
        result = top_k_concentration(series, k=k, units=units)
        rows.append(
            {
                "k": result.k,
                "n_obs": result.n_obs,
                "share": result.share,
                "expected_share": result.expected_share,
                "ratio": result.ratio,
                "total": result.total,
                "top_total": result.top_total,
                "units": result.units,
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("k")


def _named_statistic(name: StatisticName) -> Callable[[pd.Series[float]], float]:
    if name == "mean":
        return lambda s: float(s.mean())
    if name == "std":
        return lambda s: float(s.std(ddof=1))
    if name == "sum":
        return lambda s: float(s.sum())
    raise ValueError(f"unknown statistic {name!r}; expected 'mean', 'std' or 'sum'")


def extreme_influence(
    series: pd.Series[float],
    *,
    statistic: StatisticName | Callable[[pd.Series[float]], float] = "mean",
    k: int = 1,
    direction: ExtremeDirection = "abs",
    units: str = "",
) -> ExtremeInfluence:
    """Recompute a statistic with the ``k`` most extreme observations deleted.

    Formula
    -------
    With ``S`` the statistic and ``x_(k)`` the ``k`` most extreme observations::

        full     = S(x)
        reduced  = S(x with x_(k) removed)
        relative = (reduced - full) / abs(full)

    Parameters
    ----------
    series
        Daily series. Any orientation; nothing here assumes a sign convention.
    statistic
        ``"mean"``, ``"std"`` (sample, ``ddof=1``) or ``"sum"``, or any callable
        taking a ``pd.Series`` and returning a float.
    k
        Number of observations to delete. Must leave at least three behind.
    direction
        ``"abs"``
            Delete the largest by magnitude. The default, and what you want for a
            two-sided series such as daily rate changes.
        ``"max"`` / ``"min"``
            Delete the largest / smallest signed values. Use when only one side is
            the concern.
    units
        Free-text unit label carried onto the result.

    Returns
    -------
    ExtremeInfluence
        Numeric fields ``NaN`` when ``k < 1`` or when fewer than three observations
        would remain — the point of the exercise is to compare two usable samples.

    Interpretation
    --------------
    ``relative`` is the number to read, and it is best stated as a sentence: a
    ``relative`` of ``-0.42`` on ``statistic="std"`` with ``k=1`` means *42% of this
    pool's rate volatility is one day*. Whether that invalidates the number is a
    judgement, but it should be a conscious one, and without this you would never be
    prompted to make it.

    A useful pairing is ``k=1`` against ``k=5``. If ``k=1`` already moves the
    statistic a long way, the number rests on a single date that you can go and check
    against the quality report — it may simply be a data artifact, in which case
    ``PoolStats.without_outliers()`` is the better tool.

    Failure modes
    -------------
    Deleting observations always shrinks a dispersion statistic somewhat, so a small
    negative ``relative`` on ``"std"`` is expected rather than informative; roughly
    ``k / n`` is the scale of what deletion alone buys you. Read the magnitude, not
    the sign.

    This measures sensitivity within the sample you have. It cannot tell you about a
    large day that has not happened yet, and a series with no extremes yet will look
    reassuringly robust for exactly that reason.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([0.0] * 99 + [100.0])
    >>> r = extreme_influence(s, statistic="mean", k=1)
    >>> r.full, round(r.reduced, 6), round(r.relative, 3)
    (1.0, 0.0, -1.0)
    """
    fn = _named_statistic(statistic) if isinstance(statistic, str) else statistic
    name = statistic if isinstance(statistic, str) else getattr(fn, "__name__", "custom")

    clean = finite(series)
    n = len(clean)
    nan = float("nan")
    k_int = int(k)
    if k_int < 1 or n - k_int < MIN_OBS_FOR_STATISTIC:
        return ExtremeInfluence(
            statistic=str(name),
            k=k_int,
            direction=direction,
            n_obs=n,
            full=nan,
            reduced=nan,
            delta=nan,
            relative=nan,
            dropped_dates=(),
            dropped_values=(),
            units=units,
        )

    if direction == "abs":
        key = clean.abs()
    elif direction in {"max", "min"}:
        key = clean
    else:
        raise ValueError(f"unknown direction {direction!r}; expected 'abs', 'max' or 'min'")

    # Positional selection rather than label-based ``drop``: a duplicated index label
    # would otherwise delete more rows than ``k``, silently.
    order = np.argsort(key.to_numpy(), kind="stable")
    picked = order[:k_int] if direction == "min" else order[::-1][:k_int]
    mask = np.ones(n, dtype=bool)
    mask[picked] = False

    dropped = clean.iloc[picked]
    full = float(fn(clean))
    reduced = float(fn(clean.iloc[mask]))
    delta = reduced - full
    relative = delta / abs(full) if np.isfinite(full) and full != 0.0 else nan
    dates = tuple(ts for ts in (as_timestamp(label) for label in dropped.index) if ts is not None)
    return ExtremeInfluence(
        statistic=str(name),
        k=k_int,
        direction=direction,
        n_obs=n,
        full=full,
        reduced=reduced,
        delta=delta,
        relative=float(relative),
        dropped_dates=dates,
        dropped_values=tuple(float(v) for v in dropped.to_numpy()),
        units=units,
    )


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
