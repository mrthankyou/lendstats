"""Rate-to-index conversion: the foundation every other metric stands on.

Read this before using any metric in this library.

The problem
-----------
``apyBase`` at time *t* is a **forward-looking annualised rate observed at t**. It is
not a realised return over *t*, and it is not a price. Feeding an APY series to a
library that expects a price series (``empyrical``, ``quantstats``, anything that
calls ``pct_change`` on its input) produces numbers that are not wrong by a scale
factor - they are answering a different question. ``pct_change`` of an APY series
measures *how fast the quoted rate moved*, and calling the result a "return" and its
standard deviation "volatility" silently substitutes rate instability for
investment risk. The Sharpe ratio of that quantity has no interpretation at all.

The fix
-------
Build a synthetic NAV index - the value of one unit deposited at the start and left
to compound at the quoted rate - and derive returns from *that*::

    daily_factor_t = (1 + apy_t) ** (1 / 365)          # compounding="apy"
    daily_factor_t = 1 + apy_t / 365                   # compounding="apr"
    NAV_t          = NAV_0 * prod_{i < t} daily_factor_i

Note the strict inequality: ``NAV_t`` reflects rates quoted strictly *before* ``t``,
so ``NAV_t1 / NAV_t0`` is a genuinely realisable, non-anticipating growth factor over
``[t0, t1)``. A rate quoted on the final day has not earned anything yet.

Three indices per pool
----------------------
``nav_base``
    Compounds ``apy_base`` only. **This is the honest one.** Use it unless you have a
    specific reason not to.
``nav_reward``
    Compounds ``apy_reward`` only. Useful for decomposition, meaningless alone.
``nav_total``
    Compounds ``apy_base + apy_reward``. This assumes incentive tokens are harvested
    continuously, sold instantly, at zero gas cost, zero slippage and zero price
    decline between accrual and sale. Every one of those assumptions fails in
    practice and all of them fail in the same direction, so ``nav_total`` is an
    **upper bound on realisable yield**, not an estimate of it.

Gaps
----
The series is reindexed onto a strict daily grid. Runs of missing days up to
``max_staleness_days`` are forward-filled; longer runs become ``NaN`` and are
recorded as gaps. Nothing is ever interpolated - an interpolated rate is a number
nobody observed, and it would propagate into every downstream statistic as if it had
been measured.

Gap days contribute a factor of exactly ``1.0`` to the NAV product
(``gap_policy="skip"``, the default): the position is assumed to earn nothing while
unobserved. This **biases realised yield downward** by roughly
``r * gap_days / 365`` over a window containing the gap - about 4 bps for a 5% pool
across a 30-day blackout. No NAV *level* is reported on the gap days themselves
(they are ``NaN``), which is what lets
:func:`~lendstats.metrics.yield_.realized_yield` annualise over observed days rather
than calendar days when you ask it to. The alternative, ``gap_policy="break"``,
refuses to produce a NAV level after the first long gap at all. Choose ``"break"``
when you would rather see ``NaN`` than a mild, signed, documented bias.

See Also
--------
lendstats.metrics.quality : gap inventory and coverage, which quantify the bias above.
docs/methodology.md : full derivation and error analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .constants import DAYS_PER_YEAR, NAV_BASE_VALUE, Compounding
from .metrics.base import ResultMixin

__all__ = [
    "GapPolicy",
    "GapRecord",
    "annualise_growth",
    "daily_factor",
    "log_returns",
    "nav_index",
    "to_daily_grid",
]

GapPolicy = Literal["skip", "break"]


@dataclass(frozen=True, slots=True)
class GapRecord(ResultMixin):
    """One run of consecutive missing days too long to forward-fill.

    Attributes
    ----------
    start, end
        First and last missing calendar day, inclusive.
    length_days
        ``(end - start).days + 1``.
    """

    start: pd.Timestamp
    end: pd.Timestamp
    length_days: int


def daily_factor(
    apy: pd.Series[float],
    *,
    compounding: Compounding = "apy",
) -> pd.Series[float]:
    """Convert an annualised rate series into per-day growth factors.

    Parameters
    ----------
    apy
        Annualised rate as a **decimal** (0.042 == 4.2%), indexed by date.
    compounding
        ``"apy"``
            Treat the quote as an annual percentage *yield*, already inclusive of
            compounding: ``f = (1 + r) ** (1/365)``. This is DefiLlama's convention
            and the default.
        ``"apr"``
            Treat the quote as a simple annual rate: ``f = 1 + r/365``.

    Returns
    -------
    pandas.Series
        Per-day growth factors, same index. ``NaN`` where the input is ``NaN``.

    Notes
    -----
    The two conventions differ by roughly ``r**2 / (2 * 365)`` per day - about 0.7 bps
    per year at r = 5%, but 45 bps per year at r = 40%. The difference is negligible
    for stablecoin base rates and material for incentive spikes, which is exactly why
    the choice is a parameter rather than a hard-coded constant.

    Rates at or below ``-100%`` are not representable (a NAV cannot go negative) and
    return ``NaN``. Such a value in DefiLlama data is an artifact, not a rate.

    Examples
    --------
    >>> import pandas as pd
    >>> f = daily_factor(pd.Series([0.05]), compounding="apy")
    >>> round(float(f.iloc[0]), 8)
    1.00013368
    >>> round(float(daily_factor(pd.Series([0.05]), compounding="apr").iloc[0]), 8)
    1.00013699
    """
    rate = pd.to_numeric(apy, errors="coerce").astype("float64")
    rate = rate.where(rate > -1.0)
    if compounding == "apr":
        return rate.div(DAYS_PER_YEAR).add(1.0)
    if compounding == "apy":
        return (rate + 1.0) ** (1.0 / DAYS_PER_YEAR)
    raise ValueError(f"unknown compounding {compounding!r}; expected 'apy' or 'apr'")


def nav_index(
    apy: pd.Series[float],
    *,
    compounding: Compounding = "apy",
    initial: float = NAV_BASE_VALUE,
    gap_policy: GapPolicy = "skip",
) -> pd.Series[float]:
    """Build a synthetic NAV index from an annualised rate series.

    Parameters
    ----------
    apy
        Annualised rate as a decimal, on a daily index (use :func:`to_daily_grid`
        first). ``NaN`` marks an unobserved day.
    compounding
        See :func:`daily_factor`.
    initial
        Value of the index on its first date. Only ratios of the index are
        meaningful, so this is cosmetic.
    gap_policy
        ``"skip"``
            Unobserved days contribute a factor of 1.0 (no accrual). Biases realised
            yield **downward**; see the module docstring.
        ``"break"``
            The index becomes ``NaN`` from the first unobserved day onward, so no
            statistic can span a gap.

    Returns
    -------
    pandas.Series
        The NAV index, same index as ``apy``, starting at ``initial``.

    Notes
    -----
    ``NAV_t`` uses only rates quoted strictly before ``t``. Consequently the final
    observation's rate never affects the index, and ``NAV_t1 / NAV_t0`` is always a
    realisable growth factor over ``[t0, t1)``.

    The index is monotonically non-decreasing whenever every observed rate is
    non-negative - which is the normal case for a supply rate, and the reason NAV
    *drawdown* is a near-useless statistic here. See
    :func:`lendstats.metrics.stability.yield_drawdown`.

    Examples
    --------
    >>> import pandas as pd
    >>> idx = pd.date_range("2024-01-01", periods=4, freq="D")
    >>> nav = nav_index(pd.Series([0.10, 0.10, 0.10, 0.10], index=idx))
    >>> float(nav.iloc[0])
    1.0
    >>> bool(nav.is_monotonic_increasing)
    True
    """
    factors = daily_factor(apy, compounding=compounding)
    if factors.empty:
        return pd.Series(dtype="float64", index=apy.index)

    observed = factors.notna()
    if gap_policy == "break":
        # Everything from the first missing observation onward is unknowable.
        reportable = observed.cumprod().astype(bool)
        filled = factors.where(observed, other=np.nan)
    elif gap_policy == "skip":
        # The index resumes after a gap, but the gap days themselves have no
        # observed rate, so no NAV level is reported for them.
        reportable = observed
        filled = factors.fillna(1.0)
    else:
        raise ValueError(f"unknown gap_policy {gap_policy!r}; expected 'skip' or 'break'")

    # NAV_t uses factors strictly before t: shift the cumulative product by one day.
    cumulative = filled.cumprod().shift(1)
    if len(cumulative) > 0:
        cumulative.iloc[0] = 1.0
    nav = cumulative.astype("float64") * float(initial)
    return nav.where(reportable)


def log_returns(nav: pd.Series[float]) -> pd.Series[float]:
    """Daily log returns of a NAV index.

    Parameters
    ----------
    nav
        A NAV index from :func:`nav_index` (strictly positive where observed).

    Returns
    -------
    pandas.Series
        ``log(NAV_t / NAV_{t-1})``, first element ``NaN``, same index.

    Notes
    -----
    Log returns are used rather than simple returns because they add across time,
    which keeps the volatility annualisation ``sigma * sqrt(365)`` internally
    consistent. For daily lending returns (order 1e-4) the two differ by less than
    1e-8, so the choice is about consistency, not accuracy.
    """
    positive = nav.where(nav > 0)
    logged = pd.Series(
        np.log(positive.to_numpy(dtype="float64")), index=positive.index, dtype="float64"
    )
    return logged.diff()


def annualise_growth(growth_factor: float, days: float) -> float:
    """Convert a realised growth factor over ``days`` into an annualised rate.

    Parameters
    ----------
    growth_factor
        ``NAV_end / NAV_start``. Must be strictly positive.
    days
        Elapsed days the growth accrued over. Must be strictly positive.

    Returns
    -------
    float
        ``growth_factor ** (365 / days) - 1``, as a decimal. ``NaN`` if either input
        is non-positive or non-finite.

    Notes
    -----
    This is geometric (compounded) annualisation, matching the ``"apy"`` convention.
    Short windows amplify: a 7-day window raises the observed factor to the power
    52.1, so a single artifact day is magnified fifty-fold. Prefer 30 days or longer
    for anything load-bearing, and read the outlier flags in the quality report.

    Examples
    --------
    >>> round(annualise_growth(1.05, 365), 10)
    0.05
    >>> round(annualise_growth(1.004, 30), 6)
    0.050283
    """
    if not (np.isfinite(growth_factor) and np.isfinite(days)):
        return float("nan")
    if growth_factor <= 0.0 or days <= 0.0:
        return float("nan")
    return float(growth_factor ** (DAYS_PER_YEAR / days) - 1.0)


def to_daily_grid(
    frame: pd.DataFrame,
    *,
    max_staleness_days: int,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, list[GapRecord]]:
    """Reindex a date-indexed frame onto a strict daily grid.

    Parameters
    ----------
    frame
        Date-indexed frame with a unique, sorted ``DatetimeIndex``.
    max_staleness_days
        Maximum run of consecutive missing days that may be forward-filled. Runs
        longer than this are left as ``NaN`` **in full** - including the first
        ``max_staleness_days`` of the run, so that a long gap is never partially
        papered over.
    start, end
        Optional grid bounds. Default to the first and last observed dates.

    Returns
    -------
    frame : pandas.DataFrame
        Reindexed to every calendar day in ``[start, end]``.
    gaps : list of GapRecord
        Every run of missing days strictly longer than ``max_staleness_days``.

    Notes
    -----
    Forward-fill, not interpolation. A forward-filled rate is a statement that the
    last observed quote still stood; an interpolated one is a number nobody ever
    observed. The former is an assumption you can reason about, the latter is
    fabrication.

    Examples
    --------
    >>> import pandas as pd
    >>> idx = pd.to_datetime(["2024-01-01", "2024-01-03", "2024-01-10"])
    >>> f = pd.DataFrame({"apy_base": [0.05, 0.06, 0.07]}, index=idx)
    >>> grid, gaps = to_daily_grid(f, max_staleness_days=3)
    >>> len(grid), [g.length_days for g in gaps]
    (10, [6])
    >>> bool(grid["apy_base"].loc["2024-01-02"] == 0.05)   # filled, within tolerance
    True
    >>> bool(grid["apy_base"].loc["2024-01-05"] != grid["apy_base"].loc["2024-01-05"])
    True
    """
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise TypeError("to_daily_grid requires a DatetimeIndex")
    if frame.empty:
        return frame.copy(), []

    observed = frame.sort_index()
    lo = pd.Timestamp(start).normalize() if start is not None else observed.index.min()
    hi = pd.Timestamp(end).normalize() if end is not None else observed.index.max()
    if hi < lo:
        return observed.iloc[0:0].copy(), []

    grid = pd.date_range(lo, hi, freq="D", name=observed.index.name or "date")
    reindexed = observed.reindex(grid)

    present = reindexed.notna().any(axis=1).to_numpy()
    gaps = _gap_runs(grid, present, max_staleness_days)

    filled = reindexed.ffill(limit=max_staleness_days) if max_staleness_days > 0 else reindexed
    for gap in gaps:
        filled.loc[gap.start : gap.end, :] = np.nan
    # A leading run of missing days has nothing to fill from; ffill already leaves it NaN.
    return filled, gaps


def _gap_runs(
    grid: pd.DatetimeIndex, present: np.ndarray, max_staleness_days: int
) -> list[GapRecord]:
    """Find runs of absent days longer than ``max_staleness_days``."""
    gaps: list[GapRecord] = []
    run_start: int | None = None
    for i, is_present in enumerate(present):
        if not is_present and run_start is None:
            run_start = i
        elif is_present and run_start is not None:
            gaps.append(_record(grid, run_start, i - 1, max_staleness_days))
            run_start = None
    if run_start is not None:
        gaps.append(_record(grid, run_start, len(present) - 1, max_staleness_days))
    return [g for g in gaps if g.length_days > max_staleness_days]


def _record(grid: pd.DatetimeIndex, lo: int, hi: int, max_staleness_days: int) -> GapRecord:
    del max_staleness_days
    return GapRecord(start=grid[lo], end=grid[hi], length_days=hi - lo + 1)
