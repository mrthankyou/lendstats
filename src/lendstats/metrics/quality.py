"""Data-quality provenance. Mandatory, not optional.

Every metric in this library is accompanied by a :class:`QualityReport`. The design
rule is absolute: **a metric computed on insufficient data returns ``NaN`` with a
populated quality report; it never returns a number that looks confident.**

Three things are measured here.

*Coverage* - how much of the requested window was actually observed, and where the
holes are. A 365-day statistic over a series with 40% coverage is not a 365-day
statistic.

*Staleness* - how long ago the last observation was. DefiLlama pools that are
deprecated or renamed stop updating silently; the series does not end, it just stops
moving.

*Outliers* - single-day APY excursions far from a rolling median. In DefiLlama yield
data these are **frequently artifacts** (an adapter misreading a rate, a reward token
priced at a stale quote, a one-block state read) rather than real rate moves, and a
single 4000% day will dominate any mean, any volatility, and any annualised
short-window return. They are flagged, never dropped silently, and headline metrics
are reported both with and without them so the caller can see how much the answer
depends on them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..constants import (
    DEFAULT_MAD_THRESHOLD,
    DEFAULT_MAD_WINDOW,
    DEFAULT_MAX_STALENESS_DAYS,
)
from ..nav import GapRecord
from .base import ResultMixin

__all__ = [
    "MAD_SCALE",
    "QualityReport",
    "coverage",
    "mad_outliers",
    "quality_report",
    "stale_days",
]

#: Consistency constant making the median absolute deviation an unbiased estimator
#: of the standard deviation under normality: 1 / Phi^-1(0.75).
MAD_SCALE = 1.4826


@dataclass(frozen=True, slots=True)
class QualityReport(ResultMixin):
    """Everything a caller needs in order to decide whether to trust a pool's metrics.

    Attributes
    ----------
    key
        Market key this report describes.
    n_obs
        Number of days with at least one observed field on the daily grid.
    n_days
        Number of calendar days in the requested window.
    coverage
        ``n_obs / n_days`` in ``[0, 1]``.
    first_obs, last_obs
        First and last observed dates, or ``None`` for an empty series.
    stale_days
        Calendar days between ``last_obs`` and the end of the requested window. A
        large value means the pool stopped reporting, not that it stopped existing.
    gaps
        Every run of missing days longer than ``max_staleness_days``.
    n_outliers
        Count of APY observations flagged by the MAD detector.
    outlier_dates
        Dates of those observations, oldest first.
    max_gap_days
        Length of the longest recorded gap, ``0`` if there are none.
    fields
        Per-column non-null counts on the daily grid, so a caller can see that (say)
        ``apy_base`` is complete while ``utilisation`` is half missing.
    notes
        Human-readable warnings accumulated during construction.

    Notes
    -----
    ``usable`` is deliberately *not* a single pass/fail score. Whether 70% coverage
    is acceptable depends entirely on the question being asked, and collapsing that
    judgement into a boolean would be exactly the kind of opaque composite this
    library refuses to produce. Read the fields.
    """

    key: str
    n_obs: int
    n_days: int
    coverage: float
    first_obs: pd.Timestamp | None
    last_obs: pd.Timestamp | None
    stale_days: int
    gaps: tuple[GapRecord, ...] = ()
    n_outliers: int = 0
    outlier_dates: tuple[pd.Timestamp, ...] = ()
    max_gap_days: int = 0
    fields: dict[str, int] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def summary_row(self) -> dict[str, Any]:
        """Return the flat columns appended to every ``describe()`` row."""
        return {
            "quality_n_obs": self.n_obs,
            "quality_coverage": self.coverage,
            "quality_first_obs": self.first_obs,
            "quality_last_obs": self.last_obs,
            "quality_stale_days": self.stale_days,
            "quality_n_gaps": len(self.gaps),
            "quality_max_gap_days": self.max_gap_days,
            "quality_n_outliers": self.n_outliers,
        }


def coverage(
    series: pd.Series[Any],
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> float:
    """Fraction of calendar days in ``[start, end]`` with an observation.

    Parameters
    ----------
    series
        Date-indexed series. ``NaN`` counts as unobserved.
    start, end
        Window bounds. Default to the series' own first and last index entries,
        in which case coverage measures *internal* completeness only.

    Returns
    -------
    float
        Value in ``[0, 1]``; ``NaN`` for an empty window.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([1.0, None, 3.0], index=pd.date_range("2024-01-01", periods=3))
    >>> round(coverage(s), 4)
    0.6667
    """
    if len(series) == 0:
        return float("nan")
    index = pd.DatetimeIndex(series.index)
    lo = pd.Timestamp(start).normalize() if start is not None else index.min()
    hi = pd.Timestamp(end).normalize() if end is not None else index.max()
    n_days = int((hi - lo).days) + 1
    if n_days <= 0:
        return float("nan")
    window = series[(index >= lo) & (index <= hi)]
    return float(window.notna().sum()) / float(n_days)


def stale_days(
    series: pd.Series[Any],
    *,
    end: pd.Timestamp | None = None,
) -> int:
    """Calendar days between the last observation and ``end``.

    Parameters
    ----------
    series
        Date-indexed series.
    end
        Reference date; defaults to the last index entry (giving ``0``).

    Returns
    -------
    int
        Non-negative day count. ``0`` for an empty series, which callers should
        read alongside ``n_obs``.
    """
    observed = series.dropna()
    if observed.empty:
        return 0
    last = pd.Timestamp(observed.index.max())
    reference = pd.Timestamp(end).normalize() if end is not None else last
    return max(int((reference - last).days), 0)


def mad_outliers(
    series: pd.Series[float],
    *,
    window: int = DEFAULT_MAD_WINDOW,
    threshold: float = DEFAULT_MAD_THRESHOLD,
) -> pd.Series[bool]:
    """Flag observations far from a rolling median, in units of scaled MAD.

    Formula
    -------
    For a centred rolling window of length ``w``::

        m_t    = median(x_{t-w/2 .. t+w/2})
        MAD_t  = median(|x_i - m_t|) over the same window
        score_t = |x_t - m_t| / (1.4826 * MAD_t)
        flag_t  = score_t > threshold

    Parameters
    ----------
    series
        APY series (decimal). Any numeric series works.
    window
        Rolling window length in observations. Centred, so an outlier is judged
        against its own neighbourhood rather than only its past.
    threshold
        Number of scaled MADs beyond which a point is flagged. The default of 8 is
        deliberately loose: the target is *artifacts*, not merely unusual days, and
        a tight threshold on a fat-tailed rate series flags real moves.

    Returns
    -------
    pandas.Series
        Boolean, same index. ``False`` wherever the score cannot be computed.

    Assumptions
    -----------
    The scaled MAD estimates the local standard deviation exactly only under
    normality; for the fat-tailed daily APY distribution it under-estimates spread,
    making the detector slightly *more* eager than a nominal 8-sigma reading
    suggests. That is the intended direction: over-flagging costs a footnote,
    under-flagging costs a wrong number.

    Failure modes
    -------------
    A locally constant series has ``MAD_t = 0``, so any deviation scores as infinite
    and is flagged. This is correct for a flat rate with one spike day, and is why
    a *sustained* regime shift (which moves the rolling median with it) is not
    flagged. Series shorter than ``max(3, window // 4)`` yield all-``False``.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([0.05] * 20 + [4.0] + [0.05] * 20)
    >>> bool(mad_outliers(s, window=11).iloc[20])
    True
    >>> int(mad_outliers(s, window=11).sum())
    1
    """
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    min_periods = max(3, window // 4)
    if int(values.notna().sum()) < min_periods:
        return pd.Series(False, index=series.index, dtype=bool)

    roll = values.rolling(window=window, center=True, min_periods=min_periods)
    median = roll.median()
    deviation = (values - median).abs()
    mad = deviation.rolling(window=window, center=True, min_periods=min_periods).median()
    scaled = mad * MAD_SCALE

    dev = deviation.to_numpy()
    scale = scaled.to_numpy()
    flags = np.zeros(len(values), dtype=bool)
    computable = np.isfinite(dev) & np.isfinite(scale)
    positive = computable & (scale > 0.0)
    degenerate = computable & (scale <= 0.0)
    flags[positive] = dev[positive] / scale[positive] > threshold
    # Locally constant window: any deviation at all is anomalous.
    flags[degenerate] = dev[degenerate] > 0.0
    return pd.Series(flags, index=series.index, dtype=bool)


def quality_report(
    frame: pd.DataFrame,
    *,
    key: str,
    apy_column: str = "apy_base",
    gaps: list[GapRecord] | tuple[GapRecord, ...] = (),
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
    mad_window: int = DEFAULT_MAD_WINDOW,
    mad_threshold: float = DEFAULT_MAD_THRESHOLD,
    max_staleness_days: int = DEFAULT_MAX_STALENESS_DAYS,
) -> QualityReport:
    """Build the :class:`QualityReport` for one pool's daily frame.

    Parameters
    ----------
    frame
        Daily-grid frame for one pool, as produced by
        :func:`lendstats.nav.to_daily_grid`.
    key
        Market key, echoed into the report.
    apy_column
        Column the outlier detector runs on.
    gaps
        Gap records from :func:`lendstats.nav.to_daily_grid`.
    start, end
        Requested window bounds, used for coverage and staleness. Default to the
        frame's own bounds.
    mad_window, mad_threshold
        Outlier detector settings; see :func:`mad_outliers`.
    max_staleness_days
        Used only to phrase the staleness note.

    Returns
    -------
    QualityReport

    Examples
    --------
    >>> import pandas as pd
    >>> idx = pd.date_range("2024-01-01", periods=5)
    >>> f = pd.DataFrame({"apy_base": [0.05, 0.05, None, 0.05, 0.05]}, index=idx)
    >>> r = quality_report(f, key="demo")
    >>> r.n_obs, round(r.coverage, 2)
    (4, 0.8)
    """
    if frame.empty:
        # An empty frame inside a *requested* window is 0% coverage of that window,
        # not an undefined quantity. Only an unbounded request has no denominator.
        if start is not None and end is not None:
            requested = max(int((pd.Timestamp(end) - pd.Timestamp(start)).days) + 1, 0)
        else:
            requested = 0
        return QualityReport(
            key=key,
            n_obs=0,
            n_days=requested,
            coverage=0.0 if requested > 0 else float("nan"),
            first_obs=None,
            last_obs=None,
            stale_days=0,
            notes=("no observations returned for this market",),
        )

    index = pd.DatetimeIndex(frame.index)
    lo = pd.Timestamp(start).normalize() if start is not None else index.min()
    hi = pd.Timestamp(end).normalize() if end is not None else index.max()
    n_days = max(int((hi - lo).days) + 1, 0)

    observed_mask = frame.notna().any(axis=1)
    n_obs = int(observed_mask.sum())
    observed_dates = index[observed_mask.to_numpy()]
    first_obs = observed_dates.min() if len(observed_dates) else None
    last_obs = observed_dates.max() if len(observed_dates) else None

    apy = (
        frame[apy_column]
        if apy_column in frame.columns
        else pd.Series(np.nan, index=frame.index, dtype="float64")
    )
    flags = mad_outliers(apy, window=mad_window, threshold=mad_threshold)
    outlier_dates = tuple(pd.DatetimeIndex(frame.index[flags.to_numpy()]))

    gap_tuple = tuple(gaps)
    max_gap = max((g.length_days for g in gap_tuple), default=0)
    staleness = stale_days(apy, end=hi)

    notes: list[str] = []
    cov = float(n_obs) / float(n_days) if n_days > 0 else float("nan")
    if cov < 0.9:
        notes.append(f"coverage is {cov:.1%} of the requested window")
    if staleness > max_staleness_days:
        notes.append(
            f"last observation is {staleness} days before the end of the window; "
            "the pool may have been deprecated or re-keyed upstream"
        )
    if gap_tuple:
        notes.append(
            f"{len(gap_tuple)} gap(s) longer than {max_staleness_days} days; longest {max_gap} days"
        )
    if outlier_dates:
        notes.append(
            f"{len(outlier_dates)} APY observation(s) flagged as suspected artifacts "
            f"(> {mad_threshold} scaled MAD from a {mad_window}-day rolling median); "
            "headline metrics are reported both with and without them"
        )

    return QualityReport(
        key=key,
        n_obs=n_obs,
        n_days=n_days,
        coverage=cov,
        first_obs=first_obs,
        last_obs=last_obs,
        stale_days=staleness,
        gaps=gap_tuple,
        n_outliers=len(outlier_dates),
        outlier_dates=outlier_dates,
        max_gap_days=max_gap,
        fields={str(c): int(frame[c].notna().sum()) for c in frame.columns},
        notes=tuple(notes),
    )
