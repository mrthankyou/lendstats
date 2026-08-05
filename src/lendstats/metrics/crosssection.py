"""Cross-sectional statistics across the configured universe.

Scope warning
-------------
Every statistic in this module is computed over **the markets you configured, and
only those**. It is not a market-wide measurement. A concentration index over five
pinned pools describes those five pools; adding a sixth changes it. Ranks, spreads
and dispersion all inherit the same dependence. Nothing here is comparable across
two different universe configurations, and none of it should be quoted as a
property of "the USDC lending market".

This is stated on the results themselves (``universe_size``, ``universe_keys``)
rather than left to the reader.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..constants import MIN_OBS_FOR_STATISTIC
from .base import ResultMixin, finite

__all__ = [
    "Concentration",
    "SpreadSummary",
    "correlation_matrix",
    "covariance_matrix",
    "cross_sectional_dispersion",
    "cross_sectional_ranks",
    "herfindahl",
    "spread_summary",
    "spread_vs_median",
]


@dataclass(frozen=True, slots=True)
class Concentration(ResultMixin):
    """Herfindahl-Hirschman concentration of TVL across the observed universe.

    Attributes
    ----------
    hhi
        Sum of squared shares, in ``(0, 1]``. ``1`` means one pool holds everything;
        ``1/n`` means perfectly even.
    effective_n
        ``1 / hhi`` - the number of equally sized pools that would give the same
        index. Usually easier to read than the index itself.
    largest_share
        Share of the largest pool.
    largest_key
        Its market key.
    n_markets
        Number of markets with a positive, observed TVL on the reference date.
    as_of
        Date the shares were measured.
    universe_keys
        Every market key included.
    note
        Standing caveat that this covers configured markets only.
    """

    hhi: float
    effective_n: float
    largest_share: float
    largest_key: str | None
    n_markets: int
    as_of: pd.Timestamp | None
    universe_keys: tuple[str, ...]
    note: str = (
        "computed over the configured universe only; this is not a market-wide "
        "concentration measure and changes if markets are added or removed"
    )


@dataclass(frozen=True, slots=True)
class SpreadSummary(ResultMixin):
    """Summary of one pool's yield spread against the universe median.

    Attributes
    ----------
    key
        Market key.
    current
        Most recent spread, decimal.
    mean, median
        Averages over the window.
    p05, p95
        Distribution tails of the spread.
    fraction_above_median
        Share of days the pool yielded more than the universe median.
    n_obs
        Overlapping observations used.
    universe_size
        Number of markets contributing to the median.
    """

    key: str
    current: float
    mean: float
    median: float
    p05: float
    p95: float
    fraction_above_median: float
    n_obs: int
    universe_size: int


def correlation_matrix(
    panel: pd.DataFrame,
    *,
    method: str = "pearson",
    differenced: bool = True,
    min_overlap: int = 30,
) -> pd.DataFrame:
    """Pairwise correlation across markets for one field.

    Parameters
    ----------
    panel
        Wide frame: rows are dates, columns are market keys, values are one field
        (``apy_base``, ``utilisation``, ``available_usd``, ...).
    method
        ``"pearson"`` or ``"spearman"``. Spearman is the more robust choice for
        these series - a single artifact day can dominate a Pearson correlation of
        rate changes.
    differenced
        When ``True`` (default) correlate **daily changes**, not levels. Two pools
        both drifting down through a rate cycle will show a high level correlation
        that says nothing about co-movement; differencing removes that.
    min_overlap
        Minimum overlapping observations for a pair; below this the cell is ``NaN``
        rather than a correlation computed from a handful of days.

    Returns
    -------
    pandas.DataFrame
        Square, symmetric, market keys on both axes.

    Notes
    -----
    Pools listing at different times have different histories, so cells in this
    matrix rest on different samples. The ``min_overlap`` floor is the guard against
    reading a 0.9 built from 12 shared days.
    """
    if panel.empty:
        return pd.DataFrame()
    values = panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    if differenced:
        values = values.diff()
    matrix: pd.DataFrame = values.corr(method=method, min_periods=min_overlap)
    return matrix


def covariance_matrix(
    panel: pd.DataFrame,
    *,
    differenced: bool = True,
    ddof: int = 1,
    min_overlap: int = 30,
) -> pd.DataFrame:
    """Pairwise covariance across markets for one field.

    Formula
    -------
    ``Cov(i, j) = sum((x_i - mean_i)(x_j - mean_j)) / (n_ij - ddof)`` over the dates
    where both markets are observed.

    Parameters
    ----------
    panel
        Wide frame: rows are dates, columns are market keys, values are one field.
    differenced
        When ``True`` (default) use **daily changes**, not levels — for the same
        reason as :func:`correlation_matrix`: a shared trend inflates the level
        covariance without implying co-movement.
    ddof
        ``1`` sample (default), ``0`` population. See
        :mod:`lendstats.metrics.descriptive`.
    min_overlap
        Minimum overlapping observations for a pair; below this the cell is ``NaN``.

    Returns
    -------
    pandas.DataFrame
        Square and symmetric, market keys on both axes. **Units are the square of the
        input's**: for a decimal APY series the entries are around 1e-6 to 1e-8.
        Multiply by 1e8 to read them as bps².

    Notes
    -----
    **This does not delegate to ``DataFrame.cov``, and that is deliberate.** That
    method accepts a ``ddof`` argument but silently ignores it whenever any value in
    the frame is missing, taking a pairwise path that always divides by ``n - 1``.
    Differencing introduces a leading ``NaN`` by construction and real panels are
    ragged besides, so relying on the built-in would mean ``ddof=0`` quietly
    returning the sample estimator in essentially every call. The covariance is
    therefore computed directly here. Everywhere else in the library the estimators
    *are* pandas/numpy/scipy — see :mod:`lendstats.metrics.descriptive`.

    Covariance of *what* is the whole question, and the two natural choices differ by
    about four orders of magnitude:

    ``apy_base`` (differenced)
        Covariance of daily rate changes, in rate² units. Answers "do these pools'
        rates move together". This is almost certainly what you want.
    ``nav_base`` (differenced)
        Covariance of realised daily returns, order 1e-8, because a lending NAV only
        ever rises. See :func:`lendstats.metrics.stability.return_volatility`.

    Warnings
    --------
    **This is not a portfolio risk matrix.** Building portfolio variance from it —
    ``float(w @ cov.to_numpy() @ w)`` for weights ``w`` aligned to ``cov.columns`` —
    is arithmetic this library deliberately does not perform for you, because the
    result would price none of the risks that actually threaten a lender:
    smart-contract failure, bad debt, oracle error, depeg of the underlying, and
    inability to withdraw at high utilisation. None of them appear in an APY series.
    A near-zero portfolio variance computed from NAV returns is a statement about the
    instrument's construction, not about its safety.

    Cells rest on different samples wherever markets have different histories, so the
    matrix is not guaranteed to be positive semi-definite. Check before inverting it.

    Examples
    --------
    >>> import pandas as pd
    >>> idx = pd.date_range("2024-01-01", periods=40)
    >>> panel = pd.DataFrame({"a": range(40), "b": range(0, 80, 2)}, index=idx, dtype=float)
    >>> cov = covariance_matrix(panel, min_overlap=10)
    >>> round(float(cov.loc["a", "b"]), 6)
    2.0
    """
    if panel.empty:
        return pd.DataFrame()
    if int(ddof) < 0:
        raise ValueError(f"ddof must be non-negative, got {ddof}")
    values = panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    if differenced:
        values = values.diff()
    return _pairwise_covariance(values, ddof=int(ddof), min_overlap=int(min_overlap))


def _pairwise_covariance(values: pd.DataFrame, *, ddof: int, min_overlap: int) -> pd.DataFrame:
    """Pairwise-complete covariance that actually honours ``ddof``.

    Notes
    -----
    ``DataFrame.cov`` accepts a ``ddof`` argument but **silently ignores it whenever
    any value in the frame is missing**: that path delegates to the pairwise
    ``nancorr`` routine, which always divides by ``n - 1``. Differencing introduces a
    leading ``NaN`` by construction and real panels are ragged besides, so relying on
    the built-in would mean ``ddof=0`` quietly returning the sample estimator in
    essentially every call this library makes. The loop below is over a handful of
    configured markets, so the cost is irrelevant next to being correct.
    """
    columns = list(values.columns)
    matrix = pd.DataFrame(np.nan, index=columns, columns=columns, dtype="float64")
    arrays = {c: values[c].to_numpy(dtype="float64") for c in columns}
    observed = {c: np.isfinite(arrays[c]) for c in columns}

    for i, left in enumerate(columns):
        for right in columns[i:]:
            both = observed[left] & observed[right]
            n = int(both.sum())
            if n < min_overlap or n <= ddof:
                continue
            x = arrays[left][both]
            y = arrays[right][both]
            value = float(((x - x.mean()) * (y - y.mean())).sum() / (n - ddof))
            matrix.loc[left, right] = value
            matrix.loc[right, left] = value
    return matrix


def cross_sectional_ranks(panel: pd.DataFrame, *, ascending: bool = False) -> pd.DataFrame:
    """Rank each market against the others on every date.

    Parameters
    ----------
    panel
        Wide frame: rows are dates, columns are market keys.
    ascending
        When ``False`` (default) rank 1 is the **highest** value, which is the
        natural reading for a yield.

    Returns
    -------
    pandas.DataFrame
        Same shape as ``panel``; ``NaN`` where the market had no observation that
        day. Ties receive the average rank.

    Notes
    -----
    Ranks are computed among the markets *observed on that date*, so a day on which
    only three of five pools reported produces ranks 1-3. This keeps ranks defined
    across ragged histories at the cost of making the scale date-dependent; use
    :func:`cross_sectional_dispersion` if you need to know how many pools were in
    the comparison.
    """
    values = panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    ranks: pd.DataFrame = values.rank(axis=1, ascending=ascending, method="average")
    return ranks


def spread_vs_median(panel: pd.DataFrame) -> pd.DataFrame:
    """Each market's value minus the cross-sectional median, per date.

    Parameters
    ----------
    panel
        Wide frame: rows are dates, columns are market keys.

    Returns
    -------
    pandas.DataFrame
        Same shape as ``panel``, in the units of the input.

    Notes
    -----
    Median rather than mean, so that one pool running a large incentive programme
    cannot drag the benchmark it is being measured against.

    This is a **relative-value observation**, not a recommendation. A persistent
    positive spread means the pool has paid more than its peers; whether that is
    compensation for a risk this library does not measure - contract risk, curator
    discretion, collateral quality, bad-debt history - is exactly the question the
    spread cannot answer.
    """
    values = panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    median = values.median(axis=1, skipna=True)
    spreads: pd.DataFrame = values.sub(median, axis=0)
    return spreads


def spread_summary(panel: pd.DataFrame, key: str) -> SpreadSummary:
    """Summarise one market's spread against the universe median.

    Parameters
    ----------
    panel
        Wide frame of the field being compared (normally ``apy_base``).
    key
        Column to summarise.

    Returns
    -------
    SpreadSummary

    Raises
    ------
    KeyError
        If ``key`` is not a column of ``panel``.
    """
    if key not in panel.columns:
        raise KeyError(f"{key!r} is not in the panel; columns are {list(panel.columns)}")
    spreads = finite(spread_vs_median(panel)[key])
    n = len(spreads)
    if n < MIN_OBS_FOR_STATISTIC:
        nan = float("nan")
        return SpreadSummary(key, nan, nan, nan, nan, nan, nan, n, int(panel.shape[1]))
    return SpreadSummary(
        key=key,
        current=float(spreads.iloc[-1]),
        mean=float(spreads.mean()),
        median=float(spreads.median()),
        p05=float(spreads.quantile(0.05)),
        p95=float(spreads.quantile(0.95)),
        fraction_above_median=float((spreads > 0).mean()),
        n_obs=n,
        universe_size=int(panel.shape[1]),
    )


def cross_sectional_dispersion(panel: pd.DataFrame, *, ddof: int = 1) -> pd.DataFrame:
    """Spread of values across markets, per date.

    Parameters
    ----------
    panel
        Wide frame: rows are dates, columns are market keys.
    ddof
        Delta degrees of freedom for the standard deviation: ``1`` for the sample
        estimator (default), ``0`` for the population one. See
        :mod:`lendstats.metrics.descriptive`.

    Returns
    -------
    pandas.DataFrame
        Indexed by date with columns ``n_markets``, ``median``, ``std``, ``iqr``,
        ``range``, ``p05``, ``p95``.

    Notes
    -----
    ``n_markets`` varies through time as pools list and delist, and dispersion
    mechanically shrinks when few markets are observed. Plot dispersion and
    ``n_markets`` together or the first will mislead you at the edges of the sample.

    Widening dispersion means the universe is pricing these pools differently -
    either because their risks have diverged or because incentive programmes have.
    :func:`lendstats.metrics.composition.rank_fragility` distinguishes the two.
    """
    values = panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    quantiles = values.quantile([0.05, 0.25, 0.75, 0.95], axis=1).T
    return pd.DataFrame(
        {
            "n_markets": values.notna().sum(axis=1).astype("int64"),
            "median": values.median(axis=1, skipna=True),
            "std": values.std(axis=1, skipna=True, ddof=int(ddof)),
            "iqr": quantiles[0.75] - quantiles[0.25],
            "range": values.max(axis=1, skipna=True) - values.min(axis=1, skipna=True),
            "p05": quantiles[0.05],
            "p95": quantiles[0.95],
        }
    )


def herfindahl(tvl_panel: pd.DataFrame, *, as_of: pd.Timestamp | None = None) -> Concentration:
    """Herfindahl-Hirschman index of TVL concentration across the universe.

    Formula
    -------
    ``HHI = sum_i s_i**2`` where ``s_i`` is market ``i``'s share of total observed
    TVL on the reference date. ``effective_n = 1 / HHI``.

    Parameters
    ----------
    tvl_panel
        Wide frame of ``available_usd``: rows are dates, columns are market keys.
    as_of
        Reference date. Defaults to the last date with at least one observation.

    Returns
    -------
    Concentration

    Notes
    -----
    Reported on the 0-1 scale, not the 0-10,000 scale used by competition
    authorities; multiply by 10,000 if you need to compare against those thresholds.

    **This is not a market-wide concentration measure.** It covers the configured
    universe only. Its value falls simply by adding markets to your config, which
    makes it useful for tracking your own observed set over time and useless as an
    industry statistic.

    Examples
    --------
    >>> import pandas as pd
    >>> tvl = pd.DataFrame({"a": [50.0], "b": [50.0]}, index=pd.to_datetime(["2024-01-01"]))
    >>> c = herfindahl(tvl)
    >>> round(c.hhi, 3), round(c.effective_n, 1)
    (0.5, 2.0)
    """
    values = tvl_panel.apply(pd.to_numeric, errors="coerce").astype("float64")
    keys = tuple(str(c) for c in values.columns)
    if values.empty:
        return Concentration(float("nan"), float("nan"), float("nan"), None, 0, None, keys)
    observed = values.dropna(how="all")
    if observed.empty:
        return Concentration(float("nan"), float("nan"), float("nan"), None, 0, None, keys)
    date = pd.Timestamp(as_of).normalize() if as_of is not None else observed.index.max()
    if date not in observed.index:
        earlier = observed.index[observed.index <= date]
        if len(earlier) == 0:
            return Concentration(float("nan"), float("nan"), float("nan"), None, 0, None, keys)
        date = earlier.max()

    row = observed.loc[date]
    positive = row[(row.notna()) & (row > 0)]
    total = float(positive.sum())
    if positive.empty or total <= 0:
        return Concentration(
            float("nan"), float("nan"), float("nan"), None, 0, pd.Timestamp(date), keys
        )
    shares = positive / total
    hhi = float((shares**2).sum())
    return Concentration(
        hhi=hhi,
        effective_n=float(1.0 / hhi) if hhi > 0 else float("nan"),
        largest_share=float(shares.max()),
        largest_key=str(shares.idxmax()),
        n_markets=len(positive),
        as_of=pd.Timestamp(date),
        universe_keys=keys,
    )
