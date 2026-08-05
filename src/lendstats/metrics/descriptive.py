"""Univariate descriptive statistics: mean, variance, standard deviation, shape.

The rest of the library computes *domain* statistics — realised yield, rate
volatility, utilisation persistence — each with its own convention baked in. This
module is the plain layer underneath: given any series, what are its moments?

Nothing here is reimplemented
-----------------------------
**The estimators are pandas, numpy and scipy.** :func:`variance` is a call to
``pandas.Series.var``; :func:`mean` is ``pandas.Series.mean``; the quantiles in
:func:`describe_series` are ``pandas.Series.quantile`` and its shape statistics are
``scipy.stats.skew`` / ``scipy.stats.kurtosis``. On a clean float array
``np.std(x, ddof=1)`` is exactly equivalent to :func:`standard_deviation` and
simpler — use it.

What these wrappers add is uniform behaviour on the input this library actually
gets: ragged, gapped, and occasionally carrying an artifact. There are four traps,
and every one of them is silent:

======================  =====================================================
Defaults disagree       ``np.std(x)`` uses ``ddof=0`` (population),
                        ``pd.Series(x).std()`` uses ``ddof=1`` (sample). On the
                        same four-point series that is 1.118 versus 1.291, and
                        neither call site says which you got.
Missing values          ``np.std`` returns ``nan`` for the whole array if one
                        value is missing. ``np.nanstd`` fixes that but reverts
                        to ``ddof=0``, quietly changing the estimator.
Infinities              pandas skips ``NaN`` but **not** ``inf``. One infinity
                        anywhere and the result is ``nan``.
Too few points          ``np.std([1.0], ddof=1)`` returns ``nan`` *and* emits
                        two ``RuntimeWarning``s.
======================  =====================================================

So each function here filters to finite values (:func:`~lendstats.metrics.base.finite`),
guards the degenerate cases, and returns ``NaN`` rather than a warning and a number
nobody should use. :class:`DescriptiveStats` additionally records the ``ddof`` it
used and a units label, so a result cannot be read as the estimator it is not.

One place in the library rejects delegation outright, and for cause: see
:func:`lendstats.metrics.crosssection.covariance_matrix`, where
``DataFrame.cov(ddof=...)`` silently ignores ``ddof`` in the presence of missing
values.

Sample versus population
------------------------
Every function here takes ``ddof`` and every result records the value used.

``ddof=1`` (**default**) — the *sample* estimator, dividing by ``n - 1``. Correct
when the observed window is a sample drawn from a longer-lived process and you want
an unbiased estimate of that process's dispersion. This is almost always the right
choice here: a pool's observed history is a sample of its behaviour, not the whole of
it.

``ddof=0`` — the *population* estimator, dividing by ``n``. Correct only when the
observations **are** the entire population and you are describing exactly those days
with no inference beyond them ("the dispersion of Q1 2026, full stop").

The two differ by a factor of ``n / (n - 1)`` in the variance: 1.0% at n = 100, 0.3%
at n = 365, 11% at n = 10. It matters for short windows and is negligible for long
ones — which is precisely why it should be an explicit choice rather than a silent
default nobody checked.

Units
-----
Variance is in the **square** of the input's units, which for a decimal rate series
means numbers around 1e-4 to 1e-6. :class:`DescriptiveStats` carries a ``units``
label so a downstream consumer is not left guessing. To read a rate variance in bps²,
multiply by ``BPS_PER_UNIT ** 2`` (1e8).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .base import ResultMixin, finite, is_degenerate

__all__ = [
    "DescriptiveStats",
    "describe_series",
    "mean",
    "standard_deviation",
    "standard_error",
    "variance",
]

#: Minimum finite observations for a dispersion statistic. A variance needs at least
#: two points, and at least one more than ``ddof``.
MIN_OBS_FOR_DISPERSION = 2


@dataclass(frozen=True, slots=True)
class DescriptiveStats(ResultMixin):
    """The moments and quantiles of one series.

    Attributes
    ----------
    n_obs
        Finite observations used. ``NaN`` and infinities are excluded, not imputed.
    ddof
        Delta degrees of freedom actually used: ``1`` sample, ``0`` population.
        Recorded so a result can never be misread as the other one.
    mean
        Arithmetic mean.
    variance
        ``sum((x - mean)**2) / (n - ddof)``. In the **square** of the input's units.
    std
        ``sqrt(variance)``, in the input's units.
    sem
        Standard error of the mean, ``std / sqrt(n)``. How precisely the mean itself
        is pinned down — the number to quote when comparing two pools' means.
    minimum, p05, p25, median, p75, p95, maximum
        Order statistics, by linear interpolation between neighbouring points.
    iqr
        ``p75 - p25``. A dispersion measure that a single artifact day cannot move,
        unlike ``std``.
    skewness
        Third standardised moment. Positive means a long right tail.
    excess_kurtosis
        Fourth standardised moment minus 3, so a Gaussian scores 0. Positive means
        fatter tails than normal — the usual case for these series.
    units
        Free-text label for the input's units, echoed for downstream display.
        ``variance`` is in the square of this.

    Notes
    -----
    Every field is produced by pandas or scipy; this type's job is to carry them
    together with the ``ddof`` and ``units`` that make them readable. Compare
    ``pandas.Series.describe``, which returns an unlabelled ``Series`` and leaves the
    estimator implicit.

    ``skewness`` and ``excess_kurtosis`` follow ``ddof``: the bias-corrected sample
    estimators are used at ``ddof=1`` and the population ones at ``ddof=0``. They are
    reported because a mean and a standard deviation describe a rate-change
    distribution poorly — these series are fat-tailed, and knowing that is the point.

    Both are ``NaN`` for a constant series: shape is undefined for a point mass, and
    standardising by a zero spread would return whatever floating-point noise the
    input happened to carry.
    """

    n_obs: int
    ddof: int
    mean: float
    variance: float
    std: float
    sem: float
    minimum: float
    p05: float
    p25: float
    median: float
    p75: float
    p95: float
    maximum: float
    iqr: float
    skewness: float
    excess_kurtosis: float
    units: str = ""


def mean(series: pd.Series[float]) -> float:
    """Arithmetic mean of the finite observations.

    Parameters
    ----------
    series
        Any numeric series. ``NaN`` and infinities are excluded.

    Returns
    -------
    float
        ``NaN`` for an empty series.

    Notes
    -----
    Delegates to ``pandas.Series.mean``, adding only the finite-value filter — which
    matters because pandas skips ``NaN`` but not ``inf``.

    For an **APY** series prefer :func:`lendstats.metrics.yield_.geometric_mean_apy`,
    which is what a deposit actually earned. The arithmetic mean of a quoted rate is
    an upper bound on realised yield, not an estimate of it.

    Examples
    --------
    >>> import pandas as pd
    >>> mean(pd.Series([1.0, 2.0, float("nan"), 3.0]))
    2.0
    """
    clean = finite(series)
    return float(clean.mean()) if len(clean) else float("nan")


def variance(series: pd.Series[float], *, ddof: int = 1) -> float:
    """Variance of the finite observations.

    Formula
    -------
    ``sum((x - mean)**2) / (n - ddof)``

    Parameters
    ----------
    series
        Any numeric series.
    ddof
        ``1`` for the sample estimator (default), ``0`` for the population one. See
        the module docstring.

    Returns
    -------
    float
        In the **square** of the input's units. ``NaN`` when fewer than two finite
        observations remain, or when ``n <= ddof``.

    Notes
    -----
    Delegates to ``pandas.Series.var``, adding the finite-value filter and the
    ``n <= ddof`` guard. On clean input it is exactly ``numpy.var(x, ddof=ddof)``.

    Failure modes
    -------------
    Dominated by outliers, because squared deviations are. On a rate series with a
    flagged artifact day the variance can be an order of magnitude larger than the
    variance without it — compare against :attr:`DescriptiveStats.iqr`, and see
    :func:`lendstats.metrics.quality.mad_outliers`.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([1.0, 2.0, 3.0, 4.0])
    >>> round(variance(s), 4), round(variance(s, ddof=0), 4)
    (1.6667, 1.25)
    """
    clean = finite(series)
    n = len(clean)
    if n < MIN_OBS_FOR_DISPERSION or n <= int(ddof) or int(ddof) < 0:
        return float("nan")
    return float(clean.var(ddof=int(ddof)))


def standard_deviation(series: pd.Series[float], *, ddof: int = 1) -> float:
    """Standard deviation of the finite observations.

    Formula
    -------
    ``sqrt(variance(series, ddof=ddof))``, in the input's units.

    Parameters
    ----------
    series
        Any numeric series.
    ddof
        ``1`` sample (default), ``0`` population.

    Returns
    -------
    float
        ``NaN`` under the same conditions as :func:`variance`.

    Notes
    -----
    The square root of :func:`variance`, so ultimately ``pandas.Series.var``. On
    clean input it is exactly ``numpy.std(x, ddof=ddof)``.

    This is a plain dispersion measure with no annualisation and no domain
    convention. For the two *labelled* volatilities this library reports — rate
    volatility and return volatility, which measure different things — see
    :func:`lendstats.metrics.stability.rate_volatility` and
    :func:`lendstats.metrics.stability.return_volatility`.
    """
    result = variance(series, ddof=ddof)
    return float(np.sqrt(result)) if np.isfinite(result) else float("nan")


def standard_error(series: pd.Series[float], *, ddof: int = 1) -> float:
    """Standard error of the mean.

    Formula
    -------
    ``std(series, ddof=ddof) / sqrt(n)``

    Returns
    -------
    float
        ``NaN`` when the standard deviation is undefined.

    Notes
    -----
    Built from :func:`standard_deviation`; equivalent to ``scipy.stats.sem`` on clean
    input, with the same ``ddof`` convention.

    Assumes independent observations. Rate series are strongly autocorrelated (see
    :func:`lendstats.metrics.stability.ar1_fit`), so the true standard error is
    **larger** than this — often by a factor of ``sqrt((1 + phi) / (1 - phi))``, which
    at ``phi = 0.9`` is more than four. Treat it as a lower bound on the uncertainty
    of the mean, not as a confidence interval.
    """
    clean = finite(series)
    deviation = standard_deviation(clean, ddof=ddof)
    if not np.isfinite(deviation) or len(clean) == 0:
        return float("nan")
    return float(deviation / np.sqrt(len(clean)))


def describe_series(
    series: pd.Series[float],
    *,
    ddof: int = 1,
    units: str = "",
) -> DescriptiveStats:
    """Compute the full set of moments and quantiles for one series.

    Parameters
    ----------
    series
        Any numeric series. ``NaN`` and infinities are excluded, not imputed.
    ddof
        ``1`` sample (default), ``0`` population. Applies to ``variance``, ``std``,
        ``sem``, ``skewness`` and ``excess_kurtosis``.
    units
        Free-text unit label carried onto the result, e.g. ``"decimal_apy"``,
        ``"utilisation"``, ``"usd"``. ``variance`` is in the square of it.

    Returns
    -------
    DescriptiveStats
        Dispersion and shape fields are ``NaN`` when there are too few observations;
        ``n_obs`` always reports how many there were.

    Notes
    -----
    Quantiles come from ``pandas.Series.quantile`` and the shape statistics from
    ``scipy.stats.skew`` / ``scipy.stats.kurtosis``. This function assembles them,
    applies one consistent ``ddof`` across every dispersion field, guards the
    degenerate cases, and records the ``ddof`` on the result — the guard-railed
    counterpart to ``pandas.Series.describe``.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series([0.04, 0.05, 0.06, 0.05, 0.04])
    >>> d = describe_series(s, units="decimal_apy")
    >>> d.n_obs, round(d.mean, 4), round(d.std, 5)
    (5, 0.048, 0.00837)
    >>> d.ddof
    1
    """
    clean = finite(series)
    n = len(clean)
    nan = float("nan")
    if n == 0:
        return DescriptiveStats(
            n_obs=0,
            ddof=int(ddof),
            mean=nan,
            variance=nan,
            std=nan,
            sem=nan,
            minimum=nan,
            p05=nan,
            p25=nan,
            median=nan,
            p75=nan,
            p95=nan,
            maximum=nan,
            iqr=nan,
            skewness=nan,
            excess_kurtosis=nan,
            units=units,
        )

    quantiles = clean.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
    var = variance(clean, ddof=ddof)
    values = clean.to_numpy()
    # scipy's bias correction is the same sample/population choice ddof expresses.
    biased = int(ddof) == 0
    if is_degenerate(clean):
        # Shape is undefined for a point mass. Standardising by a zero spread is a
        # division by numerical dust: SciPy warns about catastrophic cancellation and
        # returns whatever the noise happened to be. NaN is the honest answer.
        skewness = kurtosis = nan
    else:
        skewness = float(stats.skew(values, bias=biased)) if n >= 3 else nan
        kurtosis = float(stats.kurtosis(values, bias=biased)) if n >= 4 else nan

    return DescriptiveStats(
        n_obs=n,
        ddof=int(ddof),
        mean=float(clean.mean()),
        variance=var,
        std=float(np.sqrt(var)) if np.isfinite(var) else nan,
        sem=standard_error(clean, ddof=ddof),
        minimum=float(clean.min()),
        p05=float(quantiles.loc[0.05]),
        p25=float(quantiles.loc[0.25]),
        median=float(quantiles.loc[0.50]),
        p75=float(quantiles.loc[0.75]),
        p95=float(quantiles.loc[0.95]),
        maximum=float(clean.max()),
        iqr=float(quantiles.loc[0.75] - quantiles.loc[0.25]),
        skewness=skewness,
        excess_kurtosis=kurtosis,
        units=units,
    )
