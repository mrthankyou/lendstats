"""Utilisation: borrows over supply, reconstructed from free-tier data.

Where the numbers come from
---------------------------
DefiLlama's historical supply/borrow endpoint (``chartLendBorrow``) is paid-tier and
is never called. Instead utilisation is reconstructed from the free protocol
endpoint::

    supply_t       = net_tvl_t + borrowed_t
    utilisation_t  = borrowed_t / supply_t          (undefined where supply_t == 0)

with both terms read from ``chainTvls[chain]`` and ``chainTvls[chain + "-borrowed"]``,
sliced to the market's token.

The granularity caveat
----------------------
**This is the single most important limitation in the library.** The decomposition
above is per **protocol x chain x asset**, not per pool.

For *single-reserve* protocols - Aave v3, Compound v3, Fluid - one asset on one chain
is one shared reserve, so the reconstruction is a close proxy for the pool. Residual
error comes from adapter timing and from the protocol's other markets in the same
asset (e.g. an isolated-mode listing), and is typically small.

For *isolated-market* protocols - Morpho Blue, Euler v2 - the numbers are an
**aggregate across every isolated market sharing that protocol, chain and asset**.
The vault you configured is one of many. Its own utilisation can differ from the
aggregate by an arbitrary amount: a 95%-utilised vault inside a protocol averaging
60% will report 60%.

Consequently every result in this module carries a
:class:`~lendstats.metrics.base.Provenance` with ``granularity`` and
``is_approximation``, populated from the market's ``reserve_model``. These are real
fields on the result objects and real columns in ``describe()``, not a docstring
footnote. Run :mod:`lendstats.validate` to measure the error against ground truth
you gather yourself.

Why measure it at all
---------------------
Utilisation is the withdrawal-risk variable. At 100% utilisation every lender is
locked in until someone repays, regardless of how much "TVL" the pool reports.
Sustained high utilisation is therefore a liquidity constraint that no yield
statistic can reveal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..constants import (
    DEFAULT_UTILISATION_THRESHOLDS,
    MIN_OBS_FOR_STATISTIC,
    VOL_ANNUALISATION,
)
from .base import Provenance, ResultMixin, finite, is_degenerate

__all__ = [
    "UtilisationCorrelation",
    "UtilisationLevels",
    "UtilisationVolatility",
    "reconstruct_utilization",
    "spike_recovery",
    "spike_recovery_summary",
    "time_above",
    "utilization_apy_correlation",
    "utilization_levels",
    "utilization_volatility",
]

_AGGREGATE_DEFAULT = Provenance.aggregate()


@dataclass(frozen=True, slots=True)
class UtilisationLevels(ResultMixin):
    """Level statistics of a utilisation series.

    Attributes
    ----------
    current
        Most recent observation.
    mean, p05, p25, p50, p75, p95
        Distribution of utilisation over the window, all in ``[0, 1]``.
    minimum, maximum
        Extremes observed.
    n_obs
        Finite observations used.
    provenance
        Granularity of the reconstruction; see the module docstring.
    """

    current: float
    mean: float
    p05: float
    p25: float
    p50: float
    p75: float
    p95: float
    minimum: float
    maximum: float
    n_obs: int
    provenance: Provenance = _AGGREGATE_DEFAULT


@dataclass(frozen=True, slots=True)
class UtilisationVolatility(ResultMixin):
    """Dispersion of daily utilisation changes.

    Attributes
    ----------
    level_std
        Standard deviation of the utilisation level itself.
    daily_change_std
        Standard deviation of one-day changes, in utilisation points.
    annualised_change_std
        ``daily_change_std * sqrt(365)``; a comparison index, not a forecast (daily
        changes are autocorrelated).
    change_p05, change_p95
        5th and 95th percentiles of the daily change distribution - the practical
        range of a one-day move.
    max_daily_increase, max_daily_decrease
        Largest one-day moves observed, signed.
    n_obs
        Finite daily changes used.
    provenance
        Granularity of the reconstruction.
    """

    level_std: float
    daily_change_std: float
    annualised_change_std: float
    change_p05: float
    change_p95: float
    max_daily_increase: float
    max_daily_decrease: float
    n_obs: int
    provenance: Provenance = _AGGREGATE_DEFAULT


@dataclass(frozen=True, slots=True)
class UtilisationCorrelation(ResultMixin):
    """Relationship between utilisation and the base APY.

    Attributes
    ----------
    pearson_level, spearman_level
        Correlation of the two levels.
    pearson_change
        Correlation of the daily changes - the sharper test, because levels can be
        spuriously correlated through a shared trend.
    rolling_90d_min, rolling_90d_median
        Minimum and median of the 90-day rolling level correlation, which show
        whether the relationship is stable or only holds on average.
    n_obs
        Overlapping observations used.
    interpretation
        Plain-language reading of the numbers.
    provenance
        Granularity of the reconstruction.
    """

    pearson_level: float
    spearman_level: float
    pearson_change: float
    rolling_90d_min: float
    rolling_90d_median: float
    n_obs: int
    interpretation: str = ""
    provenance: Provenance = _AGGREGATE_DEFAULT


def reconstruct_utilization(
    net_usd: pd.Series[float],
    borrowed_usd: pd.Series[float],
) -> pd.Series[float]:
    """Reconstruct utilisation from net TVL and borrows.

    Formula
    -------
    ``supply_t = net_t + borrowed_t``; ``utilisation_t = borrowed_t / supply_t``.

    Parameters
    ----------
    net_usd
        Net (withdrawable) TVL in USD, from ``chainTvls[chain]``.
    borrowed_usd
        Borrows in USD, from ``chainTvls[chain + "-borrowed"]``.

    Returns
    -------
    pandas.Series
        Utilisation in ``[0, 1]``, ``NaN`` where supply is zero, either input is
        missing, or either input is negative.

    Assumptions
    -----------
    That net TVL excludes borrowed principal, so their sum recovers total supply.
    This holds for DefiLlama's lending adapters by construction. It would **not**
    hold for a protocol whose adapter reports gross TVL, in which case utilisation
    would be understated; :mod:`lendstats.validate` is how you check.

    Failure modes
    -------------
    Negative inputs (adapter artifacts) yield ``NaN`` rather than a ratio outside
    ``[0, 1]``, so the invariant ``utilisation in [0, 1] or NaN`` holds for every
    input. Zero supply - a pool before launch or after full withdrawal - is
    ``NaN``, not zero: no borrowing against no supply is undefined, not idle.

    Examples
    --------
    >>> import pandas as pd
    >>> u = reconstruct_utilization(pd.Series([30.0, 0.0]), pd.Series([70.0, 0.0]))
    >>> [round(float(v), 2) if v == v else None for v in u]
    [0.7, None]
    """
    net = pd.to_numeric(net_usd, errors="coerce").astype("float64")
    borrowed = pd.to_numeric(borrowed_usd, errors="coerce").astype("float64")
    borrowed = borrowed.reindex(net.index) if not net.index.equals(borrowed.index) else borrowed

    valid = (net >= 0) & (borrowed >= 0)
    supply = (net + borrowed).where(valid)
    utilisation = pd.Series(np.nan, index=net.index, dtype="float64")
    usable = valid & supply.notna() & (supply > 0)
    utilisation[usable] = borrowed[usable] / supply[usable]
    return utilisation.clip(lower=0.0, upper=1.0)


def utilization_levels(
    utilisation: pd.Series[float],
    *,
    provenance: Provenance = _AGGREGATE_DEFAULT,
) -> UtilisationLevels:
    """Level and percentile statistics of a utilisation series.

    Parameters
    ----------
    utilisation
        Series from :func:`reconstruct_utilization`.
    provenance
        Granularity of the reconstruction. The object API supplies the market's own
        provenance; the default here is the conservative aggregate label.

    Returns
    -------
    UtilisationLevels
        All fields ``NaN`` with fewer than three finite observations.
    """
    clean = finite(utilisation)
    n = len(clean)
    if n < MIN_OBS_FOR_STATISTIC:
        nan = float("nan")
        return UtilisationLevels(nan, nan, nan, nan, nan, nan, nan, nan, nan, n, provenance)
    quantiles = clean.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
    return UtilisationLevels(
        current=float(clean.iloc[-1]),
        mean=float(clean.mean()),
        p05=float(quantiles.loc[0.05]),
        p25=float(quantiles.loc[0.25]),
        p50=float(quantiles.loc[0.50]),
        p75=float(quantiles.loc[0.75]),
        p95=float(quantiles.loc[0.95]),
        minimum=float(clean.min()),
        maximum=float(clean.max()),
        n_obs=n,
        provenance=provenance,
    )


def utilization_volatility(
    utilisation: pd.Series[float],
    *,
    ddof: int = 1,
    provenance: Provenance = _AGGREGATE_DEFAULT,
) -> UtilisationVolatility:
    """Dispersion of the utilisation level and of its daily changes.

    Parameters
    ----------
    utilisation
        Series from :func:`reconstruct_utilization`.
    ddof
        Delta degrees of freedom for the standard deviation: ``1`` for the sample
        estimator (default), ``0`` for the population one. See
        :mod:`lendstats.metrics.descriptive`.
    provenance
        Granularity of the reconstruction.

    Returns
    -------
    UtilisationVolatility

    Notes
    -----
    Utilisation is bounded in ``[0, 1]``, so its change distribution is asymmetric
    near the bounds: a pool sitting at 0.97 cannot rise by 0.10 but can fall by it.
    Compare ``change_p05`` and ``change_p95`` rather than reading the standard
    deviation alone.
    """
    clean = finite(utilisation)
    changes = finite(utilisation.diff())
    n = len(changes)
    if n < MIN_OBS_FOR_STATISTIC:
        nan = float("nan")
        return UtilisationVolatility(nan, nan, nan, nan, nan, nan, nan, n, provenance)
    return UtilisationVolatility(
        level_std=float(clean.std(ddof=int(ddof))) if len(clean) > int(ddof) else float("nan"),
        daily_change_std=float(changes.std(ddof=int(ddof))),
        annualised_change_std=float(changes.std(ddof=int(ddof)) * VOL_ANNUALISATION),
        change_p05=float(changes.quantile(0.05)),
        change_p95=float(changes.quantile(0.95)),
        max_daily_increase=float(changes.max()),
        max_daily_decrease=float(changes.min()),
        n_obs=n,
        provenance=provenance,
    )


def time_above(
    utilisation: pd.Series[float],
    thresholds: tuple[float, ...] = DEFAULT_UTILISATION_THRESHOLDS,
) -> pd.DataFrame:
    """Fraction of observed days spent above each utilisation threshold.

    Parameters
    ----------
    utilisation
        Series from :func:`reconstruct_utilization`.
    thresholds
        Utilisation levels in ``(0, 1]``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``threshold`` with columns ``fraction_of_days``, ``n_days``,
        ``longest_run_days``, ``n_excursions``.

    Notes
    -----
    High-utilisation *persistence* is the withdrawal-risk signal, not high
    utilisation itself. A pool that touches 0.99 for one afternoon and a pool that
    sits at 0.96 for six weeks have similar means and entirely different liquidity
    profiles - which is why ``longest_run_days`` is reported next to the fraction.

    Denominator is observed days, not calendar days, so read this alongside
    ``quality.coverage``. ``longest_run_days`` counts contiguous observed days only -
    a data gap ends a run rather than bridging it.
    """
    clean = finite(utilisation)
    rows: list[dict[str, float | int]] = []
    for threshold in thresholds:
        if clean.empty:
            rows.append(
                {
                    "threshold": float(threshold),
                    "fraction_of_days": float("nan"),
                    "n_days": 0,
                    "longest_run_days": 0,
                    "n_excursions": 0,
                }
            )
            continue
        above = clean > float(threshold)
        runs = _runs(above.to_numpy(), clean.index)
        rows.append(
            {
                "threshold": float(threshold),
                "fraction_of_days": float(above.mean()),
                "n_days": int(above.sum()),
                "longest_run_days": max((length for _, length in runs), default=0),
                "n_excursions": len(runs),
            }
        )
    return pd.DataFrame(rows).set_index("threshold")


def spike_recovery(
    utilisation: pd.Series[float],
    *,
    threshold: float = 0.95,
) -> pd.DataFrame:
    """Every excursion above ``threshold``, with how long it lasted.

    Parameters
    ----------
    utilisation
        Series from :func:`reconstruct_utilization`, on a daily index.
    threshold
        Excursion trigger.

    Returns
    -------
    pandas.DataFrame
        One row per excursion, columns ``start``, ``end``, ``days_above``,
        ``peak_utilisation``, ``recovered``. ``recovered`` is ``False`` for an
        excursion still in progress at the end of the sample, whose ``days_above``
        is therefore a lower bound.

    Notes
    -----
    The distribution matters more than its mean. A pool with ten one-day excursions
    and a pool with one ten-day excursion have identical mean durations and entirely
    different implications for a lender who needs to exit. Use
    :func:`spike_recovery_summary` for percentiles, and read the rows when the count
    is small.

    A run counts only *contiguous observed* days: a data gap ends an excursion rather
    than bridging it, so two excursions either side of a blackout are reported as two.
    An excursion whose last observed day is followed by a gap has ``recovered=False``,
    because the pool was never seen back below the threshold. Cross-check
    ``quality.gaps``.
    """
    clean = finite(utilisation)
    if clean.empty:
        return pd.DataFrame(columns=["start", "end", "days_above", "peak_utilisation", "recovered"])
    above = (clean > float(threshold)).to_numpy()
    adjacent = _day_adjacent(clean.index, len(above))
    rows: list[dict[str, object]] = []
    for start_idx, length in _runs(above, clean.index):
        end_idx = start_idx + length - 1
        # "Recovered" means the pool was *observed* back below the threshold on the
        # very next day. An excursion that runs to the end of the sample, or whose
        # run ended only because the data stopped, has not been seen to recover - and
        # its duration is a lower bound.
        recovered = (
            end_idx + 1 < len(above)
            and bool(adjacent[end_idx + 1])
            and not bool(above[end_idx + 1])
        )
        rows.append(
            {
                "start": clean.index[start_idx],
                "end": clean.index[end_idx],
                "days_above": int(length),
                "peak_utilisation": float(clean.iloc[start_idx : end_idx + 1].max()),
                "recovered": recovered,
            }
        )
    return pd.DataFrame(rows)


def spike_recovery_summary(
    utilisation: pd.Series[float],
    *,
    threshold: float = 0.95,
    provenance: Provenance = _AGGREGATE_DEFAULT,
) -> dict[str, object]:
    """Distribution of excursion durations above ``threshold``.

    Returns
    -------
    dict
        ``n_excursions``, ``median_days``, ``p90_days``, ``max_days``,
        ``n_unrecovered``, ``threshold``, ``granularity``, ``is_approximation``.
        Duration statistics are ``NaN`` when there were no excursions - which is a
        meaningfully different answer from zero.
    """
    excursions = spike_recovery(utilisation, threshold=threshold)
    if excursions.empty:
        return {
            "threshold": float(threshold),
            "n_excursions": 0,
            "median_days": float("nan"),
            "p90_days": float("nan"),
            "max_days": float("nan"),
            "n_unrecovered": 0,
            "granularity": provenance.granularity,
            "is_approximation": provenance.is_approximation,
        }
    days = excursions["days_above"].astype("float64")
    return {
        "threshold": float(threshold),
        "n_excursions": len(excursions),
        "median_days": float(days.median()),
        "p90_days": float(days.quantile(0.90)),
        "max_days": float(days.max()),
        "n_unrecovered": int((~excursions["recovered"]).sum()),
        "granularity": provenance.granularity,
        "is_approximation": provenance.is_approximation,
    }


def utilization_apy_correlation(
    utilisation: pd.Series[float],
    apy_base: pd.Series[float],
    *,
    provenance: Provenance = _AGGREGATE_DEFAULT,
) -> UtilisationCorrelation:
    """Correlation between utilisation and the base supply APY.

    Parameters
    ----------
    utilisation
        Series from :func:`reconstruct_utilization`.
    apy_base
        Decimal base APY on a compatible index.
    provenance
        Granularity of the reconstruction.

    Returns
    -------
    UtilisationCorrelation

    Notes
    -----
    Every lending protocol sets the supply rate as an increasing function of
    utilisation, so for a correctly measured pool this correlation should be
    strongly positive - typically above 0.7, and usually higher in the changes than
    in the levels.

    A **weak or unstable** correlation is a finding, and it has three common causes,
    in decreasing order of likelihood:

    1. *Granularity error.* The utilisation series describes a protocol-wide
       aggregate while the APY describes one isolated vault. Expect this whenever
       ``provenance.is_approximation`` is ``True``; it is the main reason the flag
       exists.
    2. *Reward contamination.* Correlate against ``apy_base``, never against total
       APY - incentives are set by governance, not by the rate curve.
    3. *A curve change.* The protocol altered its interest-rate model mid-sample, so
       two different mappings are being fitted at once. ``rolling_90d_min`` will
       collapse around the change date.

    Failure modes
    -------------
    All ``NaN`` with fewer than ten overlapping observations or a constant input.
    """
    pairs = pd.DataFrame(
        {
            "u": pd.to_numeric(utilisation, errors="coerce"),
            "apy": pd.to_numeric(apy_base, errors="coerce").reindex(utilisation.index),
        }
    ).dropna()
    n = len(pairs)
    if n < 10 or is_degenerate(pairs["u"]) or is_degenerate(pairs["apy"]):
        nan = float("nan")
        return UtilisationCorrelation(
            nan, nan, nan, nan, nan, n, "insufficient or constant data", provenance
        )

    pearson = float(pairs["u"].corr(pairs["apy"]))
    spearman = float(pairs["u"].corr(pairs["apy"], method="spearman"))
    changes = pairs.diff().dropna()
    if len(changes) >= 10 and not is_degenerate(changes["u"]) and not is_degenerate(changes["apy"]):
        pearson_change = float(changes["u"].corr(changes["apy"]))
    else:
        pearson_change = float("nan")

    rolling = pairs["u"].rolling(90, min_periods=45).corr(pairs["apy"])
    rolling_clean = finite(rolling)

    if not np.isfinite(pearson):
        interpretation = "correlation could not be computed"
    elif pearson >= 0.7:
        interpretation = (
            "strongly positive, consistent with a standard utilisation-driven rate curve"
        )
    elif pearson >= 0.3:
        interpretation = (
            "moderately positive; weaker than a clean single-reserve rate curve would give"
        )
    else:
        interpretation = (
            "weak or negative; check granularity, reward contamination and rate-curve changes "
            "before treating either series as descriptive of this pool"
        )

    return UtilisationCorrelation(
        pearson_level=pearson,
        spearman_level=spearman,
        pearson_change=pearson_change,
        rolling_90d_min=float(rolling_clean.min()) if len(rolling_clean) else float("nan"),
        rolling_90d_median=float(rolling_clean.median()) if len(rolling_clean) else float("nan"),
        n_obs=n,
        interpretation=interpretation,
        provenance=provenance,
    )


# ------------------------------------------------------------------- helpers


def _runs(flags: np.ndarray, index: pd.Index | None = None) -> list[tuple[int, int]]:
    """Return ``(start_position, length)`` for every run of ``True`` in ``flags``.

    Parameters
    ----------
    flags
        Boolean array, positionally aligned with ``index``.
    index
        The dates the flags belong to. When this is a ``DatetimeIndex``, a run is
        broken wherever consecutive observations are **more than one calendar day
        apart**.

    Notes
    -----
    The date-adjacency check matters because the caller has already dropped
    unobserved days. Without it, two excursions separated by a two-month blackout sit
    next to each other in the compacted array and merge into one long run - which
    would invent a lock-up that never happened and under-count the excursions. A run
    is a *contiguous stretch of observed days*, and a gap ends it.
    """
    runs: list[tuple[int, int]] = []
    start: int | None = None
    contiguous = _day_adjacent(index, len(flags))
    for i, flag in enumerate(flags):
        broken = start is not None and i > 0 and not contiguous[i]
        if broken and start is not None:
            runs.append((start, i - start))
            start = i if flag else None
        elif flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - start))
            start = None
    if start is not None:
        runs.append((start, len(flags) - start))
    return runs


def _day_adjacent(index: pd.Index | None, size: int) -> np.ndarray:
    """Return whether observation ``i`` is within one day of observation ``i-1``."""
    if not isinstance(index, pd.DatetimeIndex) or len(index) != size or size == 0:
        return np.ones(size, dtype=bool)
    adjacent = np.ones(size, dtype=bool)
    deltas = np.diff(index.to_numpy()).astype("timedelta64[D]").astype(int)
    adjacent[1:] = deltas <= 1
    return adjacent
