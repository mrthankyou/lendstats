"""Pure metric functions, importable and testable in isolation.

Every function in these modules operates on plain ``pandas`` objects and has no
dependency on the client, the cache, or the configuration. That is deliberate: the
statistics can be unit-tested against hand-computed values, reused on data from
elsewhere, and read without following a call chain through an object graph.

Modules
-------
:mod:`~lendstats.metrics.base`
    Result plumbing (``to_dict`` / ``to_json``, :class:`~lendstats.metrics.base.Provenance`)
    and the insufficient-data guards.
:mod:`~lendstats.metrics.descriptive`
    Plain moments and quantiles - mean, variance, standard deviation, skew - with an
    explicit sample/population ``ddof``.
:mod:`~lendstats.metrics.quality`
    Coverage, gaps, staleness and outlier flags. Read this before the others.
:mod:`~lendstats.metrics.yield_`
    Realised yield, geometric vs arithmetic mean APY, realised-minus-quoted spread.
:mod:`~lendstats.metrics.stability`
    Rate volatility, return volatility, yield drawdown, AR(1) persistence, rank stability.
:mod:`~lendstats.metrics.composition`
    Reward share, emission decay, base floor, rank fragility.
:mod:`~lendstats.metrics.utilization`
    Utilisation reconstruction and its statistics - all carrying granularity flags.
:mod:`~lendstats.metrics.liquidity`
    Available liquidity, position coverage, TVL dynamics, reflexivity.
:mod:`~lendstats.metrics.tail`
    Historical VaR/CVaR, worst rolling windows, stress-window slicing.
:mod:`~lendstats.metrics.crosssection`
    Correlations, ranks, spread vs median, dispersion, concentration.

Examples
--------
>>> from lendstats.metrics.stability import apy_half_life
>>> from lendstats.metrics.composition import emission_half_life
"""

from __future__ import annotations

from . import (
    base,
    composition,
    crosssection,
    descriptive,
    liquidity,
    quality,
    stability,
    tail,
    utilization,
    yield_,
)

__all__ = [
    "base",
    "composition",
    "crosssection",
    "descriptive",
    "liquidity",
    "quality",
    "stability",
    "tail",
    "utilization",
    "yield_",
]
