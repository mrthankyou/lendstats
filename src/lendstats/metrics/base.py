"""Shared result types and numeric helpers for the metric modules.

Two things live here that every metric module needs.

**Result plumbing.** Every structured result inherits :class:`ResultMixin`, which
gives it ``to_dict()`` and ``to_json()`` that know how to flatten pandas and numpy
objects. :class:`MetricResult` wraps a value together with its units, window and -
crucially - its :class:`Provenance`, so a number can never travel without the
granularity caveat that qualifies it.

**Numeric guards.** :func:`finite`, :func:`enough`, and :func:`nan_if_insufficient`
implement the library-wide design rule: *a metric computed on insufficient data
returns ``NaN``; it never returns a number that looks confident.*
"""

from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from typing import Any, Generic, TypeVar

import numpy as np
import pandas as pd

from ..constants import MIN_OBS_FOR_STATISTIC, Granularity

__all__ = [
    "POOL_LEVEL",
    "MetricResult",
    "Provenance",
    "ResultMixin",
    "as_float",
    "as_int",
    "as_timestamp",
    "enough",
    "finite",
    "is_degenerate",
    "nan_if_insufficient",
    "to_jsonable",
]

#: Relative width below which a series is treated as constant. Testing
#: ``std() == 0`` is unsafe: the standard deviation of a mathematically constant
#: float series is typically ~1e-17 rather than exactly zero, which is enough to
#: send a regression or a correlation down a path that produces meaningless output
#: (and, in SciPy, a catastrophic-cancellation warning).
DEGENERACY_TOLERANCE = 1e-12

T = TypeVar("T")


def to_jsonable(obj: Any) -> Any:
    """Recursively convert an object into something ``json.dumps`` accepts.

    Handles dataclasses, mappings, sequences, ``pandas`` ``Series``/``DataFrame``/
    ``Timestamp``/``NaT``, ``numpy`` scalars, ``datetime``/``date``, and non-finite
    floats (``NaN``/``inf`` become ``None``, which is the only JSON-legal encoding).

    Parameters
    ----------
    obj
        Any object.

    Returns
    -------
    object
        A structure composed only of ``dict``, ``list``, ``str``, ``int``,
        ``float``, ``bool`` and ``None``.
    """
    if obj is None or isinstance(obj, str | bool | int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.generic):
        return to_jsonable(obj.item())
    if obj is pd.NaT:
        return None
    if isinstance(obj, pd.Timestamp | dt.datetime):
        return obj.isoformat()
    if isinstance(obj, dt.date):
        return obj.isoformat()
    if isinstance(obj, pd.Series):
        return {str(to_jsonable(k)): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, pd.DataFrame):
        return [
            {str(c): to_jsonable(v) for c, v in row.items()}
            for _, row in obj.reset_index().iterrows()
        ]
    if isinstance(obj, pd.Index | np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: to_jsonable(v) for k, v in asdict(obj).items()}
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, Sequence | set | frozenset):
        return [to_jsonable(v) for v in obj]
    return str(obj)


class ResultMixin:
    """Adds ``to_dict`` / ``to_json`` to any dataclass result type."""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable mapping of this result."""
        payload = to_jsonable(self)
        if not isinstance(payload, dict):  # pragma: no cover - dataclasses only
            raise TypeError(f"{type(self).__name__} did not serialise to a mapping")
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        """Return this result as a JSON string.

        Non-finite floats are encoded as ``null`` (``allow_nan`` is off), so the
        output is valid JSON for any consumer, not just Python's decoder.
        """
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)


@dataclass(frozen=True, slots=True)
class Provenance(ResultMixin):
    """Where a number came from and how far it should be trusted.

    Attributes
    ----------
    granularity
        ``"pool"`` if the underlying series is measured at the level of the pool
        being reported; ``"protocol_chain_asset_aggregate"`` if it was reconstructed
        from protocol-level TVL and is therefore an aggregate over every isolated
        market sharing that protocol x chain x asset.
    is_approximation
        ``True`` whenever the granularity is coarser than the reported entity, i.e.
        whenever the number describes something adjacent to, but not identical with,
        the pool.
    note
        Short human-readable explanation of the approximation, if any.

    Notes
    -----
    This is not documentation, it is data: it is carried on every result object and
    materialises as real columns in
    :meth:`lendstats.panel.PoolPanel.describe`. Metrics read from the per-pool yields
    chart are pool-level; metrics derived from reconstructed utilisation inherit the
    market's :attr:`~lendstats.config.MarketConfig.reserve_model`.
    """

    granularity: Granularity = "pool"
    is_approximation: bool = False
    note: str | None = None

    @classmethod
    def aggregate(cls, note: str | None = None) -> Provenance:
        """Build provenance for a protocol x chain x asset aggregate."""
        return cls(
            granularity="protocol_chain_asset_aggregate",
            is_approximation=True,
            note=note
            or (
                "reconstructed from protocol-level TVL; aggregates every isolated "
                "market sharing this protocol x chain x asset"
            ),
        )


#: Provenance for a statistic read directly from the per-pool yields chart.
POOL_LEVEL = Provenance()


@dataclass(frozen=True, slots=True)
class MetricResult(ResultMixin, Generic[T]):
    """A metric value with its units, window and provenance.

    Attributes
    ----------
    name
        Metric identifier, e.g. ``"realized_yield_30d"``. Stable across versions.
    value
        The value. Scalars, ``Series`` and ``DataFrame`` are all permitted; the
        serialisation helpers handle each.
    units
        Human-readable unit, e.g. ``"decimal_annualised"``, ``"bps_per_day"``,
        ``"days"``, ``"fraction"``, ``"usd"``, ``"correlation"``, ``"dimensionless"``.
    window_days
        Trailing window the value was computed over, or ``None`` for full history.
    provenance
        See :class:`Provenance`.
    n_obs
        Number of finite observations that actually entered the computation.
    detail
        Free-form extras (fit diagnostics, thresholds, dates).
    """

    name: str
    value: T
    units: str
    window_days: int | None = None
    provenance: Provenance = POOL_LEVEL
    n_obs: int = 0
    detail: dict[str, Any] = field(default_factory=dict)

    @property
    def granularity(self) -> Granularity:
        """Convenience accessor for ``provenance.granularity``."""
        return self.provenance.granularity

    @property
    def is_approximation(self) -> bool:
        """Convenience accessor for ``provenance.is_approximation``."""
        return self.provenance.is_approximation


# ------------------------------------------------------------------- guards


def finite(series: pd.Series[Any] | Iterable[float]) -> pd.Series[float]:
    """Return ``series`` as float, with ``NaN`` and infinities removed.

    Parameters
    ----------
    series
        Input values. Anything pandas can turn into a numeric ``Series``.

    Returns
    -------
    pandas.Series
        Float series containing only finite values, index preserved.
    """
    s = series if isinstance(series, pd.Series) else pd.Series(list(series), dtype="float64")
    numeric = pd.to_numeric(s, errors="coerce").astype("float64")
    return numeric[np.isfinite(numeric.to_numpy())]


def as_float(value: object) -> float:
    """Coerce a pandas cell or label to ``float``, or ``NaN`` if it will not convert.

    Parameters
    ----------
    value
        Anything pandas hands back from ``.loc`` / ``.iterrows`` / ``idxmin``.

    Returns
    -------
    float

    Notes
    -----
    Indexing a ``DataFrame`` returns a value whose static type is a wide union, so
    calling ``float()`` on it directly does not type-check even when it is always a
    number at runtime. Rather than sprinkling casts across every call site, the
    narrowing lives here - and, because it returns ``NaN`` instead of raising, it
    also enforces the library-wide rule that an unusable value becomes ``NaN``.
    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return float("nan")


def as_int(value: object, default: int = 0) -> int:
    """Coerce a pandas cell to ``int``, falling back to ``default``. See :func:`as_float`."""
    try:
        return int(value)  # type: ignore[call-overload, no-any-return]
    except (TypeError, ValueError):
        return default


def as_timestamp(value: object) -> pd.Timestamp | None:
    """Coerce a pandas index label to ``Timestamp``, or ``None``. See :func:`as_float`."""
    if value is None or value is pd.NaT:
        return None
    try:
        return pd.Timestamp(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def is_degenerate(values: pd.Series[Any] | np.ndarray) -> bool:
    """Whether a series is constant to within floating-point noise.

    Parameters
    ----------
    values
        Numeric series or array.

    Returns
    -------
    bool
        ``True`` when the range of the finite values is at or below
        ``DEGENERACY_TOLERANCE`` relative to their scale, or when fewer than two
        finite values remain.

    Notes
    -----
    Regressions, correlations and rank statistics are all undefined on a constant
    input. Every such call site in this library guards with this function and
    returns ``NaN``, rather than returning whatever the underlying routine happens
    to produce from 1e-17 of numerical dust.
    """
    array = np.asarray(
        values.to_numpy() if isinstance(values, pd.Series) else values, dtype="float64"
    )
    array = array[np.isfinite(array)]
    if array.size < 2:
        return True
    scale = float(np.abs(array).max())
    return bool(float(np.ptp(array)) <= DEGENERACY_TOLERANCE * max(scale, 1.0))


def enough(series: pd.Series[Any], minimum: int = MIN_OBS_FOR_STATISTIC) -> bool:
    """Whether ``series`` has at least ``minimum`` finite observations."""
    return len(finite(series)) >= minimum


def nan_if_insufficient(
    series: pd.Series[Any], minimum: int = MIN_OBS_FOR_STATISTIC
) -> pd.Series[float] | None:
    """Return the finite subset of ``series``, or ``None`` if it is too short.

    This is the standard opening move of every metric function::

        clean = nan_if_insufficient(apy, minimum=10)
        if clean is None:
            return float("nan")

    Returning ``None`` rather than raising keeps metric functions total: a caller
    can compute a full summary over a ragged universe without exception handling,
    and the accompanying :class:`~lendstats.metrics.quality.QualityReport` explains
    every ``NaN``.
    """
    clean = finite(series)
    return None if len(clean) < minimum else clean
