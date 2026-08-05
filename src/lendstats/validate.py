"""Measure the utilisation reconstruction against ground truth.

The library reconstructs utilisation from free-tier protocol TVL rather than reading
it from the paid ``chartLendBorrow`` endpoint (see
:mod:`lendstats.metrics.utilization`). That reconstruction is an approximation, and
an approximation whose error has never been measured is a guess with better
manners.

This module is how the library earns trust in its own approximation: you supply
ground-truth observations gathered by hand, and it reports the error distribution -
overall, and split by ``reserve_model``, because the whole point of that flag is the
claim that single-reserve markets are accurate and isolated-market ones are not.

Gathering ground truth
----------------------
Ground truth means the pool's *actual* utilisation on a given date, from a source
this library does not use. In practice:

- a protocol's own analytics UI (Aave's market page, Morpho's vault page),
- a subgraph query for ``totalSupply`` and ``totalBorrow`` at a block,
- a direct contract read at a historical block.

Ten to thirty observations per market, spread across the sample and deliberately
including at least one stress episode, is enough to characterise the error.

CSV format
----------
Columns ``key``, ``date``, ``utilisation``, plus optional ``source`` and ``notes``::

    key,date,utilisation,source
    aave-v3-usdc-ethereum,2024-03-01,0.9214,aave app
    morpho-blue-usdc-ethereum,2024-03-01,0.9431,morpho vault page

``utilisation`` may be given as a decimal (``0.92``) or as a percent (``92``);
values above 1.5 are interpreted as percent and converted, since no real utilisation
exceeds 1.

What to expect
--------------
For single-reserve markets a mean absolute error of a few percentage points is
normal and is dominated by timestamp alignment - the reconstruction is a daily
snapshot and your ground truth is an instant. For isolated-market protocols the
error is *not* an alignment artifact: it is the gap between one vault and the
protocol-wide aggregate, and it can be tens of percentage points. Seeing that
difference in the report is the intended outcome, not a failure.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import ConfigError
from .metrics.base import ResultMixin, as_float, as_timestamp
from .panel import PoolPanel
from .universe import Universe

__all__ = [
    "ValidationReport",
    "load_ground_truth",
    "validate_from_config",
    "validate_utilisation",
]

_LOG = logging.getLogger(__name__)

#: Values above this are interpreted as percent rather than decimal.
_PERCENT_THRESHOLD = 1.5


@dataclass(frozen=True, slots=True)
class ValidationReport(ResultMixin):
    """Error distribution of the utilisation reconstruction.

    Attributes
    ----------
    observations
        Per-observation detail: ``key``, ``date``, ``truth``, ``reconstructed``,
        ``error`` (reconstructed minus truth), ``abs_error``, ``reserve_model``,
        ``granularity``, ``source``.
    by_market
        Per-market summary: ``n``, ``mean_error``, ``mean_abs_error``,
        ``median_abs_error``, ``p95_abs_error``, ``max_abs_error``,
        ``reserve_model``, ``granularity``.
    by_reserve_model
        The same statistics aggregated by ``reserve_model``. **This is the table
        that tests the library's central claim** - that ``"single"`` markets track
        the pool and ``"isolated"`` ones do not.
    n_observations
        Total observations matched to a reconstructed value.
    n_unmatched
        Ground-truth rows with no reconstructed value on that date (market not
        configured, date outside the loaded window, or utilisation undefined).
    mean_error
        Signed mean of ``reconstructed - truth``. A non-zero value is a **bias**:
        the reconstruction is systematically high or low, which is more concerning
        than symmetric noise of the same size.
    mean_abs_error, median_abs_error, p95_abs_error, max_abs_error
        Magnitude of the error, in utilisation points.
    correlation
        Pearson correlation between truth and reconstruction across all matched
        observations.
    notes
        Warnings raised while matching.
    """

    observations: pd.DataFrame
    by_market: pd.DataFrame
    by_reserve_model: pd.DataFrame
    n_observations: int
    n_unmatched: int
    mean_error: float
    mean_abs_error: float
    median_abs_error: float
    p95_abs_error: float
    max_abs_error: float
    correlation: float
    notes: tuple[str, ...] = ()

    def summary_text(self) -> str:
        """Render a short human-readable summary, as printed by the CLI."""
        lines = [
            "utilisation reconstruction validation",
            f"  matched observations : {self.n_observations}",
            f"  unmatched            : {self.n_unmatched}",
            f"  mean error (bias)    : {self.mean_error:+.4f}",
            f"  mean abs error       : {self.mean_abs_error:.4f}",
            f"  median abs error     : {self.median_abs_error:.4f}",
            f"  p95 abs error        : {self.p95_abs_error:.4f}",
            f"  max abs error        : {self.max_abs_error:.4f}",
            f"  correlation          : {self.correlation:.4f}",
        ]
        if not self.by_reserve_model.empty:
            lines.append("  by reserve model:")
            for model, row in self.by_reserve_model.iterrows():
                lines.append(
                    f"    {model:<9} n={int(row['n']):<4} "
                    f"bias={row['mean_error']:+.4f} "
                    f"mae={row['mean_abs_error']:.4f} "
                    f"p95={row['p95_abs_error']:.4f}"
                )
        for note in self.notes:
            lines.append(f"  note: {note}")
        return "\n".join(lines)


def load_ground_truth(path: str | Path) -> pd.DataFrame:
    """Read a ground-truth CSV.

    Parameters
    ----------
    path
        CSV with columns ``key``, ``date``, ``utilisation`` and optionally
        ``source`` and ``notes``.

    Returns
    -------
    pandas.DataFrame
        Normalised: ``date`` as midnight-UTC timestamps, ``utilisation`` as a
        decimal in ``[0, 1]``.

    Raises
    ------
    ConfigError
        If the file is missing, has no rows, or lacks a required column.
    """
    p = Path(path).expanduser()
    if not p.exists():
        raise ConfigError(f"ground-truth file not found: {p}")
    frame = pd.read_csv(p)
    missing = {"key", "date", "utilisation"} - set(frame.columns)
    if missing:
        raise ConfigError(
            f"ground-truth file {p} is missing column(s) {sorted(missing)}; "
            "expected key,date,utilisation[,source,notes]"
        )
    if frame.empty:
        raise ConfigError(f"ground-truth file {p} has no rows")

    out = frame.copy()
    out["key"] = out["key"].astype(str).str.strip()
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    values = pd.to_numeric(out["utilisation"], errors="coerce").astype("float64")
    # Accept percent input: nothing real exceeds 1.0, so >1.5 must be percent.
    out["utilisation"] = values.where(values <= _PERCENT_THRESHOLD, values / 100.0)
    if "source" not in out.columns:
        out["source"] = ""
    return out.dropna(subset=["date", "utilisation"])


def validate_utilisation(panel: PoolPanel, truth: pd.DataFrame) -> ValidationReport:
    """Compare reconstructed utilisation against ground-truth observations.

    Parameters
    ----------
    panel
        A loaded panel. Its window must cover the ground-truth dates.
    truth
        Ground truth from :func:`load_ground_truth`, or any frame with ``key``,
        ``date`` and ``utilisation`` columns.

    Returns
    -------
    ValidationReport

    Notes
    -----
    Matching is on the exact UTC calendar day; no nearest-date snapping, because
    silently matching a ground-truth observation to a neighbouring day would fold an
    alignment error into the measurement this function exists to make.

    Errors are reported in **utilisation points** (0.05 means five percentage
    points), not as relative errors. A relative error is misleading near the ends of
    the range, where it is exactly the region that matters.
    """
    notes: list[str] = []
    records: list[dict[str, object]] = []
    unmatched = 0

    for row in truth.itertuples(index=False):
        key = str(row.key)
        raw_date = as_timestamp(row.date)
        if raw_date is None:
            unmatched += 1
            continue
        date = raw_date.normalize()
        observed = as_float(row.utilisation)
        if key not in panel:
            unmatched += 1
            notes.append(f"{key!r} is not in the loaded panel")
            continue
        pool = panel[key]
        series = pool.data.utilisation
        if date not in series.index or not np.isfinite(series.loc[date]):
            unmatched += 1
            continue
        reconstructed = float(series.loc[date])
        records.append(
            {
                "key": key,
                "date": date,
                "truth": observed,
                "reconstructed": reconstructed,
                "error": reconstructed - observed,
                "abs_error": abs(reconstructed - observed),
                "reserve_model": pool.data.market.reserve_model,
                "granularity": pool.data.provenance.granularity,
                "source": str(getattr(row, "source", "")),
            }
        )

    observations = pd.DataFrame.from_records(records)
    if observations.empty:
        return ValidationReport(
            observations=observations,
            by_market=pd.DataFrame(),
            by_reserve_model=pd.DataFrame(),
            n_observations=0,
            n_unmatched=unmatched,
            mean_error=float("nan"),
            mean_abs_error=float("nan"),
            median_abs_error=float("nan"),
            p95_abs_error=float("nan"),
            max_abs_error=float("nan"),
            correlation=float("nan"),
            notes=(*dict.fromkeys(notes), "no ground-truth observation could be matched"),
        )

    by_market = _summarise(observations, ["key", "reserve_model", "granularity"])
    by_model = _summarise(observations, ["reserve_model"])
    errors = observations["error"]
    abs_errors = observations["abs_error"]
    if len(observations) >= 3 and float(observations["truth"].std()) > 0:
        correlation = float(observations["truth"].corr(observations["reconstructed"]))
    else:
        correlation = float("nan")

    return ValidationReport(
        observations=observations.sort_values(["key", "date"]).reset_index(drop=True),
        by_market=by_market,
        by_reserve_model=by_model,
        n_observations=len(observations),
        n_unmatched=unmatched,
        mean_error=float(errors.mean()),
        mean_abs_error=float(abs_errors.mean()),
        median_abs_error=float(abs_errors.median()),
        p95_abs_error=float(abs_errors.quantile(0.95)),
        max_abs_error=float(abs_errors.max()),
        correlation=correlation,
        notes=tuple(dict.fromkeys(notes)),
    )


def validate_from_config(
    config_path: str | Path,
    truth_path: str | Path,
    *,
    offline: bool = False,
) -> ValidationReport:
    """Load a universe, load ground truth, and validate - the one-call entry point.

    Parameters
    ----------
    config_path
        Universe YAML.
    truth_path
        Ground-truth CSV; see the module docstring for the format.
    offline
        Run entirely from the parquet cache.

    Returns
    -------
    ValidationReport

    Examples
    --------
    >>> report = validate_from_config("configs/universe.yaml", "truth.csv")  # doctest: +SKIP
    >>> print(report.summary_text())                                          # doctest: +SKIP
    """
    truth = load_ground_truth(truth_path)
    universe = Universe.from_config(config_path, offline=offline)
    start = truth["date"].min()
    end = truth["date"].max()
    with universe:
        panel = universe.load(start=start, end=end)
        return validate_utilisation(panel, truth)


def _summarise(observations: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Aggregate the per-observation error frame by one or more keys."""
    grouped = observations.groupby(by, dropna=False)
    summary = grouped.agg(
        n=("abs_error", "size"),
        mean_error=("error", "mean"),
        mean_abs_error=("abs_error", "mean"),
        median_abs_error=("abs_error", "median"),
        p95_abs_error=("abs_error", lambda s: float(s.quantile(0.95))),
        max_abs_error=("abs_error", "max"),
    )
    return summary
