"""Optional plotting helpers. Not imported by the core package.

Install with ``pip install lendstats[viz]``. The core library has no plotting
dependency and never will: charts are a presentation concern, and a statistics
package that drags in a rendering stack is harder to deploy and slower to import.

Every function here takes objects the core already produces and returns a
``matplotlib`` ``Axes``, so you can compose them into your own figures.

Examples
--------
>>> from lendstats.viz import plot_yield_decomposition          # doctest: +SKIP
>>> ax = plot_yield_decomposition(panel["aave-v3-usdc-ethereum"])  # doctest: +SKIP
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from matplotlib.axes import Axes

    from ..panel import PoolPanel, PoolStats

__all__ = [
    "plot_trailing_yield",
    "plot_universe_dispersion",
    "plot_utilisation",
    "plot_yield_decomposition",
]

_IMPORT_HINT = (
    "matplotlib is required for lendstats.viz; install it with `pip install lendstats[viz]`"
)


def _pyplot() -> Any:
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(_IMPORT_HINT) from exc
    return plt


def plot_yield_decomposition(pool: PoolStats, *, ax: Axes | None = None) -> Axes:
    """Stack base and reward APY through time.

    Parameters
    ----------
    pool
        A :class:`~lendstats.panel.PoolStats`.
    ax
        Existing axes to draw on; created if omitted.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    The reward band is drawn on top of the base band deliberately: it is the part
    that can be withdrawn by a governance vote, and stacking makes the base floor
    the visually persistent quantity.
    """
    plt = _pyplot()
    ax = ax or plt.subplots(figsize=(10, 4))[1]
    frame = pool.data.frame
    ax.stackplot(
        frame.index,
        frame["apy_base"].fillna(0.0) * 100,
        frame["apy_reward"].fillna(0.0) * 100,
        labels=["base APY", "reward APY"],
        alpha=0.85,
    )
    ax.set_ylabel("APY (%)")
    ax.set_title(f"{pool.key}: yield composition")
    ax.legend(loc="upper left")
    return ax


def plot_trailing_yield(
    pool: PoolStats,
    *,
    window: int = 30,
    benchmark: bool = True,
    ax: Axes | None = None,
) -> Axes:
    """Plot trailing realised yield, optionally against the universe median.

    Parameters
    ----------
    pool
        A :class:`~lendstats.panel.PoolStats`.
    window
        Trailing window in days.
    benchmark
        Overlay the panel's cross-sectional median trailing yield. Ignored when the
        pool is not attached to a panel.
    ax
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _pyplot()
    ax = ax or plt.subplots(figsize=(10, 4))[1]
    trailing = pool.yield_.rolling(window)
    ax.plot(trailing.index, trailing * 100, label=f"{pool.key} ({window}d realised)")
    if benchmark and pool.panel is not None:
        median = pool.panel.benchmark_trailing_yield(window=window)
        ax.plot(median.index, median * 100, "--", label="universe median", alpha=0.7)
    ax.set_ylabel("annualised yield (%)")
    ax.set_title(f"{pool.key}: trailing realised yield")
    ax.legend(loc="upper left")
    return ax


def plot_utilisation(
    pool: PoolStats,
    *,
    thresholds: tuple[float, ...] = (0.90, 0.95),
    ax: Axes | None = None,
) -> Axes:
    """Plot reconstructed utilisation with threshold guides.

    Parameters
    ----------
    pool
        A :class:`~lendstats.panel.PoolStats`.
    thresholds
        Horizontal guides to draw.
    ax
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    The title carries the granularity label, because a utilisation chart for an
    isolated-market protocol is a chart of the protocol aggregate and mislabelling it
    as the vault is the easiest mistake to make with this data.
    """
    plt = _pyplot()
    ax = ax or plt.subplots(figsize=(10, 4))[1]
    series = pool.utilization.series()
    ax.plot(series.index, series, label="utilisation")
    for threshold in thresholds:
        ax.axhline(threshold, linestyle=":", alpha=0.6)
    ax.set_ylim(0, 1)
    ax.set_ylabel("utilisation")
    provenance = pool.data.provenance
    suffix = " [PROTOCOL AGGREGATE]" if provenance.is_approximation else ""
    ax.set_title(f"{pool.key}: utilisation ({provenance.granularity}){suffix}")
    ax.legend(loc="upper left")
    return ax


def plot_universe_dispersion(panel: PoolPanel, *, ax: Axes | None = None) -> Axes:
    """Plot cross-sectional APY dispersion alongside the number of live markets.

    Parameters
    ----------
    panel
        A :class:`~lendstats.panel.PoolPanel`.
    ax
        Existing axes.

    Returns
    -------
    matplotlib.axes.Axes

    Notes
    -----
    ``n_markets`` is drawn on a twin axis because dispersion shrinks mechanically
    when few markets are observed; reading one without the other misleads at the
    edges of the sample.
    """
    plt = _pyplot()
    ax = ax or plt.subplots(figsize=(10, 4))[1]
    dispersion = panel.cross.dispersion(field="apy_base")
    ax.plot(dispersion.index, dispersion["iqr"] * 100, label="APY IQR")
    ax.set_ylabel("cross-sectional IQR (pp)")
    twin = ax.twinx()
    twin.plot(dispersion.index, dispersion["n_markets"], color="grey", alpha=0.4)
    twin.set_ylabel("markets observed")
    ax.set_title("universe APY dispersion (configured markets only)")
    ax.legend(loc="upper left")
    return ax
