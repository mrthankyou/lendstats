"""Per-pool panel construction: fetch, align, reconstruct, index, and score quality.

This module owns the step that everything else depends on. It takes the two raw
sources, puts them on a common strict daily grid, reconstructs supply and
utilisation, builds the three NAV indices, and attaches a
:class:`~lendstats.metrics.quality.QualityReport`. Get this wrong and every
downstream statistic is wrong in a way no amount of care in the metric functions can
repair - which is why the ordering of operations here is spelled out rather than
implied.

Order of operations
-------------------
1. Fetch the pool's yields chart. Convert percent to decimal (done in the client).
2. Reindex the yields frame onto a strict daily grid, forward-filling runs up to
   ``max_staleness_days`` and recording longer runs as gaps. **The gap inventory is
   computed from the yields chart only**, because that is the pool's own series; the
   protocol series has independent coverage and would otherwise contaminate it.
3. Fetch the protocol document, slice it to this market's chain and token, and
   reindex it onto the *same* grid with the same staleness rule.
4. Reconstruct ``supply = net + borrowed`` and ``utilisation = borrowed / supply``.
5. Build ``nav_base``, ``nav_reward``, ``nav_total``.
6. Flag APY outliers and assemble the quality report.

Alignment
---------
The yields chart and the protocol document are produced by different DefiLlama
pipelines and can be offset by up to a day. They are aligned on the UTC calendar day
and not otherwise adjusted, so a same-day comparison of APY and utilisation may pair
observations up to ~24h apart. This adds noise to
:func:`~lendstats.metrics.utilization.utilization_apy_correlation` and to
:func:`~lendstats.metrics.liquidity.reflexivity` at lag 0; it does not bias the level
statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from .client import PROTOCOL_TOTAL_TOKEN, DefiLlamaClient, FetchMeta
from .config import MarketConfig, PanelOptions
from .metrics.base import Provenance
from .metrics.quality import QualityReport, mad_outliers, quality_report
from .metrics.utilization import reconstruct_utilization
from .nav import GapRecord, nav_index, to_daily_grid

__all__ = ["PoolData", "build_pool_data"]

_LOG = logging.getLogger(__name__)

#: Columns of :attr:`PoolData.frame`, in order.
FRAME_COLUMNS = (
    "apy_base",
    "apy_reward",
    "apy_total",
    "apy_total_reported",
    "available_usd",
    "net_usd",
    "borrowed_usd",
    "supply_usd",
    "utilisation",
    "nav_base",
    "nav_reward",
    "nav_total",
)


@dataclass(frozen=True)
class PoolData:
    """One market's aligned daily panel, NAV indices and quality report.

    Attributes
    ----------
    market
        The configuration entry this data was built for.
    frame
        Daily-grid frame indexed by ``date`` with the columns listed in
        :data:`FRAME_COLUMNS`.
    quality
        Coverage, gaps, staleness and outlier flags. **Read this first.**
    gaps
        Runs of missing days longer than ``max_staleness_days``.
    outlier_flags
        Boolean series marking APY observations suspected of being artifacts.
    fetch_meta
        Provenance of each source fetch, keyed ``"yields"`` and ``"protocol"``.
    options
        The panel options used, so a result can be reproduced exactly.
    notes
        Construction-time warnings (missing token series, absent borrow data, ...).

    Notes
    -----
    Instances are frozen and the frame is not copied on access. Treat ``frame`` as
    read-only; mutating it invalidates the quality report that describes it.
    """

    market: MarketConfig
    frame: pd.DataFrame
    quality: QualityReport
    gaps: tuple[GapRecord, ...] = ()
    outlier_flags: pd.Series[bool] = field(default_factory=lambda: pd.Series(dtype=bool))
    fetch_meta: dict[str, FetchMeta] = field(default_factory=dict)
    options: PanelOptions = field(default_factory=PanelOptions)
    notes: tuple[str, ...] = ()

    # ------------------------------------------------------------------ series

    @property
    def key(self) -> str:
        """Market key."""
        return self.market.key

    @property
    def apy_base(self) -> pd.Series[float]:
        """Base supply APY, decimal."""
        return self.frame["apy_base"]

    @property
    def apy_reward(self) -> pd.Series[float]:
        """Incentive APY, decimal. Zero where the pool has no programme."""
        return self.frame["apy_reward"]

    @property
    def apy_total(self) -> pd.Series[float]:
        """``apy_base + apy_reward``, decimal."""
        return self.frame["apy_total"]

    @property
    def available_usd(self) -> pd.Series[float]:
        """Net (withdrawable) TVL in USD."""
        return self.frame["available_usd"]

    @property
    def utilisation(self) -> pd.Series[float]:
        """Reconstructed utilisation in ``[0, 1]``; see :attr:`provenance`."""
        return self.frame["utilisation"]

    @property
    def nav_base(self) -> pd.Series[float]:
        """NAV index compounding base APY only. The honest one."""
        return self.frame["nav_base"]

    @property
    def nav_reward(self) -> pd.Series[float]:
        """NAV index compounding reward APY only."""
        return self.frame["nav_reward"]

    @property
    def nav_total(self) -> pd.Series[float]:
        """NAV index compounding base + reward. An **upper bound**, not an estimate."""
        return self.frame["nav_total"]

    @property
    def provenance(self) -> Provenance:
        """Granularity of this market's utilisation reconstruction.

        Pool-level for ``reserve_model="single"``; a protocol x chain x asset
        aggregate for ``reserve_model="isolated"``. Attached to every
        utilisation-derived result.
        """
        if self.market.is_approximation:
            return Provenance.aggregate(
                "utilisation for this market is reconstructed at protocol x chain x "
                f"asset level; {self.market.protocol_slug} uses isolated markets, so "
                "the series aggregates every isolated market sharing "
                f"{self.market.chain}/{self.market.asset} and is coarser than this pool"
            )
        return Provenance(
            granularity="pool",
            is_approximation=False,
            note=(
                f"{self.market.protocol_slug} runs a single shared reserve per asset "
                "per chain, so the protocol-level reconstruction closely tracks this pool"
            ),
        )

    @property
    def is_empty(self) -> bool:
        """Whether the market returned no usable observations."""
        return self.frame.empty or int(self.frame["apy_base"].notna().sum()) == 0

    # ------------------------------------------------------------------ views

    def without_outliers(self) -> PoolData:
        """Return a copy with flagged APY observations removed and NAVs rebuilt.

        Flagged days become ``NaN`` in ``apy_base``, ``apy_reward``, ``apy_total``
        and the three NAV indices are recomputed from the masked series under the
        prevailing ``gap_policy="skip"``, so a removed day contributes no accrual.

        Returns
        -------
        PoolData
            A new instance. The original is unchanged.

        Notes
        -----
        This exists so headline metrics can be reported **both ways**. Removing
        flagged points is a judgement about what the data means, not a correction,
        and the library refuses to make that judgement silently on your behalf.
        Compare the two columns in ``describe()``: if they agree, the artifacts do
        not matter for your question; if they diverge, you now know the number was
        resting on a handful of suspect days.
        """
        if self.outlier_flags.empty or not bool(self.outlier_flags.any()):
            return self
        frame = self.frame.copy()
        mask = self.outlier_flags.reindex(frame.index).fillna(False).to_numpy()
        for column in ("apy_base", "apy_reward", "apy_total"):
            frame.loc[mask, column] = np.nan
        frame = _attach_navs(frame, self.options)
        return PoolData(
            market=self.market,
            frame=frame,
            quality=self.quality,
            gaps=self.gaps,
            outlier_flags=self.outlier_flags,
            fetch_meta=self.fetch_meta,
            options=self.options,
            notes=(*self.notes, "flagged APY observations excluded"),
        )

    def slice(self, start: pd.Timestamp | None, end: pd.Timestamp | None) -> PoolData:
        """Return a date-restricted copy.

        Parameters
        ----------
        start, end
            Inclusive bounds; ``None`` leaves that side unbounded.

        Returns
        -------
        PoolData
            NAV indices are **not** rebased: ratios within the slice are unaffected,
            and levels remain comparable to the parent. The quality report is
            recomputed for the slice.

        Notes
        -----
        Coverage is measured against the **requested** bounds, not against the rows
        that happen to survive the slice. A pool that listed midway through the
        requested window reports the low coverage that implies, rather than 100% of
        the days it was present for. This matters most in
        :meth:`lendstats.panel.StressAccessor.compare`, where periods are short and a
        pool being absent for most of one is exactly the fact you need to see.
        """
        lo = pd.Timestamp(start).normalize() if start is not None else None
        hi = pd.Timestamp(end).normalize() if end is not None else None
        frame = self.frame
        if lo is not None:
            frame = frame[frame.index >= lo]
        if hi is not None:
            frame = frame[frame.index <= hi]
        gaps = tuple(
            g for g in self.gaps if (lo is None or g.end >= lo) and (hi is None or g.start <= hi)
        )
        report = quality_report(
            frame[["apy_base", "available_usd"]],
            key=self.key,
            gaps=gaps,
            start=lo,
            end=hi,
            mad_window=self.options.mad_window,
            mad_threshold=self.options.mad_threshold,
            max_staleness_days=self.options.max_staleness_days,
        )
        return PoolData(
            market=self.market,
            frame=frame,
            quality=report,
            gaps=gaps,
            outlier_flags=self.outlier_flags.reindex(frame.index).fillna(False),
            fetch_meta=self.fetch_meta,
            options=self.options,
            notes=self.notes,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable description of this pool's data provenance.

        The daily frame itself is not included - use ``pool.frame`` for that. This
        is the metadata a downstream consumer needs in order to decide whether the
        numbers are usable.
        """
        return {
            "key": self.key,
            "pool_id": self.market.pool_id,
            "protocol_slug": self.market.protocol_slug,
            "chain": self.market.chain,
            "asset": self.market.asset,
            "reserve_model": self.market.reserve_model,
            "granularity": self.provenance.granularity,
            "is_approximation": self.provenance.is_approximation,
            "provenance_note": self.provenance.note,
            "quality": self.quality.to_dict(),
            "fetch": {k: v.to_dict() for k, v in self.fetch_meta.items()},
            "options": self.options.model_dump(mode="json"),
            "notes": list(self.notes),
        }


def build_pool_data(
    market: MarketConfig,
    client: DefiLlamaClient,
    *,
    options: PanelOptions,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> PoolData:
    """Fetch, align and index one market.

    Parameters
    ----------
    market
        The market to build.
    client
        Source client. Supply one with ``cache.offline=True`` to work with no
        network at all.
    options
        Compounding, staleness and outlier settings.
    start, end
        Optional window bounds. The daily grid spans exactly this range when both
        are given; otherwise it spans the observed data.

    Returns
    -------
    PoolData

    Raises
    ------
    lendstats.errors.SourceError
        And its subclasses, propagated from the client. A market whose *protocol*
        document is unavailable still yields a :class:`PoolData` with ``NaN``
        utilisation and an explanatory note - the yields data is the primary series
        and is not held hostage to the secondary one.

    Notes
    -----
    A market that returns no yields observations at all produces an empty
    :class:`PoolData` with a populated quality report rather than an exception, so
    one dead pool cannot abort a whole-universe run.
    """
    notes: list[str] = []
    fetch_meta: dict[str, FetchMeta] = {}

    yields = client.yield_chart(market.pool_id)
    fetch_meta["yields"] = yields.meta
    raw = yields.frame

    lo = pd.Timestamp(start).normalize() if start is not None else None
    hi = pd.Timestamp(end).normalize() if end is not None else None
    if raw.empty:
        empty = _empty_frame()
        return PoolData(
            market=market,
            frame=empty,
            quality=quality_report(
                empty, key=market.key, max_staleness_days=options.max_staleness_days
            ),
            fetch_meta=fetch_meta,
            options=options,
            notes=("the yields chart returned no observations for this pool id",),
        )

    windowed = raw
    if lo is not None:
        windowed = windowed[windowed.index >= lo]
    if hi is not None:
        windowed = windowed[windowed.index <= hi]
    if windowed.empty:
        empty = _empty_frame()
        return PoolData(
            market=market,
            frame=empty,
            quality=quality_report(
                empty, key=market.key, max_staleness_days=options.max_staleness_days
            ),
            fetch_meta=fetch_meta,
            options=options,
            notes=("no observations fall inside the requested window",),
        )

    grid_frame, gaps = to_daily_grid(
        windowed[["apy_base", "apy_reward", "apy_total_reported", "available_usd"]],
        max_staleness_days=options.max_staleness_days,
        start=lo,
        end=hi,
    )
    grid_frame["apy_reward"] = (
        grid_frame["apy_reward"].fillna(0.0).where(grid_frame["apy_base"].notna())
    )
    grid_frame["apy_total"] = grid_frame["apy_base"] + grid_frame["apy_reward"]

    net, borrowed, protocol_notes, protocol_meta = _protocol_series(
        market, client, pd.DatetimeIndex(grid_frame.index), options
    )
    notes.extend(protocol_notes)
    if protocol_meta is not None:
        fetch_meta["protocol"] = protocol_meta

    grid_frame["net_usd"] = net
    grid_frame["borrowed_usd"] = borrowed
    grid_frame["supply_usd"] = net + borrowed
    grid_frame["utilisation"] = reconstruct_utilization(net, borrowed)

    frame = _attach_navs(grid_frame, options)
    frame = frame.reindex(columns=list(FRAME_COLUMNS))

    flags = mad_outliers(
        frame["apy_base"], window=options.mad_window, threshold=options.mad_threshold
    )
    report = quality_report(
        frame[["apy_base", "available_usd"]],
        key=market.key,
        gaps=gaps,
        start=lo,
        end=hi,
        mad_window=options.mad_window,
        mad_threshold=options.mad_threshold,
        max_staleness_days=options.max_staleness_days,
    )
    if notes:
        report = replace(report, notes=(*report.notes, *notes))

    return PoolData(
        market=market,
        frame=frame,
        quality=report,
        gaps=tuple(gaps),
        outlier_flags=flags,
        fetch_meta=fetch_meta,
        options=options,
        notes=tuple(notes),
    )


# ------------------------------------------------------------------- internals


def _empty_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex([], name="date")
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in FRAME_COLUMNS}, index=index)


def _attach_navs(frame: pd.DataFrame, options: PanelOptions) -> pd.DataFrame:
    """Add the three NAV indices to ``frame`` (in place on a copy)."""
    out = frame.copy()
    out["nav_base"] = nav_index(out["apy_base"], compounding=options.compounding)
    out["nav_reward"] = nav_index(out["apy_reward"], compounding=options.compounding)
    out["nav_total"] = nav_index(out["apy_total"], compounding=options.compounding)
    return out


def _protocol_series(
    market: MarketConfig,
    client: DefiLlamaClient,
    grid: pd.DatetimeIndex,
    options: PanelOptions,
) -> tuple[pd.Series[float], pd.Series[float], list[str], FetchMeta | None]:
    """Slice the protocol document to this market and align it to ``grid``.

    Returns ``(net_usd, borrowed_usd, notes, meta)``. Both series are all-``NaN``
    when the protocol document is unusable, which leaves utilisation undefined
    rather than guessed.
    """
    notes: list[str] = []
    empty = pd.Series(np.nan, index=grid, dtype="float64")
    try:
        fetched = client.protocol_tvl(market.protocol_slug)
    except Exception as exc:
        notes.append(
            f"protocol TVL unavailable for {market.protocol_slug!r} ({type(exc).__name__}: "
            f"{exc}); utilisation is undefined for this market"
        )
        _LOG.warning("protocol fetch failed for %s: %s", market.key, exc)
        return empty, empty.copy(), notes, None

    document = fetched.frame
    net, net_note = _section_series(document, market.chain, market.tvl_token_symbol, grid, options)
    borrowed, borrow_note = _section_series(
        document, market.borrowed_key, market.tvl_token_symbol, grid, options
    )
    for note in (net_note, borrow_note):
        if note:
            notes.append(note)
    return net, borrowed, notes, fetched.meta


def _section_series(
    document: pd.DataFrame,
    section: str,
    token: str,
    grid: pd.DatetimeIndex,
    options: PanelOptions,
) -> tuple[pd.Series[float], str | None]:
    """Extract one ``(section, token)`` series and align it to the daily grid."""
    empty = pd.Series(np.nan, index=grid, dtype="float64")
    if document.empty:
        return empty, f"protocol document contains no series for section {section!r}"

    in_section = document[document["section"] == section]
    if in_section.empty:
        available = sorted({str(s) for s in document["section"].unique()})[:12]
        return empty, (
            f"protocol document has no section {section!r}; available sections "
            f"include {available}. Check the 'chain' spelling in your config - "
            "DefiLlama chain names are case-sensitive."
        )

    if token == PROTOCOL_TOTAL_TOKEN:
        rows = in_section[in_section["token"] == PROTOCOL_TOTAL_TOKEN]
        note: str | None = None
    else:
        wanted = token.upper()
        rows = in_section[in_section["token"].str.upper() == wanted]
        note = None
        if rows.empty:
            tokens = sorted(
                {str(t) for t in in_section["token"].unique() if t != PROTOCOL_TOTAL_TOKEN}
            )
            return empty, (
                f"section {section!r} has no token series for {token!r}; observed tokens: "
                f"{tokens[:12]}. Utilisation is left undefined. Set 'token_symbol' in the "
                "market config to the correct symbol, or to '__total__' to accept a "
                "coarser, all-asset aggregate."
            )

    series = (
        rows.set_index("date")["value_usd"].astype("float64").sort_index().groupby(level=0).last()
    )
    aligned = (
        series.reindex(series.index.union(grid))
        .ffill(limit=options.max_staleness_days)
        .reindex(grid)
    )
    return aligned, note
