"""The entry point: load a configured universe into a :class:`~lendstats.panel.PoolPanel`.

Examples
--------
>>> from lendstats import Universe
>>> u = Universe.from_config("configs/universe.yaml")     # doctest: +SKIP
>>> panel = u.load(start="2023-01-01")                    # doctest: +SKIP
>>> panel.describe(families=["yield", "stability"])       # doctest: +SKIP
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from .client import DefiLlamaClient
from .config import UniverseConfig
from .errors import SourceError
from .panel import PoolPanel
from .pooldata import PoolData, build_pool_data

__all__ = ["Universe"]

_LOG = logging.getLogger(__name__)


class Universe:
    """A validated set of markets plus the client that fetches them.

    Parameters
    ----------
    config
        Validated universe configuration.
    client
        Source client. One is constructed from ``config.http`` and ``config.cache``
        if not supplied.

    Notes
    -----
    The universe owns the client, so a single :class:`Universe` reuses one
    connection pool, one in-process memo and one parquet cache across every market.
    Markets sharing a protocol therefore issue one protocol request between them.
    """

    def __init__(self, config: UniverseConfig, client: DefiLlamaClient | None = None) -> None:
        self.config = config
        self.client = client or DefiLlamaClient(http=config.http, cache=config.cache)

    def __repr__(self) -> str:
        return f"<Universe {len(self.config.markets)} markets: {', '.join(self.config.keys)}>"

    @classmethod
    def from_config(
        cls,
        path: str | Path,
        *,
        client: DefiLlamaClient | None = None,
        offline: bool | None = None,
        cache_dir: str | Path | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> Universe:
        """Load a universe from a YAML configuration file.

        Parameters
        ----------
        path
            Path to the YAML universe definition.
        client
            Pre-built client. Overrides ``offline``, ``cache_dir`` and ``transport``.
        offline
            Override ``cache.offline``. ``True`` guarantees no socket is opened; a
            cache miss then raises :class:`~lendstats.errors.CacheMissError`.
        cache_dir
            Override ``cache.directory``.
        transport
            Override the ``httpx`` transport. Tests pass an
            ``httpx.MockTransport`` here to run entirely offline against fixtures.

        Returns
        -------
        Universe

        Raises
        ------
        lendstats.errors.ConfigError
            If the file is missing or fails validation.
        """
        config = UniverseConfig.from_yaml(path)
        if client is None:
            cache = config.cache
            updates: dict[str, Any] = {}
            if offline is not None:
                updates["offline"] = offline
            if cache_dir is not None:
                updates["directory"] = Path(cache_dir)
            if updates:
                cache = cache.model_copy(update=updates)
            client = DefiLlamaClient(http=config.http, cache=cache, transport=transport)
        return cls(config, client)

    def load(
        self,
        *,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        keys: list[str] | None = None,
        skip_failures: bool = True,
    ) -> PoolPanel:
        """Fetch and build every configured market.

        Parameters
        ----------
        start, end
            Inclusive window bounds. ``None`` uses each market's own coverage,
            which makes the panel ragged - fine for per-pool statistics, and worth
            pinning with an explicit ``start`` before doing anything cross-sectional.
        keys
            Restrict to these market keys.
        skip_failures
            When ``True`` (default) a market whose source fetch fails is included as
            an empty :class:`~lendstats.pooldata.PoolData` carrying the error in its
            quality notes, so one dead pool cannot abort a whole-universe run. When
            ``False`` the underlying :class:`~lendstats.errors.SourceError`
            propagates.

        Returns
        -------
        PoolPanel

        Notes
        -----
        Markets are fetched sequentially and paced by ``http.min_interval_s``. This
        is intentional: the endpoints are free and unauthenticated, and hammering
        them in parallel is how a shared resource gets rate-limited for everyone.

        Examples
        --------
        >>> panel = universe.load(start="2023-01-01", end="2024-12-31")  # doctest: +SKIP
        """
        selected = [m for m in self.config.markets if keys is None or m.key in keys]
        if keys is not None:
            missing = sorted(set(keys) - {m.key for m in selected})
            if missing:
                raise KeyError(f"unknown market keys {missing}; configured: {self.config.keys}")

        pools: list[PoolData] = []
        for market in selected:
            try:
                pools.append(
                    build_pool_data(
                        market,
                        self.client,
                        options=self.config.panel,
                        start=start,
                        end=end,
                    )
                )
            except SourceError as exc:
                if not skip_failures:
                    raise
                _LOG.warning("skipping %s: %s", market.key, exc)
                pools.append(_failed_pool(market, exc, self.config))
        return PoolPanel(pools, self.config)

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self.client.close()

    def __enter__(self) -> Universe:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()


def _failed_pool(market: Any, exc: Exception, config: UniverseConfig) -> PoolData:
    """Build an empty :class:`PoolData` recording why a market could not be loaded."""
    from .metrics.quality import QualityReport
    from .pooldata import _empty_frame

    frame = _empty_frame()
    report = QualityReport(
        key=market.key,
        n_obs=0,
        n_days=0,
        coverage=float("nan"),
        first_obs=None,
        last_obs=None,
        stale_days=0,
        notes=(f"source fetch failed: {type(exc).__name__}: {exc}",),
    )
    return PoolData(
        market=market,
        frame=frame,
        quality=report,
        options=config.panel,
        notes=(f"source fetch failed: {type(exc).__name__}: {exc}",),
    )
