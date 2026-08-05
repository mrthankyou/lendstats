"""On-disk parquet cache for fetched source series.

Payloads are cached in their *tabular* form rather than as raw JSON: the yields
chart becomes a wide daily frame, the protocol TVL document becomes a long frame of
``(series, date, value)``. Parquet keeps both compact and typed, and makes the cache
directly inspectable with any dataframe tool if you need to audit what a run saw.

Each entry is two files under ``<root>/<namespace>/``:

``<digest>.parquet``
    The data.
``<digest>.json``
    Provenance: source URL, ``fetched_at`` (UTC, ISO-8601), row count, and the cache
    schema version. The digest is a SHA-256 of the source URL, so an entry is
    self-describing and collisions are not a practical concern.

Notes
-----
The cache is *append-only in spirit*: entries are replaced wholesale on refetch and
never mutated in place, so a partially written entry can never be read as complete
(the parquet is written to a temporary path and atomically renamed).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .config import CacheConfig
from .errors import CacheMissError

__all__ = ["CacheEntry", "ParquetCache"]

_LOG = logging.getLogger(__name__)

#: Bumped whenever the cached tabular layout changes; older entries are ignored.
CACHE_SCHEMA_VERSION = 1


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


@dataclass(frozen=True, slots=True)
class CacheEntry:
    """A cached payload plus its provenance.

    Attributes
    ----------
    frame
        The cached table.
    url
        The source URL this table was derived from.
    fetched_at
        UTC timestamp at which the network response was received (not the time the
        cache was read).
    """

    frame: pd.DataFrame
    url: str
    fetched_at: dt.datetime

    def age_hours(self, *, now: dt.datetime | None = None) -> float:
        """Age of the entry in hours."""
        reference = now or _utcnow()
        return (reference - self.fetched_at).total_seconds() / 3600.0


class ParquetCache:
    """A namespaced parquet cache keyed by source URL.

    Parameters
    ----------
    config
        Cache behaviour. When ``config.enabled`` is ``False`` every read misses and
        every write is a no-op, which makes ``lendstats`` usable in environments
        with no writable filesystem.

    Examples
    --------
    >>> cache = ParquetCache(CacheConfig(directory=Path("/tmp/lendstats-doctest")))
    >>> cache.put("yields", "https://example/x", pd.DataFrame({"a": [1]}))
    >>> cache.get("yields", "https://example/x").frame.shape
    (1, 1)
    """

    def __init__(self, config: CacheConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------ paths

    @staticmethod
    def _digest(url: str) -> str:
        return hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]

    def _paths(self, namespace: str, url: str) -> tuple[Path, Path]:
        root = self.config.directory / namespace
        digest = self._digest(url)
        return root / f"{digest}.parquet", root / f"{digest}.json"

    # ------------------------------------------------------------------ read

    def get(self, namespace: str, url: str) -> CacheEntry | None:
        """Return the cached entry for ``url``, or ``None`` on any kind of miss.

        A miss includes: caching disabled, files absent, metadata unreadable,
        schema version mismatch, and TTL expiry. Corrupt entries are treated as
        misses rather than raising, so a truncated file cannot wedge a run.
        """
        if not self.config.enabled:
            return None
        data_path, meta_path = self._paths(namespace, url)
        if not (data_path.exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("schema_version", -1)) != CACHE_SCHEMA_VERSION:
                return None
            fetched_at = dt.datetime.fromisoformat(str(meta["fetched_at"]))
            frame = pd.read_parquet(data_path)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            _LOG.warning("ignoring unreadable cache entry %s: %s", data_path, exc)
            return None
        entry = CacheEntry(frame=frame, url=str(meta.get("url", url)), fetched_at=fetched_at)
        ttl = self.config.ttl_hours
        if ttl is not None and entry.age_hours() > ttl:
            _LOG.debug("cache entry for %s expired (%.1fh > %.1fh)", url, entry.age_hours(), ttl)
            return None
        return entry

    def require(self, namespace: str, url: str) -> CacheEntry:
        """Return the cached entry for ``url`` or raise.

        Raises
        ------
        CacheMissError
            If the entry is absent or expired. Used by offline mode, where a miss is
            fatal rather than a cue to open a socket.
        """
        entry = self.get(namespace, url)
        if entry is None:
            raise CacheMissError(
                "offline mode is enabled and this payload is not cached; "
                "run once with cache.offline=false to warm the cache",
                url=url,
            )
        return entry

    # ------------------------------------------------------------------ write

    def put(
        self,
        namespace: str,
        url: str,
        frame: pd.DataFrame,
        *,
        fetched_at: dt.datetime | None = None,
    ) -> None:
        """Write ``frame`` to the cache under ``url``.

        The parquet file is written to a sibling temporary path and atomically
        renamed, so a reader can never observe a half-written entry. Failures to
        write are logged and swallowed: an unwritable cache degrades performance,
        it does not break correctness.
        """
        if not self.config.enabled:
            return
        data_path, meta_path = self._paths(namespace, url)
        stamp = fetched_at or _utcnow()
        try:
            data_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = data_path.with_suffix(f".tmp{os.getpid()}")
            frame.to_parquet(tmp, index=True)
            os.replace(tmp, data_path)
            meta_path.write_text(
                json.dumps(
                    {
                        "schema_version": CACHE_SCHEMA_VERSION,
                        "url": url,
                        "fetched_at": stamp.isoformat(),
                        "rows": len(frame),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except (OSError, ValueError) as exc:  # pragma: no cover - filesystem dependent
            _LOG.warning("could not write cache entry for %s: %s", url, exc)

    def entries(self, namespace: str | None = None) -> list[Path]:
        """Paths of cached payloads under ``namespace`` (or the whole root).

        Only parquet files that have a matching metadata sidecar are returned. A
        stray parquet the cache did not write is not a cache entry, and neither
        :meth:`entries` nor :meth:`clear` will touch it — the cache directory is
        configurable, and deleting a user's unrelated files because they pointed it
        somewhere shared would be unforgivable.
        """
        root = self.config.directory if namespace is None else self.config.directory / namespace
        if not root.exists():
            return []
        return [p for p in sorted(root.rglob("*.parquet")) if p.with_suffix(".json").exists()]

    def clear(self, namespace: str | None = None) -> int:
        """Delete cached entries and return the number of payloads removed.

        Parameters
        ----------
        namespace
            Clear only this namespace. ``None`` clears everything under the root.

        Returns
        -------
        int
            Number of payloads removed. Files without a metadata sidecar are left
            alone; see :meth:`entries`.
        """
        removed = 0
        for path in self.entries(namespace):
            path.unlink(missing_ok=True)
            path.with_suffix(".json").unlink(missing_ok=True)
            removed += 1
        return removed
