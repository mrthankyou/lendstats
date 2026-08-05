"""HTTP client for the two free DefiLlama endpoints.

Exactly two endpoints are reachable from this module, by design:

``GET https://yields.llama.fi/chart/{pool_id}``
    Daily ``apyBase`` / ``apyReward`` / ``tvlUsd`` for one pool.
``GET https://api.llama.fi/protocol/{slug}``
    Daily per-chain, per-token USD series for one protocol, from which supply and
    borrows (and hence utilisation) are reconstructed.

There is no third endpoint and no second provider. In particular
``/chartLendBorrow`` — the natural source for historical supply/borrow — is
paid-tier and is never called; a ``402`` from anywhere raises
:class:`~lendstats.errors.PaidTierError` pointing back at the two URLs above.

Unit conversion happens here, once, at ingestion: DefiLlama publishes APY fields as
**percent** (``4.2`` means 4.2%), and everything downstream of this module works in
**decimal** (``0.042``). Nothing else in the library divides by 100.
"""

from __future__ import annotations

import datetime as dt
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd
from tenacity import RetryCallState, Retrying, stop_after_attempt, wait_exponential_jitter

from .cache import ParquetCache
from .config import CacheConfig, HttpConfig
from .constants import PROTOCOL_TVL_URL, YIELDS_CHART_URL
from .errors import (
    NotFoundError,
    PaidTierError,
    RateLimitError,
    SchemaError,
    SourceError,
)

__all__ = ["PROTOCOL_TOTAL_TOKEN", "DefiLlamaClient", "FetchMeta", "Fetched"]

_LOG = logging.getLogger(__name__)

#: Sentinel token name used for a section's aggregate (non-token-decomposed) series.
PROTOCOL_TOTAL_TOKEN = "__total__"

_NS_YIELDS = "yields"
_NS_PROTOCOL = "protocol"

FetchSource = Literal["network", "cache", "memo"]


@dataclass(frozen=True, slots=True)
class FetchMeta:
    """Provenance of a single fetch.

    Attributes
    ----------
    url
        The source URL.
    fetched_at
        UTC time the underlying network response was received. For a cache hit this
        is the *original* fetch time, not the time of the cache read - that is the
        point of recording it.
    source
        ``"network"``, ``"cache"`` (read from parquet) or ``"memo"`` (already held
        in this client instance).
    rows
        Number of rows in the returned frame.
    """

    url: str
    fetched_at: dt.datetime
    source: FetchSource
    rows: int

    @property
    def cache_hit(self) -> bool:
        """Whether this fetch avoided the network."""
        return self.source != "network"

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the provenance."""
        return {
            "url": self.url,
            "fetched_at": self.fetched_at.isoformat(),
            "source": self.source,
            "cache_hit": self.cache_hit,
            "rows": self.rows,
        }


@dataclass(frozen=True, slots=True)
class Fetched:
    """A fetched table plus its :class:`FetchMeta`."""

    frame: pd.DataFrame
    meta: FetchMeta


class _RetryableStatusError(Exception):
    """Internal marker: a response whose status code is worth retrying."""

    def __init__(self, status: int, url: str) -> None:
        self.status = status
        self.url = url
        super().__init__(f"retryable HTTP {status} from {url}")


@dataclass
class DefiLlamaClient:
    """Fetches and normalises the two free DefiLlama series.

    Parameters
    ----------
    http
        Transport behaviour: timeouts, retry budget, backoff, client-side pacing.
    cache
        Parquet cache behaviour, including ``offline`` mode.
    transport
        Optional ``httpx`` transport. Tests inject ``httpx.MockTransport`` here to
        run the entire library with no network. Production code leaves it ``None``.

    Notes
    -----
    Responses are memoised per client instance *and* persisted to parquet, so a
    universe with several markets on the same protocol issues one protocol request,
    not one per market. A second run with a warm cache issues none.

    Examples
    --------
    >>> client = DefiLlamaClient()                                  # doctest: +SKIP
    >>> got = client.yield_chart("aa70268e-4b52-42bf-a116-608b370f9501")  # doctest: +SKIP
    >>> got.frame.columns.tolist()                                  # doctest: +SKIP
    ['apy_base', 'apy_reward', 'apy_total_reported', 'available_usd']
    """

    http: HttpConfig = field(default_factory=HttpConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)
    transport: httpx.BaseTransport | None = None

    _memo: dict[str, Fetched] = field(default_factory=dict, init=False, repr=False)
    _client: httpx.Client | None = field(default=None, init=False, repr=False)
    _store: ParquetCache = field(init=False, repr=False)
    _last_request_at: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self._store = ParquetCache(self.cache)

    # ------------------------------------------------------------------ public

    def yield_chart(self, pool_id: str) -> Fetched:
        """Fetch the daily yields chart for one pool.

        Parameters
        ----------
        pool_id
            DefiLlama pool UUID.

        Returns
        -------
        Fetched
            ``frame`` is indexed by ``date`` (tz-naive, normalised to midnight UTC,
            unique and sorted) with float columns:

            ``apy_base``
                Base supply APY as a **decimal** (0.042 == 4.2%).
            ``apy_reward``
                Incentive APY as a decimal. Missing rewards become ``0.0``, because
                DefiLlama omits the field when a pool has no incentive programme -
                which is information, not absence of information.
            ``apy_total_reported``
                The upstream ``apy`` field, decimal. Kept for cross-checking; the
                library computes its own total as ``apy_base + apy_reward``.
            ``available_usd``
                ``tvlUsd``. For a lending pool this is *net* TVL, i.e. withdrawable
                liquidity, which is why it is not called ``tvl``.

        Raises
        ------
        PaidTierError, NotFoundError, RateLimitError, SchemaError, CacheMissError
            See :mod:`lendstats.errors`.
        """
        url = YIELDS_CHART_URL.format(pool_id=pool_id)
        return self._fetch(url, _NS_YIELDS, self._parse_yield_chart)

    def protocol_tvl(self, slug: str) -> Fetched:
        """Fetch the daily TVL decomposition for one protocol.

        Parameters
        ----------
        slug
            DefiLlama protocol slug.

        Returns
        -------
        Fetched
            ``frame`` is a long table with columns ``section``, ``token``, ``date``,
            ``value_usd``:

            ``section``
                A key of ``chainTvls``: either a chain (``"Ethereum"``, net TVL) or
                a chain-qualified category (``"Ethereum-borrowed"``).
            ``token``
                Token symbol from ``tokensInUsd``, or ``"__total__"`` for the
                section aggregate from ``tvl``.
            ``value_usd``
                USD value on that date.

        Notes
        -----
        The whole document is flattened and cached once per slug, so several markets
        on the same protocol share one request. Filtering to a chain/asset happens
        downstream in :mod:`lendstats.panel`.
        """
        url = PROTOCOL_TVL_URL.format(slug=slug)
        return self._fetch(url, _NS_PROTOCOL, self._parse_protocol_tvl)

    def close(self) -> None:
        """Close the underlying HTTP connection pool, if one was opened."""
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> DefiLlamaClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    # ------------------------------------------------------------------ core

    def _fetch(
        self,
        url: str,
        namespace: str,
        parser: _Parser,
    ) -> Fetched:
        memo = self._memo.get(url)
        if memo is not None:
            return Fetched(memo.frame, _with_source(memo.meta, "memo"))

        entry = self._store.get(namespace, url)
        if entry is not None:
            fetched = Fetched(
                entry.frame,
                FetchMeta(url, entry.fetched_at, "cache", len(entry.frame)),
            )
            self._memo[url] = fetched
            return fetched

        if self.cache.offline:
            self._store.require(namespace, url)  # always raises CacheMissError

        payload = self._request_json(url)
        frame = parser(payload, url)
        stamp = dt.datetime.now(dt.UTC)
        self._store.put(namespace, url, frame, fetched_at=stamp)
        fetched = Fetched(frame, FetchMeta(url, stamp, "network", len(frame)))
        self._memo[url] = fetched
        return fetched

    def _ensure_client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(
                timeout=self.http.timeout_s,
                headers={"User-Agent": self.http.user_agent, "Accept": "application/json"},
                transport=self.transport,
                follow_redirects=True,
            )
        return self._client

    def _pace(self) -> None:
        """Sleep just enough to honour ``http.min_interval_s`` between requests."""
        if self.http.min_interval_s <= 0:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.http.min_interval_s - elapsed
        if remaining > 0 and self._last_request_at > 0:
            time.sleep(remaining)

    def _request_json(self, url: str) -> Any:
        """Issue a GET with bounded exponential backoff and map status codes to errors.

        Only ``429`` and ``5xx`` are retried. Every other ``4xx`` fails on the first
        attempt: retrying a ``404`` cannot help, and retrying a ``402`` would be
        wrong on principle.
        """
        client = self._ensure_client()
        last_status: int | None = None

        def _log_retry(state: RetryCallState) -> None:
            _LOG.warning(
                "retrying %s after attempt %d (status=%s)", url, state.attempt_number, last_status
            )

        try:
            for attempt in Retrying(
                stop=stop_after_attempt(self.http.max_attempts),
                wait=wait_exponential_jitter(
                    initial=self.http.backoff_initial_s,
                    max=self.http.backoff_max_s,
                    jitter=self.http.backoff_jitter_s,
                ),
                retry=_retry_on_status,
                reraise=True,
                before_sleep=_log_retry,
            ):
                with attempt:
                    self._pace()
                    self._last_request_at = time.monotonic()
                    try:
                        response = client.get(url)
                    except httpx.TimeoutException as exc:
                        raise _RetryableStatusError(599, url) from exc
                    except httpx.HTTPError as exc:
                        raise SourceError(f"transport error: {exc}", url=url) from exc
                    last_status = response.status_code
                    self._raise_for_status(response, url)
                    return _decode_json(response, url)
        except _RetryableStatusError as exc:
            if exc.status == 429:
                raise RateLimitError(
                    f"rate limited by DefiLlama after {self.http.max_attempts} attempts; "
                    "increase http.max_attempts or http.min_interval_s",
                    url=url,
                ) from exc
            raise SourceError(
                f"upstream failure (HTTP {exc.status}) after {self.http.max_attempts} attempts",
                url=url,
            ) from exc
        raise SourceError("request produced no response", url=url)  # pragma: no cover

    @staticmethod
    def _raise_for_status(response: httpx.Response, url: str) -> None:
        status = response.status_code
        if status < 400:
            return
        if status == 402:
            raise PaidTierError(url=url)
        if status == 404:
            raise NotFoundError(
                "no such pool id or protocol slug; check the UUID/slug in your universe config",
                url=url,
            )
        if status == 429 or status >= 500:
            raise _RetryableStatusError(status, url)
        raise SourceError(f"unexpected HTTP {status}", url=url)

    # ------------------------------------------------------------------ parsers

    @staticmethod
    def _parse_yield_chart(payload: Any, url: str) -> pd.DataFrame:
        """Normalise a yields chart document into a daily frame. See :meth:`yield_chart`."""
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise SchemaError(
                "yields chart response has no 'data' list; expected "
                "{'status': ..., 'data': [{'timestamp', 'tvlUsd', 'apyBase', ...}]}",
                url=url,
            )
        rows = payload["data"]
        if not rows:
            return _empty_yield_frame()

        frame = pd.DataFrame(rows)
        if "timestamp" not in frame.columns:
            raise SchemaError("yields chart rows have no 'timestamp' field", url=url)

        dates = pd.to_datetime(frame["timestamp"], utc=True, format="mixed", errors="coerce")
        out = pd.DataFrame(
            {
                "date": dates.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize(),
                "apy_base": _percent_to_decimal(_column(frame, "apyBase")),
                "apy_reward": _percent_to_decimal(_column(frame, "apyReward")).fillna(0.0),
                "apy_total_reported": _percent_to_decimal(_column(frame, "apy")),
                "available_usd": _to_float(_column(frame, "tvlUsd")),
            }
        )
        out = out.dropna(subset=["date"])
        # DefiLlama occasionally emits two observations for one UTC day; the later
        # one supersedes. Sorting first makes "last" deterministic.
        out = out.sort_values("date").drop_duplicates(subset="date", keep="last")
        return out.set_index("date").sort_index()

    @staticmethod
    def _parse_protocol_tvl(payload: Any, url: str) -> pd.DataFrame:
        """Flatten a protocol document into a long frame. See :meth:`protocol_tvl`."""
        if not isinstance(payload, dict):
            raise SchemaError("protocol response is not a JSON object", url=url)
        chain_tvls = payload.get("chainTvls")
        if not isinstance(chain_tvls, dict):
            raise SchemaError(
                "protocol response has no 'chainTvls' mapping; this endpoint is "
                "expected to expose per-chain series keyed by chain name",
                url=url,
            )

        records: list[dict[str, Any]] = []
        for section, body in chain_tvls.items():
            if not isinstance(body, dict):
                continue
            for point in body.get("tvl") or []:
                stamp, value = _point(point, "totalLiquidityUSD")
                if stamp is not None:
                    records.append(
                        {
                            "section": str(section),
                            "token": PROTOCOL_TOTAL_TOKEN,
                            "date": stamp,
                            "value_usd": value,
                        }
                    )
            for point in body.get("tokensInUsd") or []:
                if not isinstance(point, dict):
                    continue
                stamp = _to_date(point.get("date"))
                tokens = point.get("tokens")
                if stamp is None or not isinstance(tokens, dict):
                    continue
                for symbol, value in tokens.items():
                    records.append(
                        {
                            "section": str(section),
                            "token": str(symbol),
                            "date": stamp,
                            "value_usd": _coerce_float(value),
                        }
                    )

        if not records:
            return pd.DataFrame(
                {
                    "section": pd.Series(dtype="object"),
                    "token": pd.Series(dtype="object"),
                    "date": pd.Series(dtype="datetime64[ns]"),
                    "value_usd": pd.Series(dtype="float64"),
                }
            )
        out = pd.DataFrame.from_records(records)
        out = out.sort_values(["section", "token", "date"])
        out = out.drop_duplicates(subset=["section", "token", "date"], keep="last")
        return out.reset_index(drop=True)


# --------------------------------------------------------------------- helpers

_Parser = Any  # Callable[[Any, str], pd.DataFrame]; kept loose to avoid a Protocol here.


def _retry_on_status(state: RetryCallState) -> bool:
    outcome = state.outcome
    return outcome is not None and isinstance(outcome.exception(), _RetryableStatusError)


def _with_source(meta: FetchMeta, source: FetchSource) -> FetchMeta:
    return FetchMeta(url=meta.url, fetched_at=meta.fetched_at, source=source, rows=meta.rows)


def _decode_json(response: httpx.Response, url: str) -> Any:
    try:
        return response.json()
    except ValueError as exc:
        raise SchemaError(f"response body is not valid JSON: {exc}", url=url) from exc


def _column(frame: pd.DataFrame, name: str) -> pd.Series[Any]:
    """Return ``frame[name]`` or an aligned all-``NaN`` column when it is absent.

    DefiLlama omits fields entirely for pools that never had them (``apyReward`` on
    a pool with no incentive programme), so a missing column is normal input, not an
    error.
    """
    if name in frame.columns:
        return frame[name]
    return pd.Series(np.nan, index=frame.index, dtype="float64")


def _percent_to_decimal(series: pd.Series[Any] | None) -> pd.Series[float]:
    """Convert a percent-quoted APY column to decimal, tolerating a missing column."""
    return _to_float(series) / 100.0


def _to_float(series: pd.Series[Any] | None) -> pd.Series[float]:
    if series is None:
        return pd.Series(dtype="float64")
    return pd.to_numeric(series, errors="coerce").astype("float64")


def _coerce_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _to_date(value: Any) -> pd.Timestamp | None:
    """Interpret a DefiLlama ``date`` field (unix seconds) as a normalised UTC day."""
    try:
        stamp = pd.to_datetime(int(value), unit="s", utc=True)
    except (TypeError, ValueError, OverflowError):
        return None
    return stamp.tz_convert("UTC").tz_localize(None).normalize()


def _point(point: Any, value_key: str) -> tuple[pd.Timestamp | None, float]:
    if not isinstance(point, dict):
        return None, float("nan")
    return _to_date(point.get("date")), _coerce_float(point.get(value_key))


def empty_yield_frame() -> pd.DataFrame:
    """Return the canonical empty yields frame (correct columns, zero rows)."""
    return _empty_yield_frame()


def _empty_yield_frame() -> pd.DataFrame:
    index = pd.DatetimeIndex([], name="date")
    return pd.DataFrame(
        {
            "apy_base": pd.Series(dtype="float64"),
            "apy_reward": pd.Series(dtype="float64"),
            "apy_total_reported": pd.Series(dtype="float64"),
            "available_usd": pd.Series(dtype="float64"),
        },
        index=index,
    )
