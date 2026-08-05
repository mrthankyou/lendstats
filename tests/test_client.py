"""HTTP client: unit conversion, status mapping, retries, memoisation, offline mode."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx
import pandas as pd
import pytest

from lendstats.cache import ParquetCache
from lendstats.client import PROTOCOL_TOTAL_TOKEN, DefiLlamaClient
from lendstats.config import CacheConfig, HttpConfig, UniverseConfig
from lendstats.constants import PROTOCOL_TVL_URL, YIELDS_CHART_URL
from lendstats.errors import (
    CacheMissError,
    NotFoundError,
    PaidTierError,
    RateLimitError,
    SchemaError,
    SourceError,
)

POOL_ID = "aa70268e-4b52-42bf-a116-608b370f9501"
FAST_HTTP = HttpConfig(
    min_interval_s=0.0,
    max_attempts=3,
    backoff_initial_s=0.001,
    backoff_max_s=0.002,
    backoff_jitter_s=0.0,
)


def _client(handler, cache_dir: Path, **kwargs) -> DefiLlamaClient:
    return DefiLlamaClient(
        http=kwargs.pop("http", FAST_HTTP),
        cache=kwargs.pop("cache", CacheConfig(directory=cache_dir)),
        transport=httpx.MockTransport(handler),
    )


def _status_handler(status: int, body: object | None = None):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json=body if body is not None else {"error": "x"})

    return handler


# ----------------------------------------------------------------- parsing


def test_yields_percent_is_converted_to_decimal(tmp_path: Path) -> None:
    payload = {
        "status": "success",
        "data": [
            {
                "timestamp": "2024-01-01T23:00:00.000Z",
                "tvlUsd": 1_000_000.0,
                "apy": 5.5,
                "apyBase": 4.2,
                "apyReward": 1.3,
            }
        ],
    }
    client = _client(lambda r: httpx.Response(200, json=payload), tmp_path)
    frame = client.yield_chart(POOL_ID).frame
    assert frame.loc["2024-01-01", "apy_base"] == pytest.approx(0.042)
    assert frame.loc["2024-01-01", "apy_reward"] == pytest.approx(0.013)
    assert frame.loc["2024-01-01", "apy_total_reported"] == pytest.approx(0.055)
    assert frame.loc["2024-01-01", "available_usd"] == pytest.approx(1_000_000.0)


def test_missing_reward_becomes_zero_not_nan(tmp_path: Path) -> None:
    payload = {
        "status": "success",
        "data": [{"timestamp": "2024-01-01T00:00:00.000Z", "tvlUsd": 1.0, "apyBase": 4.0}],
    }
    client = _client(lambda r: httpx.Response(200, json=payload), tmp_path)
    assert client.yield_chart(POOL_ID).frame["apy_reward"].iloc[0] == 0.0


def test_duplicate_days_keep_the_later_observation(tmp_path: Path) -> None:
    payload = {
        "status": "success",
        "data": [
            {"timestamp": "2024-01-01T01:00:00.000Z", "tvlUsd": 1.0, "apyBase": 1.0},
            {"timestamp": "2024-01-01T23:00:00.000Z", "tvlUsd": 2.0, "apyBase": 3.0},
        ],
    }
    client = _client(lambda r: httpx.Response(200, json=payload), tmp_path)
    frame = client.yield_chart(POOL_ID).frame
    assert len(frame) == 1
    assert frame["apy_base"].iloc[0] == pytest.approx(0.03)


def test_empty_data_returns_typed_empty_frame(tmp_path: Path) -> None:
    client = _client(lambda r: httpx.Response(200, json={"data": []}), tmp_path)
    frame = client.yield_chart(POOL_ID).frame
    assert frame.empty
    assert list(frame.columns) == [
        "apy_base",
        "apy_reward",
        "apy_total_reported",
        "available_usd",
    ]


def test_protocol_document_is_flattened(tmp_path: Path) -> None:
    payload = {
        "chainTvls": {
            "Ethereum": {
                "tvl": [{"date": 1704067200, "totalLiquidityUSD": 100.0}],
                "tokensInUsd": [{"date": 1704067200, "tokens": {"USDC": 60.0, "DAI": 40.0}}],
            },
            "Ethereum-borrowed": {
                "tokensInUsd": [{"date": 1704067200, "tokens": {"USDC": 30.0}}],
            },
        }
    }
    client = _client(lambda r: httpx.Response(200, json=payload), tmp_path)
    frame = client.protocol_tvl("aave-v3").frame
    total = frame[(frame["section"] == "Ethereum") & (frame["token"] == PROTOCOL_TOTAL_TOKEN)]
    assert total["value_usd"].iloc[0] == pytest.approx(100.0)
    usdc = frame[(frame["section"] == "Ethereum") & (frame["token"] == "USDC")]
    assert usdc["value_usd"].iloc[0] == pytest.approx(60.0)
    assert set(frame["section"]) == {"Ethereum", "Ethereum-borrowed"}


def test_bad_schema_raises_schema_error(tmp_path: Path) -> None:
    client = _client(lambda r: httpx.Response(200, json={"nope": 1}), tmp_path)
    with pytest.raises(SchemaError, match="no 'data' list"):
        client.yield_chart(POOL_ID)
    with pytest.raises(SchemaError, match="chainTvls"):
        client.protocol_tvl("aave-v3")


def test_non_json_body_raises_schema_error(tmp_path: Path) -> None:
    client = _client(lambda r: httpx.Response(200, content=b"<html>"), tmp_path)
    with pytest.raises(SchemaError, match="not valid JSON"):
        client.yield_chart(POOL_ID)


# ----------------------------------------------------------------- status codes


def test_402_raises_paid_tier_error_naming_the_free_endpoints(tmp_path: Path) -> None:
    client = _client(_status_handler(402), tmp_path)
    with pytest.raises(PaidTierError) as excinfo:
        client.yield_chart(POOL_ID)
    message = str(excinfo.value)
    assert "yields.llama.fi/chart" in message
    assert "api.llama.fi/protocol" in message
    assert "chartLendBorrow" in message


def test_404_raises_not_found(tmp_path: Path) -> None:
    client = _client(_status_handler(404), tmp_path)
    with pytest.raises(NotFoundError):
        client.yield_chart(POOL_ID)


def test_429_is_retried_then_raises_rate_limit(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(429, json={})

    client = _client(handler, tmp_path)
    with pytest.raises(RateLimitError):
        client.yield_chart(POOL_ID)
    assert calls["n"] == FAST_HTTP.max_attempts


def test_5xx_is_retried_then_succeeds(tmp_path: Path) -> None:
    calls = {"n": 0}
    payload = {"data": [{"timestamp": "2024-01-01T00:00:00.000Z", "apyBase": 1.0, "tvlUsd": 1.0}]}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, json={})
        return httpx.Response(200, json=payload)

    client = _client(handler, tmp_path)
    assert len(client.yield_chart(POOL_ID).frame) == 1
    assert calls["n"] == 3


def test_other_4xx_is_not_retried(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(403, json={})

    client = _client(handler, tmp_path)
    with pytest.raises(SourceError):
        client.yield_chart(POOL_ID)
    assert calls["n"] == 1


def test_timeout_is_retried(tmp_path: Path) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        raise httpx.ReadTimeout("slow", request=request)

    client = _client(handler, tmp_path)
    with pytest.raises(SourceError):
        client.yield_chart(POOL_ID)
    assert calls["n"] == FAST_HTTP.max_attempts


# ----------------------------------------------------------------- caching


def test_second_call_is_memoised_and_third_run_is_cached(
    tmp_path: Path, config: UniverseConfig
) -> None:
    payload = {"data": [{"timestamp": "2024-01-01T00:00:00.000Z", "apyBase": 4.0, "tvlUsd": 1.0}]}
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json=payload)

    cache = CacheConfig(directory=tmp_path / "cache")
    first = _client(handler, tmp_path, cache=cache)
    assert first.yield_chart(POOL_ID).meta.source == "network"
    assert first.yield_chart(POOL_ID).meta.source == "memo"
    assert calls["n"] == 1

    second = _client(handler, tmp_path, cache=cache)
    got = second.yield_chart(POOL_ID)
    assert got.meta.source == "cache"
    assert got.meta.cache_hit is True
    assert calls["n"] == 1


def test_offline_mode_raises_on_a_cold_cache(tmp_path: Path) -> None:
    offline = CacheConfig(directory=tmp_path / "cache", offline=True)
    client = _client(_status_handler(500), tmp_path, cache=offline)
    with pytest.raises(CacheMissError, match="offline mode"):
        client.yield_chart(POOL_ID)


def test_offline_mode_works_on_a_warm_cache(tmp_path: Path) -> None:
    payload = {"data": [{"timestamp": "2024-01-01T00:00:00.000Z", "apyBase": 4.0, "tvlUsd": 1.0}]}
    cache_dir = tmp_path / "cache"
    warm = _client(
        lambda r: httpx.Response(200, json=payload),
        tmp_path,
        cache=CacheConfig(directory=cache_dir),
    )
    warm.yield_chart(POOL_ID)

    def explode(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("offline mode opened a socket")

    offline = _client(explode, tmp_path, cache=CacheConfig(directory=cache_dir, offline=True))
    assert offline.yield_chart(POOL_ID).meta.source == "cache"


def test_fetch_meta_records_provenance(tmp_path: Path) -> None:
    payload = {"data": [{"timestamp": "2024-01-01T00:00:00.000Z", "apyBase": 4.0, "tvlUsd": 1.0}]}
    client = _client(lambda r: httpx.Response(200, json=payload), tmp_path)
    meta = client.yield_chart(POOL_ID).meta
    assert meta.url == YIELDS_CHART_URL.format(pool_id=POOL_ID)
    assert meta.rows == 1
    assert meta.cache_hit is False
    assert (dt.datetime.now(dt.UTC) - meta.fetched_at).total_seconds() < 60
    assert json.loads(json.dumps(meta.to_dict()))["source"] == "network"


def test_protocol_url_is_the_documented_one(tmp_path: Path) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"chainTvls": {}})

    _client(handler, tmp_path).protocol_tvl("aave-v3")
    assert seen == [PROTOCOL_TVL_URL.format(slug="aave-v3")]


def test_cache_survives_a_corrupt_entry(tmp_path: Path) -> None:
    cache = ParquetCache(CacheConfig(directory=tmp_path / "cache"))
    cache.put("yields", "u", pd.DataFrame({"a": [1]}))
    data_path, _ = cache._paths("yields", "u")
    data_path.write_bytes(b"not parquet")
    assert cache.get("yields", "u") is None


def test_cache_clear_removes_entries(tmp_path: Path) -> None:
    cache = ParquetCache(CacheConfig(directory=tmp_path / "cache"))
    cache.put("yields", "u1", pd.DataFrame({"a": [1]}))
    cache.put("yields", "u2", pd.DataFrame({"a": [2]}))
    assert len(cache.entries()) == 2
    assert cache.clear("yields") == 2
    assert cache.get("yields", "u1") is None


def test_cache_clear_leaves_unrelated_parquet_alone(tmp_path: Path) -> None:
    """The cache directory is configurable; it must not delete files it did not write."""
    root = tmp_path / "cache"
    cache = ParquetCache(CacheConfig(directory=root))
    cache.put("yields", "u1", pd.DataFrame({"a": [1]}))
    stray = root / "my_analysis.parquet"
    pd.DataFrame({"b": [1]}).to_parquet(stray)

    assert cache.clear() == 1
    assert stray.exists()


def test_cache_ttl_expires(tmp_path: Path) -> None:
    cache = ParquetCache(CacheConfig(directory=tmp_path / "cache", ttl_hours=1.0))
    stale = dt.datetime.now(dt.UTC) - dt.timedelta(hours=5)
    cache.put("yields", "u", pd.DataFrame({"a": [1]}), fetched_at=stale)
    assert cache.get("yields", "u") is None


def test_disabled_cache_is_a_no_op(tmp_path: Path) -> None:
    cache = ParquetCache(CacheConfig(directory=tmp_path / "cache", enabled=False))
    cache.put("yields", "u", pd.DataFrame({"a": [1]}))
    assert cache.get("yields", "u") is None
    assert cache.clear() == 0
