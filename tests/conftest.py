"""Shared fixtures. The whole suite runs offline against frozen JSON responses.

``mock_transport`` serves ``tests/fixtures/*.json`` through an ``httpx.MockTransport``,
so every code path from URL construction to parsing is exercised without a socket. A
request for a URL with no fixture returns 404, which is how "did you call something
you should not have" is caught.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import pytest

from lendstats.client import DefiLlamaClient
from lendstats.config import CacheConfig, HttpConfig, MarketConfig, PanelOptions, UniverseConfig
from lendstats.universe import Universe

FIXTURES = Path(__file__).parent / "fixtures"
CONFIG_PATH = Path(__file__).parents[1] / "configs" / "universe.yaml"

#: Markets that have both a yields fixture and a protocol fixture with enough
#: history for the two-year integration assertions.
LONG_HISTORY_KEYS = (
    "aave-v3-usdc-ethereum",
    "aave-v3-usdc-arbitrum",
    "aave-v3-usdc-base",
    "compound-v3-usdc-ethereum",
    "fluid-usdc-ethereum",
)


def _fixture_for(url: str, config: UniverseConfig) -> Path | None:
    if "yields.llama.fi/chart/" in url:
        pool_id = url.rsplit("/", 1)[-1]
        for market in config.markets:
            if market.pool_id == pool_id:
                return FIXTURES / f"yields_{market.key}.json"
        return None
    if "api.llama.fi/protocol/" in url:
        return FIXTURES / f"protocol_{url.rsplit('/', 1)[-1]}.json"
    return None


@pytest.fixture(scope="session")
def config() -> UniverseConfig:
    """The shipped universe configuration."""
    return UniverseConfig.from_yaml(CONFIG_PATH)


@pytest.fixture(scope="session")
def _fixture_payloads(config: UniverseConfig) -> dict[str, Any]:
    """Decode every fixture once; the protocol documents are large."""
    payloads: dict[str, Any] = {}
    for path in sorted(FIXTURES.glob("*.json")):
        payloads[path.name] = json.loads(path.read_text(encoding="utf-8"))
    return payloads


@pytest.fixture
def mock_transport(
    config: UniverseConfig, _fixture_payloads: dict[str, Any]
) -> httpx.MockTransport:
    """An ``httpx`` transport serving the frozen fixtures."""

    def handler(request: httpx.Request) -> httpx.Response:
        path = _fixture_for(str(request.url), config)
        if path is None or path.name not in _fixture_payloads:
            return httpx.Response(404, json={"error": "no fixture"})
        return httpx.Response(200, json=_fixture_payloads[path.name])

    return httpx.MockTransport(handler)


@pytest.fixture
def cache_config(tmp_path: Path) -> CacheConfig:
    """A cache rooted in the test's temporary directory."""
    return CacheConfig(directory=tmp_path / "cache")


@pytest.fixture
def client(mock_transport: httpx.MockTransport, cache_config: CacheConfig) -> DefiLlamaClient:
    """A client wired to the fixtures with no client-side pacing."""
    return DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0, max_attempts=2, backoff_initial_s=0.001),
        cache=cache_config,
        transport=mock_transport,
    )


@pytest.fixture
def universe(config: UniverseConfig, client: DefiLlamaClient) -> Universe:
    """A universe wired to the fixtures."""
    return Universe(config, client)


@pytest.fixture
def panel(universe: Universe):
    """The full fixture universe loaded over its natural window."""
    return universe.load()


@pytest.fixture
def long_panel(universe: Universe):
    """Only the markets with at least two years of history."""
    return universe.load(keys=list(LONG_HISTORY_KEYS))


# ------------------------------------------------------------------ synthetic data


@pytest.fixture
def flat_apy() -> pd.Series[float]:
    """400 days of a constant 5% APY."""
    index = pd.date_range("2023-01-01", periods=400, freq="D", name="date")
    return pd.Series(0.05, index=index, name="apy_base")


@pytest.fixture
def ou_apy() -> pd.Series[float]:
    """A mean-reverting APY series with a known half-life of ~23 days (phi = 0.97)."""
    rng = np.random.default_rng(20240101)
    n = 1200
    values = np.empty(n)
    values[0] = 0.05
    for i in range(1, n):
        values[i] = 0.05 + 0.97 * (values[i - 1] - 0.05) + rng.normal(0.0, 0.0015)
    index = pd.date_range("2022-01-01", periods=n, freq="D", name="date")
    return pd.Series(values, index=index, name="apy_base")


@pytest.fixture
def market_single() -> MarketConfig:
    """A single-reserve market config."""
    return MarketConfig(
        key="demo-single",
        pool_id="aa70268e-4b52-42bf-a116-608b370f9501",
        protocol_slug="aave-v3",
        chain="Ethereum",
        asset="USDC",
        reserve_model="single",
    )


@pytest.fixture
def market_isolated() -> MarketConfig:
    """An isolated-market config; utilisation metrics must be flagged approximate."""
    return MarketConfig(
        key="demo-isolated",
        pool_id="931ea9be-5f4d-428e-beaf-205fc5b4e2b5",
        protocol_slug="morpho-blue",
        chain="Ethereum",
        asset="USDC",
        reserve_model="isolated",
    )


@pytest.fixture
def panel_options() -> PanelOptions:
    """Default panel options."""
    return PanelOptions()
