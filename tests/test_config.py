"""Configuration validation: strictness is the feature."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lendstats.config import MarketConfig, StressWindow, UniverseConfig
from lendstats.errors import ConfigError

BASE_MARKET = {
    "key": "aave-v3-usdc-ethereum",
    "pool_id": "aa70268e-4b52-42bf-a116-608b370f9501",
    "protocol_slug": "aave-v3",
    "chain": "Ethereum",
    "asset": "USDC",
    "reserve_model": "single",
}


def _config(**overrides: object) -> dict[str, object]:
    return {"markets": [dict(BASE_MARKET)], **overrides}


def test_shipped_config_validates(config: UniverseConfig) -> None:
    assert len(config.markets) >= 5
    assert config.market("aave-v3-usdc-ethereum").chain == "Ethereum"


def test_reserve_model_drives_granularity() -> None:
    single = MarketConfig(**BASE_MARKET)
    assert single.granularity == "pool"
    assert single.is_approximation is False

    isolated = MarketConfig(**{**BASE_MARKET, "reserve_model": "isolated"})
    assert isolated.granularity == "protocol_chain_asset_aggregate"
    assert isolated.is_approximation is True


def test_borrowed_key_and_token_symbol() -> None:
    market = MarketConfig(**BASE_MARKET)
    assert market.borrowed_key == "Ethereum-borrowed"
    assert market.tvl_token_symbol == "USDC"
    override = MarketConfig(**{**BASE_MARKET, "token_symbol": "waEthUSDC"})
    assert override.tvl_token_symbol == "waEthUSDC"


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ConfigError, match="extra"):
        UniverseConfig.from_dict(_config(markets=[{**BASE_MARKET, "colour": "blue"}]))


def test_malformed_uuid_is_rejected() -> None:
    with pytest.raises(ConfigError, match="not a valid DefiLlama pool UUID"):
        UniverseConfig.from_dict(_config(markets=[{**BASE_MARKET, "pool_id": "not-a-uuid"}]))


def test_duplicate_key_is_rejected() -> None:
    with pytest.raises(ConfigError, match="duplicate market key"):
        UniverseConfig.from_dict(
            _config(
                markets=[
                    dict(BASE_MARKET),
                    {**BASE_MARKET, "pool_id": "931ea9be-5f4d-428e-beaf-205fc5b4e2b5"},
                ]
            )
        )


def test_duplicate_pool_id_is_rejected() -> None:
    with pytest.raises(ConfigError, match="duplicate pool_id"):
        UniverseConfig.from_dict(
            _config(markets=[dict(BASE_MARKET), {**BASE_MARKET, "key": "other"}])
        )


def test_non_stablecoin_asset_is_rejected() -> None:
    with pytest.raises(ConfigError, match="stablecoin-only"):
        UniverseConfig.from_dict(_config(markets=[{**BASE_MARKET, "asset": "WETH"}]))


def test_empty_universe_is_rejected() -> None:
    with pytest.raises(ConfigError):
        UniverseConfig.from_dict({"markets": []})


def test_stress_window_order_is_validated() -> None:
    with pytest.raises(ValueError, match="precedes start"):
        StressWindow(key="bad", label="Bad", start="2024-02-01", end="2024-01-01")


def test_stress_window_padding_defaults_to_window_length() -> None:
    window = StressWindow(key="w", label="W", start="2024-01-01", end="2024-01-10")
    assert window.padding == 10
    padded = StressWindow(key="w", label="W", start="2024-01-01", end="2024-01-10", pad_days=30)
    assert padded.padding == 30


def test_duplicate_stress_window_key_is_rejected() -> None:
    window = {"key": "w", "label": "W", "start": "2024-01-01", "end": "2024-01-02"}
    with pytest.raises(ConfigError, match="duplicate stress window"):
        UniverseConfig.from_dict(_config(stress_windows=[window, dict(window)]))


def test_utilisation_thresholds_must_be_in_range() -> None:
    with pytest.raises(ConfigError):
        UniverseConfig.from_dict(_config(panel={"utilisation_thresholds": [1.5]}))


def test_unknown_market_lookup_lists_known_keys() -> None:
    cfg = UniverseConfig.from_dict(_config())
    with pytest.raises(ConfigError, match="configured keys"):
        cfg.market("nope")
    with pytest.raises(ConfigError, match="configured windows"):
        cfg.stress_window("nope")


def test_missing_file_raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        UniverseConfig.from_yaml(tmp_path / "absent.yaml")


def test_non_mapping_yaml_raises_config_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="top-level mapping"):
        UniverseConfig.from_yaml(path)


def test_cache_directory_is_expanded() -> None:
    cfg = UniverseConfig.from_dict(_config(cache={"directory": "~/somewhere"}))
    assert "~" not in str(cfg.cache.directory)


def test_roundtrip_through_yaml(tmp_path: Path, config: UniverseConfig) -> None:
    path = tmp_path / "universe.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")), encoding="utf-8")
    assert UniverseConfig.from_yaml(path).keys == config.keys
