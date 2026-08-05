"""Capture and trim real DefiLlama responses into ``tests/fixtures/``.

Run this to refresh the frozen fixtures the offline test suite is built on::

    python scripts/capture_fixtures.py --config configs/universe.yaml --days 900

What it does
------------
For every market in the configuration it saves the *real* response from both free
endpoints, then trims each one so the fixture stays small enough to live in git
without changing its shape:

- **Yields charts** are truncated to the last ``--days`` observations. Nothing else
  is altered - the fields, their names and their units are exactly as returned.
- **Protocol documents** keep only the ``chainTvls`` sections the configured markets
  actually reference, and inside those, only each market's token in ``tokensInUsd``.
  A full ``aave-v3`` document is tens of megabytes; the trimmed one is a few hundred
  kilobytes and exercises identical parsing code.

The trimming is *structural subsetting only*: no value is rounded, rescaled,
smoothed or synthesised. A fixture is a real response with rows and keys removed, so
a test passing against a fixture is evidence about real data.

This script is the one place in the repository that talks to a network, and it is
never imported by the library or by the tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from lendstats.config import UniverseConfig  # noqa: E402
from lendstats.constants import PROTOCOL_TVL_URL, YIELDS_CHART_URL  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "tests" / "fixtures"


def capture(config_path: Path, out_dir: Path, days: int, timeout: float) -> None:
    """Fetch, trim and write every fixture the configured universe needs."""
    config = UniverseConfig.from_yaml(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = httpx.Client(timeout=timeout, headers={"User-Agent": "lendstats-fixture-capture"})

    wanted: dict[str, set[tuple[str, str]]] = {}
    for market in config.markets:
        wanted.setdefault(market.protocol_slug, set()).update(
            {
                (market.chain, market.tvl_token_symbol),
                (market.borrowed_key, market.tvl_token_symbol),
            }
        )

    with client:
        for market in config.markets:
            url = YIELDS_CHART_URL.format(pool_id=market.pool_id)
            payload = _get(client, url)
            payload["data"] = payload.get("data", [])[-days:]
            path = out_dir / f"yields_{market.key}.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            print(f"{path.name:<48} {len(payload['data'])} observations")

        for slug, sections in wanted.items():
            url = PROTOCOL_TVL_URL.format(slug=slug)
            payload = _get(client, url)
            trimmed = _trim_protocol(payload, sections, days)
            path = out_dir / f"protocol_{slug}.json"
            path.write_text(json.dumps(trimmed), encoding="utf-8")
            kept = sorted(trimmed.get("chainTvls", {}))
            print(f"{path.name:<48} sections={kept}")


def _get(client: httpx.Client, url: str) -> dict[str, Any]:
    response = client.get(url)
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, dict):
        raise TypeError(f"{url} did not return a JSON object")
    return body


def _trim_protocol(
    payload: dict[str, Any], sections: set[tuple[str, str]], days: int
) -> dict[str, Any]:
    """Keep only the referenced sections, and only the referenced tokens within them."""
    chain_tvls = payload.get("chainTvls") or {}
    keep_sections = {section for section, _ in sections}
    tokens_by_section: dict[str, set[str]] = {}
    for section, token in sections:
        tokens_by_section.setdefault(section, set()).add(token.upper())

    trimmed: dict[str, Any] = {}
    for section in keep_sections:
        body = chain_tvls.get(section)
        if not isinstance(body, dict):
            continue
        tokens = tokens_by_section.get(section, set())
        trimmed[section] = {
            "tvl": (body.get("tvl") or [])[-days:],
            "tokensInUsd": [
                {
                    "date": point["date"],
                    "tokens": {
                        symbol: value
                        for symbol, value in (point.get("tokens") or {}).items()
                        if symbol.upper() in tokens
                    },
                }
                for point in (body.get("tokensInUsd") or [])[-days:]
                if isinstance(point, dict) and "date" in point
            ],
        }
    return {
        "id": payload.get("id"),
        "name": payload.get("name"),
        "slug": payload.get("slug"),
        "category": payload.get("category"),
        "chainTvls": trimmed,
    }


def main(argv: list[str] | None = None) -> int:
    """Entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "universe.yaml"))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--days", type=int, default=900, help="observations to keep")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args(argv)
    capture(Path(args.config), Path(args.out), args.days, args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
