"""Regenerate the golden ``describe()`` snapshot in ``tests/golden/``.

Run this **deliberately**, after inspecting the diff that made
``tests/test_golden.py::test_describe_snapshot_matches_the_golden_file`` fail::

    python scripts/write_golden.py

The snapshot is built from the frozen fixtures in ``tests/fixtures/`` - no network -
so regenerating it is reproducible and cannot silently pick up upstream data changes.
Regenerate the fixtures themselves with ``scripts/capture_fixtures.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from lendstats.client import DefiLlamaClient  # noqa: E402
from lendstats.config import CacheConfig, HttpConfig, UniverseConfig  # noqa: E402
from lendstats.universe import Universe  # noqa: E402

FIXTURES = REPO_ROOT / "tests" / "fixtures"
GOLDEN = REPO_ROOT / "tests" / "golden" / "describe_90d.json"


def _transport(config: UniverseConfig) -> httpx.MockTransport:
    payloads = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in FIXTURES.glob("*.json")}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        name: str | None = None
        if "yields.llama.fi/chart/" in url:
            pool_id = url.rsplit("/", 1)[-1]
            for market in config.markets:
                if market.pool_id == pool_id:
                    name = f"yields_{market.key}.json"
        elif "api.llama.fi/protocol/" in url:
            name = f"protocol_{url.rsplit('/', 1)[-1]}.json"
        if name is None or name not in payloads:
            return httpx.Response(404, json={})
        return httpx.Response(200, json=payloads[name])

    return httpx.MockTransport(handler)


def main() -> int:
    """Rebuild and write the snapshot."""
    from test_golden import _snapshot

    config = UniverseConfig.from_yaml(REPO_ROOT / "configs" / "universe.yaml")
    client = DefiLlamaClient(
        http=HttpConfig(min_interval_s=0.0),
        cache=CacheConfig(enabled=False),
        transport=_transport(config),
    )
    with Universe(config, client) as universe:
        panel = universe.load()
        payload: dict[str, Any] = _snapshot(panel)

    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    n_metrics = len(next(iter(payload.values()))) if payload else 0
    print(f"wrote {GOLDEN} ({len(payload)} markets x {n_metrics} columns)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
