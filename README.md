# lendstats

Descriptive statistics for stablecoin lending markets, built on DefiLlama's **free**
public API.

`lendstats` takes two free DefiLlama endpoints and produces statistically correct,
clearly caveated risk statistics for lending pools — with the rate-versus-price
distinction handled properly and data-quality provenance attached to every number.

---

## What this is

A **measurement tool**. It computes and reports statistics, states its assumptions,
and quantifies its own approximations.

- Realised yield derived from a synthetic NAV index, not from averaging quoted APYs
- Rate volatility and return volatility reported side by side, because they measure
  different things and only one of them is small
- Yield drawdown defined on trailing realised yield, because NAV drawdown is
  structurally zero for a lending index and therefore meaningless
- Emission decay with a reliability flag, so a spurious half-life is suppressed
  rather than printed
- Utilisation reconstructed from free-tier data, with an explicit granularity flag on
  every number derived from it
- A `QualityReport` per pool: coverage, gaps, staleness, and outlier flags — and
  headline metrics reported both with and without suspected artifacts

## What this is not

Explicit non-goals. None of these are planned:

- Portfolio optimisation, allocation, or rebalancing
- Backtesting or strategy simulation
- Capacity or rate-impact modelling
- Price feeds, oracles, or any non-USD denomination
- On-chain RPC calls, contract reads, or `web3.py`
- Non-stablecoin, LP, staking, or perpetual pool types
- Any paid DefiLlama endpoint
- Composite "risk scores" that collapse several metrics into one opaque number —
  components are reported; aggregation is yours
- Buy / sell / allocate recommendations of any kind

---

## Install

```bash
pip install lendstats            # or: uv pip install lendstats
pip install lendstats[viz]       # optional plotting helpers
```

Python 3.11+. Core dependencies: `pandas`, `numpy`, `scipy`, `pydantic`, `httpx`,
`tenacity`, `pyarrow`, `pyyaml`.

---

## 60-second example

```python
from lendstats import Universe

u = Universe.from_config("configs/universe.yaml")
panel = u.load(start="2023-01-01")

# One row per pool, metrics as columns, quality and granularity attached.
summary = panel.describe(families=["yield", "stability", "liquidity"])
print(summary[["realized_yield_30d", "rate_vol_bps_per_day", "granularity"]])

pool = panel["aave-v3-usdc-ethereum"]
pool.yield_.realized(window=30)  # realised, annualised, from the NAV index
pool.stability.half_life()  # does today's APY predict next month's?
pool.utilization.time_above(0.95)  # withdrawal-risk persistence
pool.quality.report()  # read this before trusting the rest

panel.cross.correlation(field="apy_base", method="spearman")
panel.stress.compare("usdc_depeg_2023_03")
```

Every metric is also a plain function on a `pd.Series`:

```python
from lendstats.metrics.stability import apy_half_life, yield_drawdown
from lendstats.metrics.composition import emission_half_life

hl = apy_half_life(apy_series)
```

Command line:

```bash
lendstats describe --config configs/universe.yaml --start 2023-01-01 --out summary.parquet
lendstats quality  --config configs/universe.yaml
lendstats validate --config configs/universe.yaml --truth ground_truth.csv
```

---

## Limitations

Read these before quoting a number from this library.

### 1. Utilisation is protocol × chain × asset, not per pool

This is the most important limitation and it has no free-tier fix.

DefiLlama's historical supply/borrow endpoint (`chartLendBorrow`) is paid-tier and is
never called. Utilisation is instead reconstructed from the protocol TVL document:

```
supply_t      = net_tvl_t + borrowed_t
utilisation_t = borrowed_t / supply_t
```

That decomposition is per **protocol × chain × asset**.

- For **single-reserve** protocols (Aave v3, Compound v3, Fluid) one asset on one
  chain is one shared reserve, so this closely tracks the pool.
- For **isolated-market** protocols (**Morpho Blue, Euler v2**) it is an **aggregate
  across every isolated market** sharing that protocol, chain and asset. Your vault
  is one of many. A 95%-utilised vault inside a protocol averaging 60% reports 60%.

Every utilisation-derived result therefore carries `granularity`
(`"pool"` or `"protocol_chain_asset_aggregate"`) and `is_approximation` — as real
fields on result objects and real columns in `describe()`, driven by each market's
`reserve_model`. Run `lendstats validate` to measure the error against ground truth
you gather yourself.

### 2. An APY series is not a price series

Handing `apyBase` to `empyrical` or `quantstats` produces numbers that answer a
different question, not the same question scaled. `lendstats` builds a synthetic NAV
index first; see `docs/methodology.md` §1.

A consequence worth stating plainly: **do not compute a Sharpe ratio from these
numbers.** The denominator would omit smart-contract failure, bad debt, oracle error,
depeg of the underlying, and inability to withdraw at high utilisation — none of which
appear in an APY series.

### 3. Reward-inclusive yield is an upper bound

`nav_total` assumes incentive tokens are harvested continuously, sold instantly, at
zero gas, zero slippage, and no price decline between accrual and sale. Every one of
those fails in the same direction. `nav_base` is the honest index.

### 4. Gaps bias realised yield downward

Runs of missing days longer than `max_staleness_days` (default 3) are never
interpolated. Under the default `gap_policy="skip"` they contribute no accrual,
understating realised yield by roughly `r × gap_days / 365` across a gap. The gap
inventory in the quality report lets you size that bias; `gap_policy="break"` refuses
to produce a number at all.

### 5. Everything cross-sectional is scoped to your config

Ranks, spreads, dispersion and the HHI cover **the markets you configured**. Adding a
market changes them. None of it is a market-wide measurement.

### 6. Tail estimates are in-sample

VaR and CVaR are non-parametric and cannot exceed the worst day observed. A young
pool always looks safe. `n_tail` is reported so you can see how few points a 99%
figure rests on.

### 7. Sources can be offset by a day

The yields chart and the protocol document come from different DefiLlama pipelines
and are aligned on the UTC calendar day. Same-day APY/utilisation pairings may be up
to ~24h apart, which adds noise to lag-0 correlations without biasing levels.

---

## Documentation

| Document | What's in it |
|---|---|
| [`docs/methodology.md`](docs/methodology.md) | The rate-vs-price distinction, every formula, every assumption, every approximation with its expected error direction and magnitude. **Read this one.** |
| [`docs/metrics.md`](docs/metrics.md) | Reference table: metric, formula, units, window, granularity, interpretation, failure modes. |
| [`docs/api.md`](docs/api.md) | Every public function, class and method, with signature and summary. Generated by introspection, so it cannot drift. |
| [`docs/golden_derivation.md`](docs/golden_derivation.md) | Hand-derived closed forms behind the golden tests. |
| [`examples/walkthrough.ipynb`](examples/walkthrough.ipynb) | End-to-end on the configured universe, family by family. |
| [`CHANGELOG.md`](CHANGELOG.md) | What changed, and which changes are breaking. Metric names are public API. |

Every public function also carries a NumPy-style docstring stating its formula, its
assumptions and its failure modes — `help(lendstats.metrics.stability.ar1_fit)` is a
complete reference.

---

## Which EVM protocols this works on

"Applicable" has a precise, testable meaning here, so the list below was **measured,
not assumed**. A protocol qualifies only if:

1. its pools appear in `yields.llama.fi/chart/{pool_id}`; **and**
2. its document at `api.llama.fi/protocol/{slug}` exposes both `chainTvls[chain]` and
   `chainTvls[chain + "-borrowed"]`, with `tokensInUsd` carrying the stablecoin symbol.

Gate 2 is the real one — without it utilisation cannot be reconstructed at all, and
it is what separates lending protocols from the DEXes and yield aggregators that also
have stablecoin pools.

Each protocol below was then **run through `lendstats` end to end against a live
pool** and produced a usable panel. Validated **2026-08-04**, on the largest live
stablecoin pool with ≥ $1m TVL and ≥ 180 days of history.

The **`utilisation ↔ APY`** column below is a fidelity check on the reconstruction,
not a score for the protocol. It is the Pearson correlation between the pool's
reconstructed utilisation (`borrows / (net TVL + borrows)`) and its quoted base APY.
Every protocol sets the supply rate as a rising function of utilisation, so if the
reconstruction really describes the pool you configured, the two must move together.
A weak number means the series is describing *something other than that pool* — read
the [column note](#reading-the-utilisation--apy-column) under the tables.

### Single-reserve — utilisation closely tracks the pool

One shared reserve per asset per chain, so `reserve_model: single`.

| Protocol | `protocol_slug` | Validated on | utilisation ↔ APY |
|---|---|---|---|
| SparkLend | `sparklend` | Ethereum / USDS | 0.76 |
| Venus (core pool) | `venus-core-pool` | Binance / USDT | 0.70 |
| Compound v2 *(legacy)* | `compound-v2` | Ethereum / USDT | 0.65 |
| Benqi | `benqi-lending` | Avalanche / USDC | 0.58 |
| Tectonic | `tectonic` | Cronos / USDC | 0.54 |
| Compound v3 | `compound-v3` | Ethereum / USDC | 0.51 |
| Aave v3 | `aave-v3` | Ethereum / USDT | 0.51 |
| Fluid | `fluid-lending` | Ethereum / USDC | 0.44 |
| Dolomite | `dolomite` | Ethereum / USDC | 0.43 |

### Isolated-market — utilisation is a protocol-wide aggregate

Per-market vaults, so `reserve_model: isolated`, and every utilisation number is
flagged `is_approximation: true`. See [limitation 1](#1-utilisation-is-protocol--chain--asset-not-per-pool).

| Protocol | `protocol_slug` | Validated on | utilisation ↔ APY |
|---|---|---|---|
| Curve LlamaLend | `curve-llamalend` | Ethereum / crvUSD | 0.53 |
| Morpho Blue | `morpho-blue` | Base / USDC | 0.23 |
| Euler v2 | `euler-v2` | Ethereum / USDC | 0.05 |

#### Reading the utilisation ↔ APY column

A **low value is not a criticism of the protocol.** Euler v2's 0.05 does not mean
Euler is poorly run; it means `lendstats` cannot see Euler's individual vaults
through the free API, so the series it reconstructs is a protocol-wide aggregate that
barely tracks the one vault you configured. That is precisely what
`is_approximation: true` exists to tell you.

It is reported as *evidence*, not as a classifier. The two groups **overlap** — single
spans 0.43–0.76, isolated 0.05–0.53 — and Curve LlamaLend's aggregate happens to track
its pools better than Morpho's or Euler's does. So read it per protocol, alongside
`granularity` and the quality report, rather than as a threshold.

Practically: the higher the number, the more weight the utilisation family
(`time_above`, `spike_recovery`, utilisation percentiles) can carry for that protocol.
Yield, liquidity and quality metrics are unaffected either way — they come from the
per-pool yields chart and are always pool-level.

### Watch the chain spelling

The two endpoints do not always agree on chain names, and `chain` must match the
**protocol document**, not the yields API:

| Yields API says | `chainTvls` key — use this |
|---|---|
| `BSC` | `Binance` |
| `Bob` | `BOB` |

Get this wrong and utilisation is silently unavailable — though the quality report
will tell you, listing the sections it did find.

### Deliberately not listed

- **Maple** passes both gates, but its utilisation↔APY correlation is **−0.59**. It is
  fixed-rate institutional lending, so rates are set by loan terms rather than a
  utilisation curve, and the reconstruction does not describe the market. Yield
  metrics would still be meaningful; the utilisation family is not.
- **Fraxlend** loads, but its Ethereum document carries no `FRAX` token series
  (frxUSD superseded it), so utilisation is undefined until you set `token_symbol`
  correctly. Fixable, unverified here.
- **Silo, Moonwell, ZeroLend, Ionic, Notional, Abracadabra** and others expose no
  usable `-borrowed` token decomposition, so utilisation cannot be reconstructed.
  Yield, liquidity and quality metrics would still work; the utilisation family
  would not.
- Anything whose largest live stablecoin pool is under $1m or under 180 days.

This list is **what was validated, not what is possible**. Protocols come and go, and
DefiLlama adapters change. To test one yourself, add it to your config and read the
quality report — `notes` names the exact section or token it could not find:

```bash
lendstats quality --config configs/universe.yaml
```

---

## Configuration

```yaml
markets:
  - key: aave-v3-usdc-ethereum
    pool_id: "aa70268e-4b52-42bf-a116-608b370f9501"
    protocol_slug: "aave-v3"
    chain: "Ethereum"
    asset: "USDC"
    reserve_model: "single"        # "single" | "isolated" -> drives granularity

panel:
  compounding: "apy"               # DefiLlama publishes APY; switchable to "apr"
  max_staleness_days: 3

cache:
  directory: "~/.cache/lendstats"
  offline: false
```

Unknown keys, duplicate market keys, duplicate pool IDs, malformed UUIDs and
non-stablecoin assets are all hard validation errors.

---

## Data sources

Exactly two endpoints, no API key, no other provider:

- `GET https://yields.llama.fi/chart/{pool_id}` — daily `apyBase`, `apyReward`,
  `tvlUsd`
- `GET https://api.llama.fi/protocol/{slug}` — daily per-chain, per-token USD series

APY fields arrive as percent and are converted to decimal once, at ingestion. An
HTTP 402 from anywhere raises `PaidTierError` naming these two endpoints.

Responses are memoised per client and persisted to a parquet cache
(`~/.cache/lendstats` by default). With a warm cache the library works fully offline.

---

## Development

```bash
uv venv && uv pip install -e ".[dev]"
pytest                          # full suite, offline, < 60s
pytest --cov                    # coverage gate: >= 90% on metrics/
mypy --strict src
ruff check . && ruff format --check .
pre-commit install
```

Tests run against frozen JSON fixtures through an `httpx.MockTransport`; **CI never
touches the network.** Two scripts do, and only when run deliberately:

```bash
python scripts/capture_fixtures.py --days 900   # refresh tests/fixtures/ (network)
python scripts/write_golden.py                  # refresh the golden snapshot (offline)
python scripts/gen_api_docs.py                  # regenerate docs/api.md (offline)
```

## License

MIT.
