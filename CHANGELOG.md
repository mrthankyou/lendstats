# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Metric *names* are part of the public API: renaming or redefining one is a breaking
change and will bump the major (or, pre-1.0, the minor) version.

## [Unreleased]

### Added

- **`tail.top_k_concentration`** and **`tail.top_k_table`** — what share of a total
  came from its largest `k` contributions, against the `k / n` share equal days would
  hold. Returns a `TopKConcentration` whose `ratio` is the headline. Requires
  non-negative contributions and returns `NaN` otherwise, because a share of a total
  is undefined once the parts can cancel. Reachable as `pool.tail.concentration(k=10)`
  and `pool.tail.concentration_table()`, computed on daily NAV log growth.
- **`tail.extreme_influence`** — recomputes a statistic with the `k` most extreme
  observations deleted, reporting `relative = (reduced - full) / abs(full)`. A
  tail-restricted jackknife: it answers "how much of this number is one day?".
  Accepts `"mean"`, `"std"`, `"sum"` or any callable, and selects by `"abs"`, `"max"`
  or `"min"`. Reachable as `pool.tail.extreme_influence(...)` over `apy_change`,
  `log_return` or `tvl_change`.
- **Three new `describe()` columns** in the `tail` family: `growth_top10_share`,
  `growth_top10_ratio`, and `rate_vol_worst_day_influence`.
- **`metrics/descriptive.py`** — plain moments and quantiles for any series:
  `mean`, `variance`, `standard_deviation`, `standard_error`, and `describe_series`
  returning a `DescriptiveStats` with quantiles, IQR, skewness and excess kurtosis.
- **Sample versus population.** Every dispersion statistic now takes `ddof`
  (`1` sample, default; `0` population) and records the value used:
  `variance`, `standard_deviation`, `standard_error`, `describe_series`,
  `rate_volatility`, `return_volatility`, `utilization_volatility`,
  `cross_sectional_dispersion` and `covariance_matrix`. Defaults are unchanged, and a
  test asserts no existing number moved.
- **`crosssection.covariance_matrix`** — pairwise-complete covariance across markets,
  with the same `differenced` and `min_overlap` guards as `correlation_matrix`.
  Reachable as `panel.cross.covariance(...)`.
- **`PoolStats.stats`** — a `StatsAccessor` exposing the above on any column, with a
  `transform` of `"level"`, `"change"` or `"log_return"` and unit labels attached.

  Portfolio variance is **not** provided: it is portfolio construction, an explicit
  non-goal. The covariance matrix is the component; `w @ cov @ w` is the caller's to
  perform, and the docstring states what such a number would and would not price.

### Fixed

- **`spike_recovery` / `time_above` merged excursions across data gaps.** Unobserved
  days are dropped before scanning for runs, so two high-utilisation episodes either
  side of a blackout sat adjacent in the compacted array and were reported as one
  continuous excursion — inventing a lock-up that never happened and under-counting
  `n_excursions` and `longest_run_days`. Runs now break on a calendar-date gap.
  `recovered` correspondingly now means *observed back below the threshold the next
  day*, so an excursion that ends only because the data stops is no longer marked
  recovered.
- **`PoolData.slice` reported coverage against the surviving rows, not the requested
  window.** A pool that listed midway through a requested window reported 100%
  coverage of the days it was present for instead of the true fraction — 100% where
  the real figure was 11%, with no warning note. This fired through
  `PoolPanel.stress.compare`, where short partly-covered periods are the norm. A
  window with no observations at all now reports `coverage = 0.0` rather than `NaN`.
- **`rolling_realized_yield` looked back by row position rather than by date.** On a
  ragged index this divided two observations months apart and annualised as if they
  were `window` days apart, returning ~44% for a series that grew 0.2%. The lookback
  is now taken by calendar date; behaviour on a contiguous daily grid (every internal
  caller) is unchanged.
- **`covariance_matrix` would have silently ignored `ddof`.** `DataFrame.cov` accepts
  a `ddof` argument but drops it whenever any value is missing, taking a pairwise path
  that always divides by `n - 1`. Differencing introduces a leading `NaN` by
  construction, so `ddof=0` would have returned the sample estimator in every real
  call. The covariance is now computed directly.
- **`describe_series` computed shape statistics from numerical dust on a constant
  series.** Standardising by a zero spread made SciPy emit a catastrophic-cancellation
  warning and return whatever floating-point noise the input carried. Skewness and
  excess kurtosis are now `NaN` for a point mass, consistent with every other
  degenerate input. (Found by the demo, on a fixed-rate vault.)
- **`worst_windows` reported a start date one day early for `mean` / `sum`.** A
  rolling window of `n` observations labelled at its right edge spans `n - 1` days,
  not `n`. `change` was already correct and is unchanged.

### Changed

- The golden regression window moved to `2026-01-01` … `2026-03-31`, where all seven
  fixture markets are 100% covered. The previous window predated three of them, so
  their rows were entirely `NaN` and guarded nothing.

## [0.2.0] — 2026-08-03

Utilisation, liquidity, tail, cross-section, the object API, the CLI, the validation
module and the documentation set. Completes the scope in the build specification.

### Added

- **Utilisation** (`metrics/utilization.py`) — reconstruction from free-tier protocol
  TVL, level percentiles, change volatility, time-above-threshold with run lengths,
  per-excursion spike recovery, and utilisation/APY correlation with an
  interpretation string. **Every result carries `granularity` and
  `is_approximation`**, driven by each market's `reserve_model`.
- **Liquidity** (`metrics/liquidity.py`) — available-liquidity distribution, position
  coverage with exceedance counts and dates, TVL drawdown and worst 1-/7-day outflows,
  and lead–lag reflexivity between capital flows and the rate.
- **Tail and stress** (`metrics/tail.py`) — non-parametric VaR/CVaR in returns
  orientation with `n_tail` reported, worst **non-overlapping** rolling windows, and
  disjoint pre/during/post stress slicing.
- **Cross-section** (`metrics/crosssection.py`) — correlation matrices on daily
  changes with a `min_overlap` floor, cross-sectional ranks, spread versus the
  universe median, dispersion with `n_markets`, and HHI concentration. All scoped to
  the configured universe and labelled as such.
- **Object API** (`panel.py`) — `PoolStats` with `yield_` / `stability` /
  `composition` / `utilization` / `liquidity` / `tail` / `quality` accessors;
  `PoolPanel` with `describe()`, `cross` and `stress`; `Universe.load()`.
- **CLI** — `lendstats describe | quality | validate | cache`, with `--offline` and
  parquet/CSV/JSON output.
- **`validate` module** — measures the utilisation reconstruction against ground truth
  you supply, reporting the error distribution split by `reserve_model`.
- **`viz` extra** — optional matplotlib helpers. Never imported by the core.
- **Documentation** — `docs/methodology.md` (formulas, assumptions, a full error
  budget), `docs/metrics.md` (per-metric reference table), `docs/api.md` (generated
  by introspection), `docs/golden_derivation.md`, and an end-to-end notebook.
- **Tests** — golden-file tests against hand-derived closed forms, a regression
  snapshot on frozen real responses, `hypothesis` property tests, and edge-case
  coverage. Whole suite runs offline.

### Changed

- `nav_index` no longer reports a NAV *level* on unobserved days under
  `gap_policy="skip"`. The index still resumes after a gap with the gap contributing a
  factor of 1.0, but the gap days themselves are `NaN` — which is what allows
  `realized_yield(basis="observed")` to annualise over observed days rather than
  calendar days.
- Degeneracy checks use a relative range test (`is_degenerate`) instead of
  `std() == 0`. A mathematically constant float series typically has a standard
  deviation of ~1e-17, not zero, which previously let regressions and correlations
  return values computed from numerical dust.
- `tail_table` builds its frame field by field rather than via `to_dict()`, so
  non-finite values arrive as `NaN` rather than the `None` that the JSON view
  correctly uses.

### Fixed

- Yields responses that omit `apyReward` entirely (pools with no incentive programme)
  now produce a `0.0` column rather than an all-`NaN` one.

## [0.1.0] — 2026-08-03

The measurement foundation. Shipped before any downstream metric, per the build
order: config, transport, panel construction and data quality have to be right first.

### Added

- **Configuration** (`config.py`) — pydantic v2 models with `extra="forbid"`.
  Duplicate keys, duplicate pool IDs, malformed UUIDs and non-stablecoin assets are
  hard errors. `reserve_model` drives the granularity flags.
- **Client** (`client.py`) — the two free DefiLlama endpoints and nothing else.
  Percent→decimal conversion once, at ingestion. Bounded exponential backoff with
  jitter on 429 and 5xx; no retry on any other 4xx. HTTP 402 raises `PaidTierError`
  naming the two supported endpoints.
- **Cache** (`cache.py`) — parquet with JSON provenance sidecars, atomic writes,
  optional TTL, and an offline mode in which a cache miss raises rather than opening a
  socket.
- **Errors** (`errors.py`) — `LendstatsError` → `SourceError` → `RateLimitError`,
  `PaidTierError`, `NotFoundError`, `SchemaError`, `CacheMissError`.
- **Rate-to-index conversion** (`nav.py`) — `daily_factor`, `nav_index` (base, reward
  and total), `log_returns`, `annualise_growth`, and `to_daily_grid` with bounded
  forward-fill and a gap inventory. Nothing is ever interpolated.
- **Panel construction** (`pooldata.py`) — fetch, align both sources on the UTC day,
  reconstruct supply and utilisation, build the NAV indices, score quality.
- **Data quality** (`metrics/quality.py`) — coverage, gap inventory, staleness, and
  MAD outlier flags. Flagged points are never dropped silently.
- **Realised yield** (`metrics/yield_.py`) — trailing realised yield from the NAV
  index, geometric versus arithmetic mean APY, realised-minus-quoted spread, and
  per-calendar-year summaries.
- **Stability** (`metrics/stability.py`) — rate volatility and return volatility
  reported separately, yield drawdown defined on trailing realised yield, AR(1)/OU
  persistence with half-life, autocorrelation and rank stability.
- **Composition** (`metrics/composition.py`) — reward share, exponential emission
  decay with a reliability flag, base floor percentiles, and rank fragility.

[Unreleased]: https://github.com/example/lendstats/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/example/lendstats/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/example/lendstats/releases/tag/v0.1.0
