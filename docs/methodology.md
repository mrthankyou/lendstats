# Methodology

**This is the most important document in the repository.** It is written for a reader
who has to decide whether to rely on a number this library produced — every formula,
every assumption, and every known approximation with its expected error direction and
magnitude.

Notation: rates are decimals throughout (`0.042` = 4.2%). `t` indexes days.
Everything is USD-denominated; there is no price feed.

---

## Contents

1. [Rates are not prices](#1-rates-are-not-prices)
2. [The NAV index](#2-the-nav-index)
3. [The daily grid, gaps and staleness](#3-the-daily-grid-gaps-and-staleness)
4. [Realised yield](#4-realised-yield)
5. [Two volatilities](#5-two-volatilities)
6. [Drawdown, redefined](#6-drawdown-redefined)
7. [Persistence](#7-persistence)
8. [Composition and emission decay](#8-composition-and-emission-decay)
9. [Utilisation reconstruction — the central approximation](#9-utilisation-reconstruction--the-central-approximation)
10. [Liquidity and reflexivity](#10-liquidity-and-reflexivity)
11. [Tail estimation](#11-tail-estimation)
12. [Cross-section](#12-cross-section)
13. [Data quality and outliers](#13-data-quality-and-outliers)
14. [Error budget — a summary table](#14-error-budget--a-summary-table)
15. [What this library deliberately does not compute](#15-what-this-library-deliberately-does-not-compute)

---

## 1. Rates are not prices

`apyBase` at time *t* is a **forward-looking annualised rate observed at t**. It is
not a realised return over *t*, and it is not a price.

This matters because the standard Python performance libraries — `empyrical`,
`quantstats`, and anything else that calls `pct_change()` on its input — assume they
are handed a **price or NAV series**. Feed them an APY series and every number they
return is answering a different question:

| Quantity | What it means on a price series | What it silently becomes on an APY series |
|---|---|---|
| `pct_change()` | period return | percentage change in the *quoted rate* |
| `std(returns) * sqrt(252)` | annualised return volatility | annualised volatility of *rate changes*, mislabelled as risk |
| `mean / std` (Sharpe) | risk-adjusted return | a ratio with no interpretation whatsoever |
| max drawdown | worst peak-to-trough capital loss | worst fall in the quoted rate, mislabelled as loss |

These are not off by a scale factor. They are different quantities wearing the
label of the intended one, which is the most dangerous kind of wrong.

Concretely: a pool whose APY oscillates between 2% and 12% every week has a
"volatility" of roughly 300% a year under the naive treatment. A deposit in that pool
never lost a cent of principal. Both facts are true; only one of them is what a
volatility number is supposed to convey.

**The fix**: convert the rate series into a NAV index first, then derive return
statistics from the index and rate statistics from the rate. `lendstats` does both
and labels them distinctly. See §5.

---

## 2. The NAV index

### Formula

For the compounding convention `compounding="apy"` (the default, and correct for
DefiLlama):

```
daily_factor_t = (1 + apy_t) ** (1 / 365)
NAV_t          = NAV_0 * prod_{i < t} daily_factor_i
```

For `compounding="apr"`:

```
daily_factor_t = 1 + apy_t / 365
```

Implementation: [`lendstats.nav.daily_factor`](../src/lendstats/nav.py),
[`lendstats.nav.nav_index`](../src/lendstats/nav.py).

### Why the strict inequality

`NAV_t` compounds only factors from days **strictly before** `t`. Therefore
`NAV_t1 / NAV_t0` is a growth factor that was genuinely realisable over `[t0, t1)`,
using only rates observable at or before each accrual. A rate quoted on the final day
has not earned anything yet and does not enter the index. This makes every derived
yield non-anticipating by construction rather than by convention.

### Day count

`DAYS_PER_YEAR = 365`. Aave, Compound, Morpho and Euler all compound per second
against a 365-day year on chain, and the DefiLlama adapters annualise to the same
basis. A 360-day (ACT/360) convention would inflate every daily factor by
365/360 ≈ 1.0139 — a 1.4% relative overstatement of yield, which is large relative to
everything else in this document.

Leap years are **not** handled (no ACT/ACT). A 366-day year introduces a 0.27%
relative error in annualisation, an order of magnitude below the sampling error of the
underlying series.

### APY vs APR: how much it matters

The two conventions differ by approximately `r² / (2 × 365)` per day:

| Quoted rate | Annualised difference between conventions |
|---|---|
| 3% | 0.04 bps |
| 5% | 0.12 bps |
| 15% | 1.1 bps |
| 40% | 7.6 bps |

Negligible for stablecoin base rates; material for incentive spikes. This is why the
convention is a switchable parameter rather than a buried constant — but the default
is right and you should not change it for DefiLlama data.

### The three indices

| Index | Compounds | Interpretation |
|---|---|---|
| `nav_base` | `apy_base` | **The honest one.** Use this unless you have a specific reason not to. |
| `nav_reward` | `apy_reward` | Decomposition only; meaningless in isolation. |
| `nav_total` | `apy_base + apy_reward` | **An upper bound**, not an estimate. |

`nav_total` assumes reward tokens are harvested continuously, sold instantly, at zero
gas, zero slippage, and with no price decline between accrual and sale. Every one of
those assumptions fails in practice, and all fail in the same direction. Realistic
haircuts on a mid-size position:

| Friction | Typical drag on the reward leg |
|---|---|
| Gas / claim cost | 5–50% of a small position's rewards; ~0 for a large one |
| Market impact on sale | 1–10% of the reward amount |
| Price decline between accrual and sale | highly variable, usually negative for emission tokens |

`lendstats` does not model any of these — modelling them would require a price feed,
which is out of scope. It reports `nav_total` labelled as an upper bound and
`nav_base` as the defensible figure.

---

## 3. The daily grid, gaps and staleness

Series are reindexed onto a **strict daily calendar grid**. Runs of consecutive
missing days up to `max_staleness_days` (default 3) are **forward-filled**; longer runs
are emitted as `NaN` in full — including the first three days of the run, so a long
gap is never partly papered over — and recorded in the gap inventory.

**Nothing is ever interpolated.** A forward-filled rate is a claim that the last
observed quote still stood: an assumption you can reason about. An interpolated rate
is a number nobody observed, which would then propagate into every downstream
statistic indistinguishable from a measurement.

### Gap policy and its bias

Under the default `gap_policy="skip"`, gap days contribute a factor of exactly `1.0`
to the NAV product: the position is assumed to earn nothing while unobserved. No NAV
*level* is reported on the gap days themselves.

This **biases realised yield downward**. Over a window containing `g` unobserved days
out of `D`, the annualised yield is understated by approximately:

```
bias ≈ -r × g / D        (relative), or  -r × g / 365  over a one-year window
```

| Rate | Gap | Window | Understatement |
|---|---|---|---|
| 5% | 5 days | 90 days | ~28 bps |
| 5% | 30 days | 365 days | ~41 bps |
| 12% | 30 days | 365 days | ~99 bps |

The gap inventory in the `QualityReport` gives you `g` and `D`, so this bias is
computable, not merely acknowledged. Two ways to handle it:

- `realized_yield(..., basis="observed")` annualises over observed days instead,
  which *imputes* the gap by assuming it resembled the observed days. Use when you
  believe the gap is a reporting failure rather than a halt in accrual.
- `gap_policy="break"` refuses to produce a NAV level after the first long gap.
  Use when you would rather see `NaN` than a signed, bounded, documented bias.

---

## 4. Realised yield

```
realised_yield = (NAV_end / NAV_start) ** (365 / days) - 1
```

Implementation: [`lendstats.metrics.yield_`](../src/lendstats/metrics/yield_.py).

### An identity worth knowing

With complete data, the geometric mean of the quoted APY series is *exactly* the
realised yield of the NAV index over the same span:

```
prod (1 + apy_i)^(1/365) over N days, annualised = exp( mean( ln(1 + apy) ) ) - 1
```

The `1/365` inside the daily factor and the `365/N` in the annualisation cancel. Both
are reported separately because the identity breaks in the presence of gaps, and the
size of the break is a useful diagnostic.

### The arithmetic–geometric gap

By Jensen's inequality, `arithmetic_mean_apy >= geometric_mean_apy`, so **the
arithmetic mean of a quoted APY series is an upper bound on what a deposit earned**.
To second order:

```
gap ≈ Var(apy) / (2 × (1 + mean(apy)))
```

The gap scales with the *square* of rate dispersion, which makes it a compact
volatility signal in rate units. Two pools both advertising 8%:

| Pool | Gap | Reading |
|---|---|---|
| A | 3 bps | steady; the headline is close to what you got |
| B | 60 bps | erratic; a deposit earned meaningfully less than the headline |

### Realised minus quoted

```
realised_minus_quoted = realised_yield(window) - apy[start_of_window]
```

The most direct answer to "can I trust the number on the dashboard". Negative means
the pool delivered less than it advertised at the moment of deposit — the common case
for incentive-heavy pools.

### Short-window amplification

A 7-day realised yield raises the observed growth factor to the power 52.1. One
artifact day moves the answer by roughly fifty times its own size. **Never quote a
7-day figure without `quality_n_outliers` next to it.** Prefer 30 days or longer for
anything load-bearing.

---

## 5. Two volatilities

They measure different things and are always reported side by side.

### Rate volatility — reinvestment-rate instability

```
sigma_daily = std( diff(apy), ddof=1 )      reported in bps/day
sigma_annual = sigma_daily × sqrt(365)      reported in bps
```

*Assumption*: independent daily changes, for the `sqrt(365)` scaling. APY series are
in fact strongly mean-reverting at short horizons (§7), so the annualised figure
**under-states** true annual dispersion. Treat the daily figure as the primitive and
the annualised one as a cross-pool comparison index, not a forecast.

`mean_abs_change_bps` is also reported because the standard deviation of a fat-tailed
series is dominated by its few largest moves.

### Return volatility — dispersion of realised outcomes

```
sigma = std( log(NAV_t / NAV_{t-1}), ddof=1 ) × sqrt(365)
```

**This number is small and that is not a mistake.** A lending NAV rises on every day
the rate is positive, so its return volatility captures only the *variation in the
daily accrual* — no capital fluctuation at all. Empirically, on the shipped USDC
universe: return volatility is 3–16 bps a year while rate volatility is 59–252 bps
*per day*.

Reporting only return volatility would make every lending pool look risk-free.
Reporting only rate volatility would confuse rate uncertainty with capital risk.

### Why there is no Sharpe ratio here

Dividing realised yield by return volatility produces a very large number that prices
none of the risks that actually threaten a lender:

- smart-contract failure
- bad debt from liquidation shortfalls
- oracle error or manipulation
- depeg of the underlying stablecoin
- inability to withdraw at high utilisation

None of these appear anywhere in an APY series, so no ratio computed from an APY
series can price them. The library reports components and leaves aggregation to you.
This is a deliberate refusal, not an omission.

---

## 6. Drawdown, redefined

### Why the naive port is empty

A lending NAV index is **monotonically non-decreasing whenever rates are
non-negative** — which is essentially always, for a supply rate. Its maximum drawdown
is therefore exactly zero for essentially every pool, essentially always. A column of
zeros that looks like a risk measurement is worse than no column.

(This invariant is asserted by a property-based test:
`test_nav_is_monotone_for_non_negative_rates`.)

### The meaningful analogue

Yield drawdown operates on the **trailing 30-day realised yield**, not on NAV:

```
y_t             = trailing 30-day realised yield
peak_t          = cummax(y_t)
drawdown_abs_t  = y_t - peak_t
drawdown_rel_t  = (y_t - peak_t) / peak_t      (NaN where peak_t <= 0)
```

This answers "how far below its own best recent performance has this pool fallen",
which is a real question about a rate instrument.

`drawdown_rel` is numerically explosive as the peak approaches zero; prefer
`drawdown_abs` for low-yielding pools.

### Relative drawdown

The same computation applied to `y_t - benchmark_t`, where the default benchmark is
the cross-sectional **median** trailing yield across the configured universe (median,
not mean, so one incentive-inflated pool cannot drag the benchmark it is measured
against). A pool that fell from 9% to 4% while the whole market fell 8% to 3% has a
large absolute drawdown and essentially no relative one.

### TVL drawdown *is* meaningful

`tvl_drawdown` is the one drawdown here that maps onto the familiar price-series
notion, because TVL is a level that genuinely falls. It does conflate two causes:
lenders withdrawing, and borrowers drawing down (which reduces net TVL at unchanged
supply). Read it next to utilisation — falling net TVL with rising utilisation is
borrowing demand; falling net TVL with flat utilisation is lenders leaving.

---

## 7. Persistence

The question that matters when sizing a position: *does today's APY tell me anything
about next month's?*

### AR(1) / Ornstein–Uhlenbeck

Regress by OLS:

```
x_t = alpha + phi × x_{t-1} + eps_t
```

The discrete AR(1) is the exact solution of the OU process
`dx = theta (mu - x) dt + sigma dW` sampled at unit intervals, with
`phi = exp(-theta × dt)`. Hence, with `dt` = 1 day:

```
half_life = ln(2) / theta = -ln(2) / ln(phi)      days
mu        = alpha / (1 - phi)                     long-run mean
```

### Assumptions and how they fail

| Assumption | How it fails in practice |
|---|---|
| Stationarity | A protocol that changes its interest-rate curve has a structural break, not mean reversion |
| Homoskedastic innovations | Volatility clusters around utilisation spikes |
| Constant 1-day sampling | Holds by construction on the daily grid, but gaps break pairs (they are dropped, not bridged) |

`r_squared` and `stderr` are returned so you can see when the fit is not worth
reading.

### Known bias

OLS `phi` is biased **downward** in small samples by approximately `(1 + 3φ)/n`. With
90 observations and a true `φ` of 0.98 the bias is about 4%, which propagates to a
downward-biased half-life. Not corrected — the correction is itself model-dependent —
but stated so you can allow for it.

### When NaN is the answer

`half_life` is `NaN` when `φ ∉ (0, 1)`:

- `φ >= 1`: unit root or explosive. There is no level to revert to.
- `φ <= 0`: period-2 oscillation. The AR(1) frame does not describe the series.
- constant series: no information about persistence at all.

A `NaN` here is frequently the interesting result.

### Autocorrelation and rank stability

ACF at lags 1, 7, 30 uses overlapping pairs, so the sampling distribution is wide at
long lags: at lag 30 with one year of data there are only ~11 non-overlapping blocks,
and a reading of 0.4 is not distinguishable from 0.1 at any conventional confidence
level. Compare across pools, not against a threshold.

Rank stability is the Spearman correlation between a pool's cross-sectional rank at
`t` and at `t + k`. Because rank depends on universe composition, it is comparable
only within one configuration (§12).

---

## 8. Composition and emission decay

Base yield is paid by borrowers and persists while borrowing demand does. Reward
yield is paid by a treasury and persists while the treasury chooses to pay. They are
different instruments wearing the same number.

```
reward_share_t = apy_reward_t / (apy_base_t + apy_reward_t)
```

Undefined (NaN) when total APY is zero.

### Emission decay

OLS of `log(apy_reward)` on `t`:

```
log(reward_t) = a + b × t
half_life     = -ln(2) / b        for b < 0
```

*Assumption*: a single exponential regime over the fitted window. Real programmes are
piecewise — an epoch ends, a proposal passes, emissions step up.

**A half-life from a poor fit is a spurious number and is suppressed.** `reliable` is
`False`, and `half_life_days` is `NaN` from `emission_half_life()`, when any of:

- `r_squared < 0.30` (fitting one exponential across a regime change)
- slope `>= 0` (emissions flat or rising: no half-life is defined)
- fewer than 10 positive reward observations

The `note` field states which condition fired.

### Base floor

5th / 25th / 50th percentiles of `apy_base` — what survives if incentives stop. The
5th percentile is **not a guaranteed floor**: it is the level the pool spent 5% of the
*observed window* below. If the window contains no period of weak borrowing demand it
will be optimistic. Check `quality_first_obs`: a pool whose history begins after the
last rate trough has never been tested.

### Rank fragility

```
fragility_t = rank_on_base_apy_t - rank_on_total_apy_t
```

A large positive value identifies a pool that ranks well only because of emissions.
Rank-based rather than level-based on purpose: a pool can have a large reward share
and still be the best base-rate pool in the universe, in which case losing incentives
costs it nothing in relative terms.

---

## 9. Utilisation reconstruction — the central approximation

### What is computed

DefiLlama's historical supply/borrow endpoint (`chartLendBorrow`) is **paid-tier and
never called**. Utilisation is reconstructed from the free protocol document:

```
supply_t      = net_tvl_t + borrowed_t
utilisation_t = borrowed_t / supply_t          (NaN where supply_t == 0)
```

with `net_tvl` from `chainTvls[chain]` and `borrowed` from
`chainTvls[chain + "-borrowed"]`, each sliced to the market's token via
`tokensInUsd`.

### The granularity error

The decomposition is per **protocol × chain × asset**, not per pool.

**Single-reserve protocols** (Aave v3, Compound v3, Fluid; `reserve_model: single`).
One asset on one chain is one shared reserve, so the reconstruction closely tracks the
pool. Residual error sources:

| Source | Direction | Rough magnitude |
|---|---|---|
| Adapter snapshot timing vs the yields chart | unsigned | 0–2 utilisation points |
| Other markets in the same asset on the same protocol (e.g. a second instance, an isolated-mode listing) | understates or overstates depending on their utilisation | 0–5 points |
| Adapter classification of e-mode / bridged variants | unsigned | 0–3 points |

**Isolated-market protocols** (Morpho Blue, Euler v2; `reserve_model: isolated`).
The numbers are an **aggregate across every isolated market sharing that protocol,
chain and asset**. Your vault is one of many. The error is **not bounded**: a
95%-utilised vault inside a protocol averaging 60% reports 60%. Treat the series as a
description of the protocol's USDC book, not of your vault.

### How the caveat is carried

`granularity` (`"pool"` | `"protocol_chain_asset_aggregate"`) and `is_approximation`
are **fields on every utilisation result object** and **real columns in
`describe()`**, populated from the market's `reserve_model`. They are data, not a
docstring footnote.

### An empirical signature of the error

On the shipped fixture universe, the correlation between reconstructed utilisation and
`apy_base` is:

| Market | reserve_model | Pearson r |
|---|---|---|
| aave-v3-usdc-arbitrum | single | 0.61 |
| compound-v3-usdc-ethereum | single | 0.51 |
| fluid-usdc-ethereum | single | 0.44 |
| aave-v3-usdc-ethereum | single | 0.42 |
| aave-v3-usdc-base | single | 0.37 |
| morpho-blue-steakusdc-ethereum | isolated | 0.32 |
| euler-v2-usdc-ethereum | isolated | 0.06 |

Every protocol sets its supply rate as an increasing function of utilisation, so for a
correctly measured pool this should be strongly positive. The isolated-market rows
collapsing toward zero is the granularity error showing up in the data, and it is why
`utilization_apy_correlation` returns an `interpretation` string that lists
granularity as the first thing to suspect.

(The single-reserve values here are moderate rather than high partly because Aave now
runs several Ethereum instances sharing one protocol slug — an instance of the second
error source in the table above.)

### How to measure it yourself

[`lendstats.validate`](../src/lendstats/validate.py) takes ground-truth utilisation you
gather by hand (protocol UI, subgraph, contract read) and reports the error
distribution overall and **split by `reserve_model`** — the table that tests this
library's central claim. Ten to thirty observations per market, deliberately including
a stress episode, is enough to characterise it.

### Derived statistics

- **Time above threshold** with `longest_run_days`. Persistence is the withdrawal-risk
  signal, not the level: a pool touching 0.99 for an afternoon and one sitting at 0.96
  for six weeks have similar means and entirely different liquidity profiles.
- **Spike recovery**: per-excursion durations, reported as a distribution. Ten one-day
  excursions and one ten-day excursion have identical means and entirely different
  implications for someone who needs to exit.

---

## 10. Liquidity and reflexivity

`available_usd` is DefiLlama's `tvlUsd`, which for a lending pool is **net** TVL —
supply minus borrows, i.e. what a lender could actually withdraw that day. It is not
the size of the market. A pool with $1bn supplied and $990m borrowed reports $10m, and
that $10m is the number that matters when you want your money back.

### Position coverage

```
ratio_t = notional / available_usd_t
```

Reported as a distribution plus exceedance counts and dates at 0.25 / 0.50 / 1.00.

This is a **backward-looking count of days**, not a probability. "Exceeded 0.5 on 41
days" is a statement about the observed sample; it becomes a statement about the future
only under a stationarity assumption this library does not make on your behalf.

The library **does not** simulate an exit path, model slippage, or estimate rate
impact. Those are modelling questions and are explicit non-goals (§15).

### Reflexivity

On daily fractional TVL changes `dT` and daily APY changes `dA`:

```
apy_leads_tvl[k] = corr(dA_{t-k}, dT_t)      k = 1..14
tvl_leads_apy[k] = corr(dT_{t-k}, dA_t)      k = 1..14
```

The two directions have opposite expected signs, which is what makes the
decomposition readable:

- **positive** `apy_leads_tvl` → yield attracts capital;
- **negative** `tvl_leads_apy` → capital suppresses yield (deposits raise supply, lower
  utilisation, lower the rate — the mechanical behaviour of a rate curve).

Both mechanisms operate at once in a real pool, so this decomposes an equilibrium
rather than identifying a cause. With `max_lag=14` there are 28 correlations, so the
largest is upward-biased by construction, and overlapping daily changes are themselves
autocorrelated so nominal significance levels do not apply. `dominant_direction` is
reported as `"inconclusive"` when neither peak exceeds 0.1 in absolute value. Read the
profile, not the peak.

---

## 11. Tail estimation

### Sign convention

Everything is in **returns orientation**: larger is better, a loss is negative.

```
VaR_alpha  = quantile(x, 1 - alpha)
CVaR_alpha = mean(x | x <= VaR_alpha)
```

Both are typically negative, and `CVaR <= VaR` always (asserted by a property-based
test). If you prefer positive losses, negate. The convention is stated because getting
it backwards silently reverses the ranking of every pool.

### Non-parametric, and what that costs

Empirical quantiles, no distributional assumption, no extreme-value extrapolation.
This is honest about what is in the data and useless about what is not:

- The estimate **cannot exceed the worst day observed**, so a young pool always looks
  safe.
- A 99% VaR from 300 observations is determined by the worst three days; its standard
  error is enormous. `n_tail` is reported on every result so you can see how few points
  it rests on.
- Forward-yield windows overlap, so the effective sample is roughly `n / horizon`. Two
  years of 30-day windows is about 24 independent observations, not 700.

Fitting a GPD tail to 200 days of a rate series would produce a confident-looking
number with no support in the data. It is not done.

### Stress windows

Rather than trusting a quantile to have captured the episodes, the library slices
labelled date ranges into disjoint pre / during / post periods and recomputes each
metric family on each. The shipped windows are a **convenience, not an authoritative
event taxonomy** — the boundaries are judgement calls and the list is not exhaustive.
Edit them.

Periods are short, so every statistic in a stress comparison has a wide sampling
error. The comparison is for spotting order-of-magnitude changes, not for significance
testing. Trailing statistics shorter than their window return `NaN` — a 5-day window
does not contain a 30-day realised yield, and saying so is the honest outcome.

---

## 12. Cross-section

**Every statistic in this section is scoped to the markets you configured.** It is not
a market-wide measurement. Adding a market changes ranks, spreads, dispersion and the
HHI. Nothing here is comparable across two different universe configurations.
`universe_size` / `universe_keys` are carried on the results so this cannot be
forgotten.

- **Correlations** default to **daily changes**, not levels: two pools drifting down
  through a rate cycle show a high level correlation that says nothing about
  co-movement. A `min_overlap` floor (default 30) prevents a cell built from 12 shared
  days. Spearman is the more robust choice for these fat-tailed series.
- **Spread vs median** — median, not mean, so one large incentive programme cannot
  drag the benchmark. This is a **relative-value observation, not a recommendation**:
  whether a persistent positive spread is compensation for a risk this library does not
  measure (contract risk, curator discretion, collateral quality, bad-debt history) is
  exactly the question the spread cannot answer.
- **HHI** on the 0–1 scale (multiply by 10,000 for the competition-authority scale),
  with `effective_n = 1 / HHI`. Its value falls simply by adding markets to your config.
- **Dispersion** shrinks mechanically when few markets are observed, so `n_markets` is
  reported alongside and must be read with it at the edges of the sample.

---

## 13. Data quality and outliers

Every metric is accompanied by a `QualityReport`. The design rule is absolute:

> A metric computed on insufficient data returns `NaN` with a populated quality
> report. It never returns a number that looks confident.

Reported: `n_obs`, `coverage`, `first_obs`, `last_obs`, `stale_days`, the full gap
inventory, and outlier flags.

There is deliberately **no single `usable` boolean**. Whether 70% coverage is
acceptable depends entirely on the question being asked, and collapsing that judgement
into a flag would be exactly the kind of opaque composite this library refuses to
produce.

### Outlier detection

Centred rolling window of length `w` (default 30):

```
m_t     = median(x_{t-w/2 .. t+w/2})
MAD_t   = median(|x_i - m_t|)
score_t = |x_t - m_t| / (1.4826 × MAD_t)
flag_t  = score_t > threshold        (default 8)
```

`1.4826 = 1 / Φ⁻¹(0.75)` makes the scaled MAD an unbiased estimator of σ under
normality. The daily APY distribution is fat-tailed, so the scaled MAD *under*-estimates
spread and the detector is slightly more eager than a nominal 8-sigma reading suggests.
That is the intended direction: over-flagging costs a footnote, under-flagging costs a
wrong number.

A threshold of 8 is deliberately loose — the target is **artifacts**, not merely
unusual days. Large single-day APY spikes in DefiLlama data are frequently adapter
errors, stale reward-token prices, or one-block state reads, not real rate moves.

Because the rolling median follows a sustained regime shift, a genuine step change is
not flagged; a lone spike against a flat background is. A locally constant window has
`MAD = 0`, so any deviation scores as infinite and is flagged — correct for exactly
that case.

**Flagged points are never dropped silently.** Headline metrics are reported both
ways, as `*_ex_outliers` columns in `describe()`. If the two agree, the artifacts do
not matter for your question. If they diverge, you now know the number was resting on a
handful of suspect days.

### Source alignment

The yields chart and the protocol document come from different DefiLlama pipelines and
can be offset by up to a day. They are aligned on the UTC calendar day and not
otherwise adjusted, so a same-day pairing of APY and utilisation may be up to ~24h
apart. This adds noise to lag-0 correlations and to `utilization_apy_correlation`; it
does not bias level statistics.

---

## 14. Error budget — a summary table

| # | Approximation | Affects | Direction | Rough magnitude |
|---|---|---|---|---|
| 1 | Protocol×chain×asset utilisation, **isolated** markets | all utilisation metrics | unsigned | **unbounded** — tens of utilisation points |
| 2 | Protocol×chain×asset utilisation, **single** reserve | all utilisation metrics | unsigned | 0–5 utilisation points |
| 3 | Gap skipping (`gap_policy="skip"`) | realised yield | **downward** | `r × g / D`; ~30 bps for a 5-day gap in 90 days at 5% |
| 4 | `nav_total` frictionless-reward assumption | reward-inclusive yield | **upward** | the whole reward leg, in the limit |
| 5 | Forward-fill up to 3 days | all series | unsigned | small; bounded by 3 days of rate drift |
| 6 | `sqrt(365)` volatility scaling | annualised rate volatility | **downward** | ~10–40% depending on autocorrelation |
| 7 | OLS small-sample bias in `phi` | half-life | **downward** | ~4% at n=90, φ=0.98 |
| 8 | 365-day count, no leap-year handling | all annualisation | unsigned | 0.27% relative |
| 9 | Non-parametric tails | VaR / CVaR | **toward safety** | cannot exceed the worst observed day |
| 10 | Source day alignment | lag-0 correlations | unsigned | up to 24h of pairing error |
| 11 | Overlapping windows | tail and ACF confidence | **overstates precision** | effective n ≈ n/horizon |

Items 1 and 4 dominate everything else. If a conclusion is sensitive to items 5–10 it
is not robust enough to act on.

---

## 15. What this library deliberately does not compute

Not "not yet" — these are out of scope by design, and a clean seam is left for a
downstream package.

| Not computed | Why |
|---|---|
| Portfolio optimisation / allocation | A decision layer. This is a measurement layer. |
| Backtesting or strategy simulation | Requires an execution model this library has no data for. |
| Capacity / rate-impact modelling | Requires the protocol's rate curve and a market-impact model. |
| Price feeds, oracles, non-USD denomination | The universe is stablecoin-denominated and arrives in USD. Adding a price dependency would change what every number means. |
| On-chain RPC, contract reads, `web3.py` | Free-tier HTTP only, by design. |
| Non-stablecoin, LP, staking, perp pool types | Different risk structure; the NAV construction here does not apply. |
| Any paid DefiLlama endpoint | HTTP 402 raises `PaidTierError` naming the two supported endpoints. |
| Composite risk scores | Components are reported; aggregation is a judgement, and an opaque composite hides exactly the assumptions this document exists to expose. |
| Buy / sell / allocate recommendations | Not a decision tool. |

---

## Reproducing every number in this document

- Closed-form checks on a hand-solvable 90-day pool: [`golden_derivation.md`](golden_derivation.md)
  and `tests/test_golden.py`.
- Per-metric formulas, units and failure modes: [`metrics.md`](metrics.md).
- Full signatures: [`api.md`](api.md), or `help(...)` on any function.
- Property-based invariants (NAV monotonicity, CVaR ≤ VaR, utilisation ∈ [0,1],
  half-life definedness, config-order invariance): `tests/test_properties.py`.
