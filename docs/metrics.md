# Metric reference

Every metric `lendstats` computes: formula, units, window, granularity,
interpretation and known failure modes.

- For *why* these definitions were chosen, read [`methodology.md`](methodology.md).
- For signatures and the full public surface, read [`api.md`](api.md) or call
  `help()` on any function — each docstring carries its formula, assumptions and
  failure modes.

## How to read the tables

**Granularity** is `pool` unless the metric derives from reconstructed utilisation, in
which case it is `pool` for `reserve_model: single` markets and
`protocol_chain_asset_aggregate` for `reserve_model: isolated` ones. Those cells are
marked **G** and the value is carried on the result object and in `describe()`. See
[methodology §9](methodology.md#9-utilisation-reconstruction--the-central-approximation).

**Units**

| Unit | Meaning |
|---|---|
| `decimal` | a rate as a decimal (`0.042` = 4.2%) |
| `decimal_annualised` | an annualised rate as a decimal |
| `bps/day`, `bps` | basis points |
| `fraction` | a share in `[0, 1]` |
| `utilisation` | borrows / supply, in `[0, 1]` |
| `usd` | US dollars |
| `days` | calendar days |
| `r` | a correlation in `[-1, 1]` |
| `rank` | cross-sectional rank, 1 = highest |

Every metric returns `NaN` — never a confident-looking guess — when it has too few
finite observations. The floor is 3 for simple statistics, 10 for regressions and
correlations, and is stated per row where it differs.

---

## 0. Plain descriptive statistics (`lendstats.metrics.descriptive`)

The generic layer: moments and quantiles of *any* series, with an explicit
sample/population choice. Every other section applies a domain convention on top of
these.

`ddof=1` (default) is the **sample** estimator, dividing by `n - 1`; `ddof=0` is the
**population** estimator, dividing by `n`. They differ by `n / (n - 1)`: 11% at
n = 10, 1.0% at n = 100, 0.3% at n = 365. Every result records the `ddof` it used.

**None of this is reimplemented.** The estimators are pandas, numpy and scipy —
`variance` is `pandas.Series.var`, `mean` is `pandas.Series.mean`, and
`describe_series` assembles `pandas.Series.quantile` with `scipy.stats.skew` /
`scipy.stats.kurtosis`. On a clean float array `np.std(x, ddof=1)` is exactly
equivalent to `standard_deviation` and simpler; use it. These wrappers exist for four
silent traps on the ragged, gapped data this library actually receives:

| Trap | What happens without the wrapper |
|---|---|
| Defaults disagree | `np.std(x)` is `ddof=0` (population), `pd.Series(x).std()` is `ddof=1` (sample) — 1.118 vs 1.291 on the same 4-point series, with nothing at the call site saying which |
| Missing values | `np.std` returns `nan` for the whole array; `np.nanstd` fixes that but reverts to `ddof=0`, changing the estimator |
| Infinities | pandas skips `NaN` but **not** `inf` — one infinity and the result is `nan` |
| Too few points | `np.std([1.0], ddof=1)` returns `nan` *and* emits two `RuntimeWarning`s |

So each function filters to finite values, guards the degenerate cases, and returns
`NaN` instead of a warning plus an unusable number. `DescriptiveStats` additionally
carries the `ddof` and a units label, so a result cannot be read as the estimator it
is not.

The one exception is [`covariance_matrix`](#8-cross-section-lendstatsmetricscrosssection),
which deliberately does **not** delegate — `DataFrame.cov` silently drops `ddof` when
any value is missing.

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `mean` | `sum(x) / n` | as input | any | Arithmetic average | For an APY series this is an **upper bound** on realised yield, not an estimate — use `geometric_mean_apy` |
| `variance` | `sum((x−mean)²) / (n−ddof)` | input² | any | Squared dispersion | Dominated by outliers; compare against `iqr`. `NaN` when `n < 2` or `n ≤ ddof` |
| `standard_deviation` | `sqrt(variance)` | as input | any | Dispersion in the input's own units | No annualisation and no domain convention — see §3 for the two labelled volatilities |
| `standard_error` | `std / sqrt(n)` | as input | any | Precision of the mean itself | Assumes independence; these series are autocorrelated, so the true SE is **larger**, often by `sqrt((1+φ)/(1−φ))` |
| `describe_series` | all of the above plus quantiles and shape | mixed | any | One-call summary with `units` and `ddof` recorded | Shape stats need n ≥ 3 (skew) and n ≥ 4 (kurtosis) |
| `DescriptiveStats.iqr` | `p75 − p25` | as input | any | Dispersion a single artifact day cannot move | — |
| `DescriptiveStats.skewness` | third standardised moment | dimensionless | any | Positive = long right tail | Bias-corrected at `ddof=1`, population at `ddof=0` |
| `DescriptiveStats.excess_kurtosis` | fourth standardised moment − 3 | dimensionless | any | Positive = fatter tails than Gaussian (the usual case) | Very high sampling variance; needs a long window to be meaningful |

Reachable on a pool as `pool.stats.summary(field, transform=..., ddof=...)`, where
`transform` is `"level"`, `"change"` (first difference) or `"log_return"`. The
identities `std(apy_base, transform="change") × 10_000 == rate_volatility().bps_per_day`
and `std(nav_base, transform="log_return") × sqrt(365) == return_volatility()` are
asserted by the test suite.

---

## 1. Rate → index (`lendstats.nav`)

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `daily_factor` | `(1+r)^(1/365)` (apy) or `1+r/365` (apr) | factor | per day | Per-day growth implied by the quote | `NaN` for `r <= -1` |
| `nav_index` | `NAV_0 · Π_{i<t} f_i` | index | full | Value of 1 unit deposited at the start | Gap days are `NaN`; the level after a gap assumes zero accrual during it |
| `log_returns` | `ln(NAV_t / NAV_{t-1})` | decimal | per day | Daily realised return | First value `NaN`; `NaN` where NAV ≤ 0 |
| `annualise_growth` | `g^(365/days) − 1` | `decimal_annualised` | given | Compounded annualisation | `NaN` for non-positive growth or days |
| `to_daily_grid` | reindex + ffill ≤ `max_staleness_days` | — | full | Strict daily grid plus gap inventory | Long gaps are `NaN` **in full**, never partly filled; nothing is interpolated |

---

## 2. Realised yield (`lendstats.metrics.yield_`)

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `realized_yield` | `(NAV_end/NAV_start)^(365/days) − 1` | `decimal_annualised` | 7/30/90/180/365/full | **What a deposit actually earned.** The headline number | 7-day windows apply an exponent of 52 — one artifact day moves it fifty-fold. `basis="calendar"` understates across gaps |
| `rolling_realized_yield` | same, at every date | `decimal_annualised` | rolling | The series to plot; drives yield drawdown | `NaN` for the first `window` days |
| `arithmetic_mean_apy` | `mean(apy)` | `decimal` | any | What dashboards show. An **upper bound** on realised yield | Dominated by outliers |
| `geometric_mean_apy` | `exp(mean(ln(1+apy))) − 1` | `decimal` | any | Identical to realised yield when data is complete | `NaN` if any `apy ≤ −100%` |
| `mean_gap` | `arithmetic − geometric` | `decimal` | any | Volatility signal in rate units; ≈ `Var/(2(1+mean))` | Inherits the arithmetic mean's outlier sensitivity |
| `realized_minus_quoted` | `realised(window) − apy[start]` | `decimal` | 30/90 | **How badly the quoted number would have misled you.** Negative = over-promised | `NaN` if the window's start date has no quote |
| `yield_summary` | the above, per window | frame | 7…365 | One-glance comparison across horizons | — |
| `calendar_year_summary` | per-year realised yield, means, min/max | frame | per year | Year-on-year comparison | Partial stub years are annualised; read the `coverage` column first |

---

## 3. Stability (`lendstats.metrics.stability`)

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `rate_volatility.bps_per_day` | `std(diff(apy), ddof=1)` | `bps/day` | any | **Reinvestment-rate instability**: will the rate you earn still be there next month | Fat tails inflate it; read `mean_abs_change_bps` alongside |
| `rate_volatility.annualised_bps` | `× √365` | `bps` | any | Cross-pool comparison index | Assumes independent daily changes; changes are autocorrelated, so this **under-states** |
| `return_volatility` | `std(log returns)·√365` | `decimal_annualised` | any | Dispersion of realised outcomes. **Expect a tiny number** | Do not divide realised yield by this and call it a Sharpe ratio ([methodology §5](methodology.md#5-two-volatilities)) |
| `yield_drawdown` | `y_t − cummax(y)_t` on trailing yield | `decimal` | rolling 30d | How far below its own best recent performance the pool has fallen | **Not a NAV drawdown** — NAV drawdown is structurally zero here. `drawdown_rel` explodes near a zero peak |
| `max_yield_drawdown` | worst of the above, with dates | `decimal`, `days` | rolling 30d | Depth, timing and recovery of the worst deterioration | "Recovery" means the series regained its prior peak, which may itself have been an artifact |
| `relative_yield_drawdown` | same on `y − benchmark` | `decimal` | rolling 30d | Isolates pool-specific decline from a market-wide one | Default benchmark is the configured universe's **median** — scoped to your config |
| `ar1_fit.phi` | OLS slope of `x_t` on `x_{t−1}` | dimensionless | any | Persistence of the quoted rate | Needs ≥10 pairs; `NaN` for a constant series; biased **down** by ~`(1+3φ)/n` |
| `apy_half_life` | `−ln2 / ln φ` | `days` | any | **Does today's APY predict next month's?** 3 days = noise by Friday; 120 days = a quarter's planning assumption | `NaN` outside `0<φ<1` — often the interesting answer (unit root or structural break) |
| `ar1_fit.long_run_mean` | `α/(1−φ)` | `decimal` | any | Level the rate reverts toward | `NaN` outside `0<φ<1` |
| `apy_autocorrelation` | Pearson at lags 1/7/30 | `r` | any | Shape of the persistence decay | Overlapping pairs: at lag 30 with a year of data, ~11 independent blocks |
| `rank_stability` | Spearman(rank_t, rank_{t+k}), k = 7/30/90 | `r` | any | Is the pool's advantage structural or transient | Comparable only within one configured universe; needs ≥10 pairs |

---

## 4. Composition (`lendstats.metrics.composition`)

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `reward_share` | `apy_reward/(apy_base+apy_reward)` | `fraction` | per day | How much of the headline is subsidy | `NaN` when total APY is 0; values outside `[0,1]` are returned uncorrected as the data errors they are |
| `reward_share_summary.trend_per_day` | OLS slope vs time | `fraction/day` | any | Is the pool weaning off incentives | Programmes end in steps, not slopes; read `trend_r_squared` |
| `emission_decay.half_life_days` | `−ln2/b` from `log(reward) = a + b·t` | `days` | trailing or full | How fast the subsidy is decaying | **Suppressed as `NaN` unless `reliable`**: needs `R² ≥ 0.30`, `b < 0`, ≥10 positive observations |
| `emission_decay.reliable` | see above | bool | — | Whether the half-life may be quoted at all | `note` states which condition failed |
| `emission_decay.implied_reward_apy_in_90d` | `exp(a + b(t+90))` | `decimal` | — | Extrapolated subsidy | Only reported when `reliable`; extrapolation assumes the regime holds |
| `base_floor.p05 / p25 / p50` | percentiles of `apy_base` | `decimal` | any | **What survives if incentives stop** | Not a guaranteed floor — the level the pool spent 5% of the *observed* window below. Optimistic if the window contains no weak-demand period |
| `rank_fragility` | `rank_base − rank_total` | `rank` | per day | Large positive = looks good only because of emissions | Scoped to the configured universe |

---

## 5. Utilisation (`lendstats.metrics.utilization`) — **G**

Every metric in this section carries `granularity` and `is_approximation`.

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `reconstruct_utilization` | `borrowed/(net+borrowed)` | `utilisation` | per day | Share of supply lent out | `NaN` at zero supply (undefined, not idle) and for negative inputs. **Protocol-level**: unbounded error for isolated markets |
| `utilization_levels` | current, mean, p05/25/50/75/95, min, max | `utilisation` | any | Where the book usually sits | Inherits the granularity error |
| `utilization_volatility` | `std` of level and of daily changes; change p05/p95 | `utilisation` | any | How fast the book moves | Bounded series → asymmetric changes near 1.0; read the percentiles, not just the std |
| `time_above` | fraction of observed days `> θ` (0.90/0.95/0.98) | `fraction`, `days` | any | **Withdrawal-risk persistence** | Denominator is *observed* days — read with `quality_coverage`. `longest_run_days` matters more than the fraction |
| `spike_recovery` | per-excursion start/end/duration/peak | `days` | any | How long lock-ups lasted | An excursion in progress at the sample end has `recovered=False` and a lower-bound duration; a gap inside an excursion silently shortens it |
| `spike_recovery_summary` | median/p90/max duration, count | `days` | any | The distribution, not just the mean | Duration stats are `NaN` with zero excursions — meaningfully different from 0 |
| `utilization_apy_correlation` | Pearson/Spearman on levels; Pearson on changes; rolling 90d | `r` | any | Should be strongly positive for a clean rate curve. **Weak = a finding** | Suspect, in order: granularity error, reward contamination (always use `apy_base`), a mid-sample rate-curve change (watch `rolling_90d_min`). Needs ≥10 observations |

---

## 6. Liquidity (`lendstats.metrics.liquidity`)

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `available_liquidity` | current/min/p05/p25/p50/p75/mean of net TVL | `usd` | any | **What could actually be withdrawn.** Not the size of the market | `min_date` is the single worst day, not a typical one |
| `position_coverage` | `notional / available_usd_t` | `fraction` | any | Was your exit a transaction or a market event | A **count of past days, not a probability**. Zero/missing-liquidity days are excluded rather than reported as infinite |
| `tvl_drawdown` | `(tvl − cummax)/cummax` | `fraction` | full | Capital flight. The one drawdown that behaves like the familiar notion | Conflates lender withdrawal with borrower drawdown — read next to utilisation |
| `tvl_dynamics.growth_*` | trailing 30/90/365-day change | `fraction` | 30/90/365 | Is the pool growing | `NaN` when the window is not covered |
| `tvl_dynamics.worst_1d/7d_outflow` | worst fixed-window fractional decline, with dates | `fraction` | 1, 7 | Speed of the fastest exit observed | A slow bleed registers as a modest 7-day figure and a large drawdown — read both |
| `reflexivity.apy_leads_tvl[k]` | `corr(dAPY_{t−k}, dTVL_t)` | `r` | lags 1–14 | Positive → **yield attracts capital** | 28 correlations ⇒ the peak is upward-biased; overlapping changes break nominal significance |
| `reflexivity.tvl_leads_apy[k]` | `corr(dTVL_{t−k}, dAPY_t)` | `r` | lags 1–14 | Negative → **capital suppresses yield** (rate-curve mechanics) | as above |
| `reflexivity.dominant_direction` | larger absolute peak | label | — | Which mechanism dominates in the data | `"inconclusive"` when neither peak exceeds 0.1; never causal |

---

## 7. Tail and stress (`lendstats.metrics.tail`)

Returns orientation throughout: larger is better, losses are negative,
`CVaR ≤ VaR` always.

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `historical_var` | `quantile(x, 1−α)`, α = 0.95/0.99 | as input | any | Worst 5%/1% of days | In-sample only: cannot exceed the worst day observed, so young pools look safe |
| `historical_cvar` | `mean(x \| x ≤ VaR)` | as input | any | Average of everything worse | With `n_tail < ~10` this averages a handful of points — quote the count with it |
| `tail_risk` / `tail_table` | both, plus `worst`, `worst_date`, `n_obs`, `n_tail` | mixed | any | The tail with its own sample size attached | — |
| `PoolStats.tail.apy_change` | VaR/CVaR of `diff(apy_base)` | `decimal` | any | How far the quoted rate can fall in a day | — |
| `PoolStats.tail.forward_yield` | VaR/CVaR of forward 30-day realised yield | `decimal_annualised` | 30d forward | The bad-outcome yield for a 30-day hold | Windows overlap: effective n ≈ n/30, so a 99% figure rests on ~24 independent observations |
| `worst_windows` | worst `n` **non-overlapping** rolling windows, with dates | mixed | given | "The five worst weeks" as five distinct weeks | Overlapping selection would return five shifted views of one bad week; `non_overlapping=True` is the default for that reason |
| `slice_periods` | disjoint pre / during / post around a labelled window | dates | given | Stress comparison scaffolding | The window boundaries are your judgement; the shipped set is **not authoritative** |
| `PoolPanel.stress.compare` | every family recomputed per period | frame | per window | Order-of-magnitude change across an episode | Short periods ⇒ wide sampling error; trailing stats shorter than their window return `NaN` |

### Concentration and influence

Not in returns orientation, and not estimates of anything: both are exact arithmetic
on the observed sample, so they do not degrade as the tail gets fatter. They answer
*how much of this number is one day's doing* rather than *how bad is the tail*.

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `top_k_concentration.share` | `sum(largest k) / sum(x)` | fraction | any | Share of the total supplied by the best `k` days | Requires **non-negative** contributions; `NaN` on mixed signs or a non-positive total, because a share is undefined once parts cancel |
| `top_k_concentration.ratio` | `share / (k/n)` | dimensionless | any | **The headline.** 1.0 = days are interchangeable; 10.0 = the top `k` carry ten times their equal share, so the mean describes no actual day | In-sample and period-dependent; says nothing about whether the concentration persists |
| `top_k_table` | `share`/`ratio` across several `k` | mixed | any | Read down the column: a steep climb then a flattening means the total has few authors | `dates` omitted — call `top_k_concentration` for the one `k` you care about |
| `PoolStats.tail.concentration` | the above on `log_returns(nav_base)` | `log_growth` | any | How concentrated the pool's compounded growth is | `NaN` if the NAV index ever fell (requires a negative quoted APY — rare, but present in source data) |
| `extreme_influence.relative` | `(S(x minus top k) − S(x)) / abs(S(x))` | dimensionless | any | **The headline.** `−0.42` = deleting those days cuts the statistic by 42%, so 42% of it was their doing | Deletion always shrinks a dispersion statistic by roughly `k/n` on its own — read the magnitude, not the sign |
| `PoolStats.tail.extreme_influence` | the above on `apy_change` / `log_return` / `tvl_change` | as field | any | Is this volatility the series, or is it one day? | Cannot see a large day that has not happened yet; a young pool looks robust for that reason. Check `dropped_dates` against `quality.outliers()` — an artifact and a real spike look identical |

---

## 8. Cross-section (`lendstats.metrics.crosssection`)

**Scoped to the configured universe only.** Not a market-wide measurement.

| Metric | Formula | Units | Window | Interpretation | Failure modes |
|---|---|---|---|---|---|
| `covariance_matrix` | `sum((xᵢ−mᵢ)(xⱼ−mⱼ)) / (n−ddof)`, pairwise-complete | input² | any | Co-movement in units, not normalised. **Not a portfolio risk matrix** — see the docstring | Units are the square of the field's (≈1e-6 for rates, ≈1e-8 for NAV returns). Not guaranteed positive semi-definite across ragged histories. **Does not delegate to `DataFrame.cov`**, which silently ignores `ddof` whenever any value is missing — see section 0 |
| `correlation_matrix` | Pearson/Spearman on **daily changes** | `r` | any | Genuine co-movement | Levels would show spurious correlation through a shared rate cycle. Cells below `min_overlap` (30) are `NaN`; pools with different histories rest on different samples |
| `cross_sectional_ranks` | rank per date, 1 = highest | `rank` | per day | Relative standing | Ranked among markets *observed that day*, so the scale is date-dependent |
| `spread_vs_median` | `x_i,t − median_t` | as input | per day | Relative-value **observation**, not a recommendation | Cannot tell compensation-for-risk from mispricing |
| `spread_summary` | current/mean/median/p05/p95, fraction above | as input | any | One pool's standing over time | Depends on universe composition |
| `cross_sectional_dispersion` | `n_markets`, median, std, IQR, range, p05/p95 | as input | per day | Are these pools priced alike | Shrinks mechanically when few markets are observed — plot with `n_markets` |
| `herfindahl` | `Σ s_i²`, `effective_n = 1/HHI` | `fraction` | as-of date | Concentration of *your observed* liquidity | Falls simply by adding markets to your config. 0–1 scale; ×10,000 for the competition-authority scale |

---

## 9. Data quality (`lendstats.metrics.quality`)

Attached to every result. **Read before trusting anything else.**

| Field | Formula | Units | Interpretation | Failure modes |
|---|---|---|---|---|
| `n_obs` | days with ≥1 observed field | `days` | Sample size | — |
| `coverage` | `n_obs / calendar days in window` | `fraction` | A 365-day statistic at 40% coverage is not a 365-day statistic | `NaN` for an empty window |
| `first_obs` / `last_obs` | observed bounds | date | Has this pool lived through a stress period at all | — |
| `stale_days` | days from `last_obs` to window end | `days` | A deprecated or re-keyed pool stops updating silently | — |
| `gaps` | runs longer than `max_staleness_days`, with dates | `days` | Where the holes are, and how to size the yield bias ([methodology §3](methodology.md#3-the-daily-grid-gaps-and-staleness)) | — |
| `n_outliers` / `outlier_dates` | `\|x−median\| > 8 × 1.4826 × MAD` on a centred 30-day window | count, dates | Suspected artifacts, **never dropped silently** | Fat tails ⇒ the detector is slightly eager; a locally constant window flags any deviation; sustained regime shifts are correctly *not* flagged |
| `fields` | per-column non-null counts | count | Shows e.g. complete APY with half-missing utilisation | — |
| `notes` | accumulated warnings | text | Why a number is missing or suspect | — |

There is deliberately **no single `usable` flag** — see
[methodology §13](methodology.md#13-data-quality-and-outliers).

---

## 10. `describe()` column map

`PoolPanel.describe()` returns one row per market. Columns, in order:

| Group | Columns |
|---|---|
| Identity | `key` (index), `protocol_slug`, `chain`, `asset`, `reserve_model` |
| **Provenance** | `granularity`, `is_approximation` |
| `yield` | `realized_yield_7d`, `realized_yield_30d`, `realized_yield_90d`, `realized_yield_180d`, `realized_yield_365d`, `realized_yield_full`, `realized_yield_total_30d`, `arithmetic_mean_apy`, `geometric_mean_apy`, `mean_gap`, `realized_minus_quoted_30d`, `realized_minus_quoted_90d`, `realized_yield_30d_ex_outliers`, `arithmetic_mean_apy_ex_outliers` |
| `stability` | `rate_vol_bps_per_day`, `rate_vol_annualised_bps`, `rate_vol_mean_abs_bps`, `rate_vol_bps_per_day_ex_outliers`, `return_vol_annualised`, `ar1_phi`, `ar1_r_squared`, `apy_half_life_days`, `apy_long_run_mean`, `yield_drawdown_max_abs`, `yield_drawdown_max_rel`, `yield_drawdown_trough_date`, `yield_drawdown_days_to_recovery`, `apy_acf_lag1`, `apy_acf_lag7`, `apy_acf_lag30` |
| `composition` | `reward_share_current`, `reward_share_mean`, `reward_share_trend_per_day`, `reward_days_positive`, `emission_half_life_days`, `emission_decay_r_squared`, `emission_fit_reliable`, `emission_note`, `base_floor_p05`, `base_floor_p25`, `base_floor_p50`, `base_apy_current` |
| `utilization` **G** | `utilisation_current`, `utilisation_mean`, `utilisation_p05`, `utilisation_p50`, `utilisation_p95`, `utilisation_max`, `utilisation_change_std`, `utilisation_apy_pearson`, `utilisation_apy_spearman`, `utilisation_apy_rolling90_min`, `utilisation_spikes_95_n`, `utilisation_spikes_95_median_days`, `utilisation_spikes_95_max_days`, `utilisation_frac_above_9`, `utilisation_longest_run_above_9`, `utilisation_frac_above_95`, `utilisation_longest_run_above_95`, `utilisation_frac_above_98`, `utilisation_longest_run_above_98` |
| `liquidity` | `available_usd_current`, `available_usd_min`, `available_usd_min_date`, `available_usd_p05`, `available_usd_p50`, `tvl_growth_30d`, `tvl_growth_365d`, `tvl_max_drawdown`, `tvl_worst_1d_outflow`, `tvl_worst_7d_outflow`, `reflexivity_contemporaneous`, `reflexivity_direction`; with `notional_usd`: `position_notional_usd`, `position_coverage_current`, `position_coverage_p95`, `position_coverage_max`, `position_days_above_0.25`, `position_days_above_0.5`, `position_days_above_1` |
| `tail` | `apy_change_var_95`, `apy_change_cvar_95`, `apy_change_var_99`, `apy_change_cvar_99`, `fwd_yield_30d_var_95`, `fwd_yield_30d_cvar_95`, `fwd_yield_30d_n_tail_95`, `fwd_yield_30d_var_99`, `fwd_yield_30d_cvar_99`, `fwd_yield_30d_n_tail_99`, `growth_top10_share`, `growth_top10_ratio`, `rate_vol_worst_day_influence` |
| `crosssection` | `spread_vs_median_current`, `spread_vs_median_mean`, `spread_fraction_above_median`, `universe_size`, `rank_stability_7d`, `rank_stability_30d`, `rank_stability_90d`, `rank_fragility_current`, `rank_fragility_mean` |
| Quality (always) | `quality_n_obs`, `quality_coverage`, `quality_first_obs`, `quality_last_obs`, `quality_stale_days`, `quality_n_gaps`, `quality_max_gap_days`, `quality_n_outliers`, `note` |

Threshold suffixes drop the leading `0.`: `utilisation_frac_above_9` is the 0.90
threshold, `_95` is 0.95, `_98` is 0.98. Position-coverage suffixes keep the ratio as
written (`position_days_above_0.25`).

Select groups with `describe(families=[...])`; identity, provenance and quality
columns are always present.
