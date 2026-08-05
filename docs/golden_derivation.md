# Golden-file derivation

The golden tests in `tests/test_golden.py` come in two parts. This document derives
Part A by hand so that a failing assertion tells you *which identity broke*, and
explains what Part B protects.

---

## Part A — a 90-day pool solvable in closed form

The synthetic pool is constructed so that every metric has an exact analytic value.

```
days   1–45 : apy_base = 4%,   net = 20e6, borrowed = 80e6   ->  U = 0.80
days  46–90 : apy_base = 8%,   net =  5e6, borrowed = 95e6   ->  U = 0.95
all days    : apy_reward = 10% · exp(−ln2/30 · t),  t = 0..89
```

`N = 90`, `H = 45`, day-count basis 365.

### A.1 Arithmetic mean APY

45 days at 4% and 45 at 8%:

```
mean = (45·0.04 + 45·0.08) / 90 = 0.06
```

### A.2 Geometric mean APY

```
geometric = exp( (45·ln 1.04 + 45·ln 1.08) / 90 ) − 1
          = exp( (45·0.0392207 + 45·0.0769610) / 90 ) − 1
          = exp( 0.0580909 ) − 1
          = 0.0598113…
```

Strictly below the arithmetic mean, as Jensen requires.

### A.3 Mean gap

```
gap = 0.06 − 0.0598113… = 1.88696e-4  ≈ 1.9 bps
```

Cross-check against the second-order approximation `Var / (2(1+mean))`. The population
variance of a two-point 4%/8% distribution is `0.02² = 4e-4`, so

```
4e-4 / (2 · 1.06) = 1.886792e-4
```

which agrees to within 0.01% — the test asserts agreement to 2%.

### A.4 NAV and realised yield

`NAV_t` compounds only factors from days strictly before `t`
([methodology §2](methodology.md#2-the-nav-index)), so `NAV_90` uses 89 factors: 45 at
4% and 44 at 8%.

```
NAV_90 = 1.04^(45/365) · 1.08^(44/365)
       = e^(45·0.0392207/365) · e^(44·0.0769610/365)
       = e^0.00483584 · e^0.00927733
       = e^0.01411317
       = 1.0142130…
```

Annualised over the 89 elapsed days:

```
realised = NAV_90^(365/89) − 1 = 1.0142130^4.101124 − 1 = 0.0595866…
```

Slightly below the geometric mean of all 90 quotes, because the final (8%) quote never
accrues — exactly the non-anticipating property the construction is designed to give.

### A.5 Rate volatility

The 89 daily differences are 88 zeros and one `+0.04` (day 46).

```
mean     = 0.04 / 89 = 4.49438e-4
variance = [ (0.04 − mean)² + 88·mean² ] / 88
         = [ 1.564246e-3 + 1.777555e-5 ] / 88
         = 1.797752e-5
sd       = 4.239991e-3  ->  42.3999 bps/day
```

Also exact: `max_abs_change = 400 bps`, `mean_abs_change = 0.04/89 = 4.49 bps`.

### A.6 Return volatility

Daily log returns are `ln(1.04)/365 = 1.07454e-4` on 45 days and
`ln(1.08)/365 = 2.10852e-4` on 44 — a spread of 1.03398e-4. Annualised:

```
sd(log returns) = 5.19887e-5   ->   × √365 = 9.93243e-4  ≈ 9.9 bps / year
```

Under ten basis points a year of "return volatility" against 42 bps **per day** of
rate volatility. This single comparison is the clearest statement of why the library
reports both ([methodology §5](methodology.md#5-two-volatilities)).

### A.7 Emission half-life

`log(apy_reward_t) = ln(0.10) − (ln2/30)·t` is exactly linear, so the OLS fit is exact:

```
slope     = −ln2/30 = −0.0231049 per day
half_life = −ln2 / slope = 30 days exactly
R²        = 1
```

The 90-day extrapolation is `0.10 · exp(−ln2/30 · (89 + 90))`.

### A.8 Reward share at the endpoints

```
day 1  : 0.10 / (0.04 + 0.10) = 5/7 = 0.714286
day 90 : reward = 0.10·exp(−ln2/30·89) = 1.279217e-2
         share  = 1.279217e-2 / (0.08 + 1.279217e-2) = 0.137858
```

### A.9 Base-floor percentiles

The sorted 90-value sample is 45 copies of 0.04 followed by 45 copies of 0.08.
`pandas` uses linear interpolation between order statistics at position `q·(n−1)`:

| q | position | value |
|---|---|---|
| 0.05 | 4.45 | 0.04 |
| 0.25 | 22.25 | 0.04 |
| 0.50 | 44.5 | midpoint of 0.04 and 0.08 = **0.06** |

### A.10 Utilisation

```
first half : 80 / (20 + 80)  = 0.80
second half: 95 / (5 + 95)   = 0.95
mean       = 0.875
p50        = 0.875   (midpoint of the two levels, by the same interpolation rule)
```

`time_above(0.90)`: exactly the second half, as one unbroken run —
`fraction = 0.5`, `n_days = 45`, `longest_run_days = 45`, `n_excursions = 1`.
`time_above(0.98)`: `n_days = 0`.

### A.11 Utilisation–APY correlation

Both series are the *same* two-level step function (low for 45 days, high for 45).
A Pearson correlation between two identically-shaped step functions is exactly 1, and
so is the Spearman. This is the sanity check that the correlation machinery is wired
to the right columns.

### A.12 TVL dynamics

Net TVL falls 20e6 → 5e6 on day 46:

```
worst 1-day outflow = 5/20 − 1 = −0.75
worst 7-day outflow = −0.75    (the cliff dominates any 7-day window containing it)
max drawdown        = −0.75
```

### A.13 Position coverage for a $5m position

```
first half : 5e6 / 20e6 = 0.25
second half: 5e6 /  5e6 = 1.00
median     = 0.625       (midpoint, same interpolation rule)
max        = 1.00
days above 0.25 = 45,  days above 0.99 = 45
```

A ratio of 1.00 means the position was the entire withdrawable balance: a full exit was
arithmetically impossible without a borrower repaying first.

---

## Part B — regression snapshot on real data

`tests/golden/describe_90d.json` is a checked-in snapshot of
`PoolPanel.describe(notional_usd=1_000_000)` over a fixed 90-day window
(`2026-01-01` … `2026-03-31`) of the frozen fixtures in `tests/fixtures/`.

The window is chosen so that **all seven markets are 100% covered**, including the
two isolated-market pools, which listed most recently. A window predating a market
makes its whole row `NaN` and guards nothing.

It exists to catch *unintended* changes to any metric on real data — the case that
closed forms cannot cover, because real series have gaps, artifacts and ragged
histories.

**A failure here is not automatically a bug.** It means a number moved. The procedure:

1. Read the assertion message — it names the market and the column.
2. Decide whether the change is intended.
3. Only then regenerate:

```bash
python scripts/write_golden.py
```

The snapshot is built from the frozen fixtures with no network, so regeneration is
reproducible and cannot silently absorb upstream data changes. To refresh the
fixtures themselves (a separate, deliberate act that *does* hit the network):

```bash
python scripts/capture_fixtures.py --days 900
```

Fixtures are real responses with rows and keys removed — structural subsetting only.
No value is rounded, rescaled, smoothed or synthesised, so a test passing against a
fixture is evidence about real data.
