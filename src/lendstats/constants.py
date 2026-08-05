"""Module-level conventions and constants.

Every number in ``lendstats`` that depends on a convention (day count, annualisation
factor, staleness tolerance) resolves to a constant defined here, so that the
conventions can be audited in one place rather than rediscovered per call site.

Notes
-----
**Day count.** ``DAYS_PER_YEAR = 365``. DefiLlama's ``apyBase`` / ``apyReward``
fields are quoted by the upstream protocol adapters as *annual percentage yield*
using a 365-day calendar year (Aave, Compound, Morpho and Euler all compound per
second against a 365-day year in their on-chain rate maths; the DefiLlama adapters
annualise to the same basis). A 360-day (money-market / ACT/360) convention would
inflate every derived daily factor by a factor of 365/360 ≈ 1.0139 and is therefore
*not* used. The constant is exposed so a caller can reason about the choice, but it
is deliberately not a runtime parameter: mixing day counts inside one panel would
make cross-sectional statistics incoherent.

**Leap years.** No ACT/ACT handling. A 366-day year introduces a
0.27% relative error in annualisation, which is an order of magnitude below the
sampling error of the underlying series and far below the granularity error
documented in :mod:`lendstats.metrics.utilization`.
"""

from __future__ import annotations

from typing import Final, Literal

#: Day-count basis for all annualisation and de-annualisation. See module docstring.
DAYS_PER_YEAR: Final[int] = 365

#: Annualisation factor for a standard deviation of *daily* observations.
#: sigma_annual = sigma_daily * sqrt(DAYS_PER_YEAR)
VOL_ANNUALISATION: Final[float] = float(DAYS_PER_YEAR) ** 0.5

#: Basis points per unit (1.0 == 10_000 bps).
BPS_PER_UNIT: Final[int] = 10_000

#: Default maximum number of consecutive missing days that may be forward-filled
#: before the series is emitted as ``NaN`` and the gap recorded in the quality report.
DEFAULT_MAX_STALENESS_DAYS: Final[int] = 3

#: Default trailing windows (in days) used by the summary / ``describe`` layer.
DEFAULT_WINDOWS: Final[tuple[int, ...]] = (7, 30, 90, 180, 365)

#: Default utilisation thresholds for time-above-threshold and spike-recovery stats.
DEFAULT_UTILISATION_THRESHOLDS: Final[tuple[float, ...]] = (0.90, 0.95, 0.98)

#: Default position-coverage thresholds (position / available liquidity).
DEFAULT_COVERAGE_THRESHOLDS: Final[tuple[float, ...]] = (0.25, 0.50, 1.00)

#: Default tail probabilities for VaR / CVaR.
DEFAULT_TAIL_LEVELS: Final[tuple[float, ...]] = (0.95, 0.99)

#: Default autocorrelation lags reported by the persistence metrics.
DEFAULT_ACF_LAGS: Final[tuple[int, ...]] = (1, 7, 30)

#: Default forward horizons (days) for rank-stability statistics.
DEFAULT_RANK_HORIZONS: Final[tuple[int, ...]] = (7, 30, 90)

#: Default number of median-absolute-deviations beyond which an APY observation is
#: flagged as a suspected artifact rather than a real rate move.
DEFAULT_MAD_THRESHOLD: Final[float] = 8.0

#: Rolling window (days) for the median used by the MAD outlier detector.
DEFAULT_MAD_WINDOW: Final[int] = 30

#: Minimum number of finite observations required before a statistic is reported
#: at all. Below this the metric returns NaN with a populated quality report.
MIN_OBS_FOR_STATISTIC: Final[int] = 3

#: Starting value of every synthetic NAV index.
NAV_BASE_VALUE: Final[float] = 1.0

#: Compounding conventions accepted by :func:`lendstats.nav.nav_index`.
Compounding = Literal["apy", "apr"]

#: Granularity labels attached to every metric result. ``"pool"`` means the input
#: series is measured at the level of the pool being reported. The aggregate label
#: means the input was reconstructed at protocol x chain x asset level and is
#: therefore coarser than the pool. See :mod:`lendstats.metrics.base`.
Granularity = Literal["pool", "protocol_chain_asset_aggregate"]

#: Free DefiLlama endpoints this library is permitted to call. Any other endpoint
#: (in particular ``/chartLendBorrow``) is paid-tier and out of scope.
YIELDS_CHART_URL: Final[str] = "https://yields.llama.fi/chart/{pool_id}"
PROTOCOL_TVL_URL: Final[str] = "https://api.llama.fi/protocol/{slug}"

#: Human-readable list of the permitted endpoints, used in error messages.
FREE_ENDPOINTS_HELP: Final[str] = (
    "lendstats only uses the two free DefiLlama endpoints: "
    "GET https://yields.llama.fi/chart/{pool_id} and "
    "GET https://api.llama.fi/protocol/{slug}. "
    "Paid-tier endpoints (e.g. /chartLendBorrow) are out of scope by design; "
    "utilisation is reconstructed from protocol TVL instead."
)
