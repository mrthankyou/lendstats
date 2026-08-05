"""lendstats - descriptive statistics for stablecoin lending markets.

``lendstats`` turns DefiLlama's **free** public API into a rigorous descriptive
statistics layer for stablecoin lending pools. It is a **measurement tool, not a
decision tool**: it computes and reports statistics, with their assumptions and
their error bounds attached. It does not allocate capital, optimise portfolios,
backtest strategies, produce composite risk scores, or recommend anything.

Start here
----------
Three things are worth reading before the API:

1. :mod:`lendstats.nav` - why an APY series is not a price series, and what the
   library builds instead. Every statistic depends on this.
2. :mod:`lendstats.metrics.utilization` - the granularity caveat. Utilisation is
   reconstructed at protocol x chain x asset level, which for isolated-market
   protocols (Morpho Blue, Euler v2) is coarser than the pool being reported.
3. :mod:`lendstats.metrics.quality` - what makes a number trustworthy here, and how
   an untrustworthy one is signalled (``NaN`` plus a populated report, never a
   confident-looking guess).

Two API layers
--------------
**Pure functions** - importable, testable, dependency-free::

    from lendstats.metrics.stability import apy_half_life, yield_drawdown
    from lendstats.metrics.composition import emission_half_life

    hl = apy_half_life(apy_series)

**Objects** - for exploratory work::

    from lendstats import Universe

    u     = Universe.from_config("configs/universe.yaml")
    panel = u.load(start="2023-01-01")

    summary = panel.describe()                                   # tidy DataFrame
    summary = panel.describe(families=["yield", "stability"])

    pool = panel["aave-v3-usdc-ethereum"]
    pool.yield_.realized(window=30)
    pool.stability.half_life()
    pool.utilization.time_above(0.95)
    pool.quality.report()

    panel.cross.correlation(field="apy_base", method="spearman")
    panel.stress.compare("usdc_depeg_2023_03")

Map of the package
------------------
:mod:`lendstats.config`
    Pydantic models for the universe YAML: markets, stress windows, panel/HTTP/cache
    options.
:mod:`lendstats.client`
    The only module that talks to the network. Two free endpoints, nothing else.
:mod:`lendstats.cache`
    Parquet cache with provenance sidecars; makes offline operation possible.
:mod:`lendstats.errors`
    Typed exception hierarchy rooted at :class:`~lendstats.errors.LendstatsError`.
:mod:`lendstats.nav`
    Rate-to-index conversion, daily grid construction, gap handling.
:mod:`lendstats.pooldata`
    Per-pool panel construction: fetch, align, reconstruct, index, score quality.
:mod:`lendstats.metrics`
    All the statistics, as pure functions. See its docstring for the module map.
    :mod:`lendstats.metrics.descriptive` is the plain layer - mean, variance,
    standard deviation, skew - with an explicit sample/population ``ddof``.
:mod:`lendstats.panel`
    :class:`~lendstats.panel.PoolStats`, :class:`~lendstats.panel.PoolPanel` and the
    family accessors.
:mod:`lendstats.universe`
    :class:`~lendstats.universe.Universe` - the entry point.
:mod:`lendstats.validate`
    Measures the utilisation reconstruction against ground truth you supply. This is
    how the library earns trust in its own approximation.
:mod:`lendstats.cli`
    ``lendstats describe`` and friends.
:mod:`lendstats.viz`
    Optional plotting helpers (``pip install lendstats[viz]``). Never imported by
    the core.

Full documentation: ``docs/methodology.md`` (formulas, assumptions, error analysis)
and ``docs/metrics.md`` (a reference table of every metric).
"""

from __future__ import annotations

from .cache import ParquetCache
from .client import DefiLlamaClient, Fetched, FetchMeta
from .config import (
    CacheConfig,
    HttpConfig,
    MarketConfig,
    PanelOptions,
    StressWindow,
    UniverseConfig,
)
from .errors import (
    CacheMissError,
    ConfigError,
    InsufficientDataError,
    LendstatsError,
    NotFoundError,
    PaidTierError,
    RateLimitError,
    SchemaError,
    SourceError,
)
from .metrics.base import MetricResult, Provenance
from .metrics.descriptive import DescriptiveStats, describe_series
from .metrics.quality import QualityReport
from .nav import daily_factor, log_returns, nav_index, to_daily_grid
from .panel import FAMILIES, PoolPanel, PoolStats
from .pooldata import PoolData, build_pool_data
from .universe import Universe

__version__ = "0.2.0"

__all__ = [
    "FAMILIES",
    "CacheConfig",
    "CacheMissError",
    "ConfigError",
    "DefiLlamaClient",
    "DescriptiveStats",
    "FetchMeta",
    "Fetched",
    "HttpConfig",
    "InsufficientDataError",
    "LendstatsError",
    "MarketConfig",
    "MetricResult",
    "NotFoundError",
    "PaidTierError",
    "PanelOptions",
    "ParquetCache",
    "PoolData",
    "PoolPanel",
    "PoolStats",
    "Provenance",
    "QualityReport",
    "RateLimitError",
    "SchemaError",
    "SourceError",
    "StressWindow",
    "Universe",
    "UniverseConfig",
    "__version__",
    "build_pool_data",
    "daily_factor",
    "describe_series",
    "log_returns",
    "nav_index",
    "to_daily_grid",
]
