"""Universe configuration: pydantic v2 models plus YAML loading.

The configuration pins the universe by DefiLlama **pool UUID** and **protocol
slug**. Nothing is discovered at runtime: a pool that is not in the config is not
in the universe, and a metric can never silently change because DefiLlama
re-ranked or renamed something upstream.

Validation is deliberately strict (``extra="forbid"``): an unknown key is a
configuration bug, not a forward-compatibility feature.

Examples
--------
>>> from lendstats.config import UniverseConfig
>>> cfg = UniverseConfig.from_yaml("configs/universe.yaml")  # doctest: +SKIP
>>> cfg.market("aave-v3-usdc-ethereum").granularity           # doctest: +SKIP
'pool'
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .constants import (
    DEFAULT_COVERAGE_THRESHOLDS,
    DEFAULT_MAD_THRESHOLD,
    DEFAULT_MAD_WINDOW,
    DEFAULT_MAX_STALENESS_DAYS,
    DEFAULT_UTILISATION_THRESHOLDS,
    Compounding,
    Granularity,
)
from .errors import ConfigError

__all__ = [
    "CacheConfig",
    "HttpConfig",
    "MarketConfig",
    "PanelOptions",
    "StressWindow",
    "UniverseConfig",
]

ReserveModel = Literal["single", "isolated"]

_KeyStr = Annotated[str, Field(min_length=1, max_length=128, pattern=r"^[a-z0-9][a-z0-9._-]*$")]


class _Strict(BaseModel):
    """Base model: forbid unknown fields, forbid mutation after construction."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class MarketConfig(_Strict):
    """One stablecoin lending pool, pinned by DefiLlama identifiers.

    Attributes
    ----------
    key
        Stable, human-readable identifier used everywhere in the public API. Lower
        case, alphanumeric plus ``.-_``. Chosen by you, never by DefiLlama, so that
        renaming upstream cannot break your saved outputs.
    pool_id
        DefiLlama yields pool UUID, the ``{pool_id}`` in
        ``https://yields.llama.fi/chart/{pool_id}``. Must parse as a UUID.
    protocol_slug
        DefiLlama protocol slug, the ``{slug}`` in
        ``https://api.llama.fi/protocol/{slug}``.
    chain
        Chain name **exactly as DefiLlama spells it** inside ``chainTvls``
        (e.g. ``"Ethereum"``, ``"Arbitrum"``, ``"Base"``). Case-sensitive upstream.
    asset
        Stablecoin symbol. Only stablecoins are in scope; see
        :attr:`UniverseConfig.allowed_assets`.
    token_symbol
        Symbol to look up inside the protocol document's ``tokensInUsd`` maps, when
        it differs from :attr:`asset` (some adapters report a wrapped or receipt
        symbol). Defaults to :attr:`asset`. Setting this to ``"__total__"`` uses the
        section aggregate instead of a per-token series, which widens the
        granularity caveat from *asset* to *all assets on the chain* - do that only
        for single-asset deployments.
    reserve_model
        ``"single"`` for one shared reserve per asset (Aave v3, Compound v3, Fluid):
        the protocol-level supply/borrow reconstruction is a close proxy for the pool.
        ``"isolated"`` for per-market vaults (Morpho Blue, Euler v2): the
        reconstruction is an *aggregate across isolated markets* and therefore
        strictly coarser than this pool. This flag drives
        :attr:`granularity` and :attr:`is_approximation`, which are propagated onto
        every utilisation-derived metric result.
    notes
        Free-text provenance for humans. Never parsed.
    """

    key: _KeyStr
    pool_id: str
    protocol_slug: Annotated[str, Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9.\-]*$")]
    chain: Annotated[str, Field(min_length=1)]
    asset: Annotated[str, Field(min_length=1)]
    token_symbol: str | None = None
    reserve_model: ReserveModel = "single"
    notes: str | None = None

    @field_validator("pool_id")
    @classmethod
    def _validate_uuid(cls, value: str) -> str:
        """Require a well-formed UUID and normalise it to canonical lowercase form."""
        try:
            return str(UUID(value))
        except (ValueError, AttributeError, TypeError) as exc:
            raise ValueError(
                f"pool_id {value!r} is not a valid DefiLlama pool UUID. "
                "Find it in the URL of the pool page on defillama.com/yields."
            ) from exc

    @property
    def granularity(self) -> Granularity:
        """Granularity of the *utilisation reconstruction* for this market.

        Returns
        -------
        {'pool', 'protocol_chain_asset_aggregate'}
            ``"pool"`` when :attr:`reserve_model` is ``"single"``, otherwise the
            aggregate label.

        Notes
        -----
        This describes the supply/borrow decomposition only. Yield, stability,
        composition and liquidity metrics are read from the per-pool yields chart
        and are always pool-level regardless of this flag.
        """
        return "pool" if self.reserve_model == "single" else "protocol_chain_asset_aggregate"

    @property
    def is_approximation(self) -> bool:
        """Whether utilisation-derived metrics for this market are approximations."""
        return self.reserve_model == "isolated"

    @property
    def borrowed_key(self) -> str:
        """Key inside ``chainTvls`` holding the borrowed series for this market."""
        return f"{self.chain}-borrowed"

    @property
    def tvl_token_symbol(self) -> str:
        """Token symbol used to slice the protocol TVL document for this market."""
        return self.token_symbol or self.asset


class StressWindow(_Strict):
    """A labelled historical date range for pre / during / post comparison.

    Warnings
    --------
    The shipped defaults are a *convenience*, not an authoritative event taxonomy.
    Edit them. The pre/post padding is symmetric and defaults to the length of the
    window itself unless ``pad_days`` is given.
    """

    key: _KeyStr
    label: Annotated[str, Field(min_length=1)]
    start: dt.date
    end: dt.date
    pad_days: Annotated[int, Field(ge=1, le=365)] | None = None
    notes: str | None = None

    @model_validator(mode="after")
    def _check_order(self) -> StressWindow:
        if self.end < self.start:
            raise ValueError(f"stress window {self.key!r}: end {self.end} precedes start")
        return self

    @property
    def padding(self) -> int:
        """Number of days of pre-window and post-window context to compare against."""
        if self.pad_days is not None:
            return self.pad_days
        return max((self.end - self.start).days + 1, 1)


class HttpConfig(_Strict):
    """HTTP transport behaviour.

    Attributes
    ----------
    timeout_s
        Per-request timeout in seconds.
    max_attempts
        Total attempts (not retries) per request. Only ``429`` and ``5xx`` are
        retried; every other ``4xx`` fails immediately.
    backoff_initial_s, backoff_max_s, backoff_jitter_s
        Bounded exponential backoff: attempt *n* waits
        ``min(initial * 2**(n-1), max) + U(0, jitter)`` seconds.
    min_interval_s
        Client-side pacing floor between two requests, so a cold run over a
        multi-market universe does not trip the public rate limit.
    user_agent
        Sent on every request. Be a good citizen of a free API.
    """

    timeout_s: Annotated[float, Field(gt=0, le=300)] = 30.0
    max_attempts: Annotated[int, Field(ge=1, le=10)] = 5
    backoff_initial_s: Annotated[float, Field(gt=0, le=60)] = 1.0
    backoff_max_s: Annotated[float, Field(gt=0, le=600)] = 30.0
    backoff_jitter_s: Annotated[float, Field(ge=0, le=60)] = 0.5
    min_interval_s: Annotated[float, Field(ge=0, le=60)] = 0.25
    user_agent: str = "lendstats/0.2 (+https://github.com/mrthankyou/lendstats)"


class CacheConfig(_Strict):
    """Parquet cache behaviour.

    Attributes
    ----------
    directory
        Root of the on-disk cache. ``~`` is expanded.
    enabled
        When ``False`` nothing is read from or written to disk; the in-process
        memo still applies.
    ttl_hours
        Age beyond which a cached payload is considered stale and refetched.
        ``None`` means never expire, which is what you want for reproducible runs.
    offline
        When ``True`` the client never opens a socket. A cache miss raises
        :class:`~lendstats.errors.CacheMissError`.
    """

    directory: Path = Path("~/.cache/lendstats")
    enabled: bool = True
    ttl_hours: Annotated[float, Field(gt=0)] | None = None
    offline: bool = False

    @field_validator("directory")
    @classmethod
    def _expand(cls, value: Path) -> Path:
        return Path(value).expanduser()


class PanelOptions(_Strict):
    """Panel-construction and metric-default options.

    Attributes
    ----------
    compounding
        ``"apy"`` (default) reads quoted rates as annual percentage *yield* and uses
        ``(1 + r)**(1/365)`` per day. ``"apr"`` reads them as simple annual rates and
        uses ``1 + r/365``. DefiLlama publishes APY, so the default is correct; the
        switch exists so the assumption is visible and testable rather than buried.
    max_staleness_days
        Maximum run of missing days that may be forward-filled. Longer runs become
        ``NaN`` and are recorded as gaps in the quality report. Never interpolated.
    mad_threshold, mad_window
        Outlier detector: an APY observation more than ``mad_threshold`` scaled MADs
        from a rolling median of length ``mad_window`` is flagged as a suspected
        artifact. Flagged points are *never* dropped silently.
    utilisation_thresholds, coverage_thresholds
        Defaults for time-above-threshold and position-coverage statistics.
    """

    compounding: Compounding = "apy"
    max_staleness_days: Annotated[int, Field(ge=0, le=90)] = DEFAULT_MAX_STALENESS_DAYS
    mad_threshold: Annotated[float, Field(gt=0)] = DEFAULT_MAD_THRESHOLD
    mad_window: Annotated[int, Field(ge=3, le=365)] = DEFAULT_MAD_WINDOW
    utilisation_thresholds: tuple[float, ...] = DEFAULT_UTILISATION_THRESHOLDS
    coverage_thresholds: tuple[float, ...] = DEFAULT_COVERAGE_THRESHOLDS

    @field_validator("utilisation_thresholds")
    @classmethod
    def _check_utilisation(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or any(not 0.0 < v <= 1.0 for v in value):
            raise ValueError("utilisation_thresholds must be a non-empty subset of (0, 1]")
        return tuple(sorted(value))

    @field_validator("coverage_thresholds")
    @classmethod
    def _check_coverage(cls, value: tuple[float, ...]) -> tuple[float, ...]:
        if not value or any(v <= 0.0 for v in value):
            raise ValueError("coverage_thresholds must be a non-empty set of positive ratios")
        return tuple(sorted(value))


class UniverseConfig(_Strict):
    """The complete, validated universe definition.

    Attributes
    ----------
    markets
        One entry per pool. Keys must be unique; so must ``pool_id``.
    allowed_assets
        Whitelist of in-scope denominations. Stablecoins only, by design: the
        library has no price feed and assumes every series is already USD-valued.
        Adding a non-stablecoin here would silently invalidate that assumption, so
        an unknown asset is a hard error.
    stress_windows
        Labelled historical ranges. User-editable, not authoritative.
    panel, http, cache
        Behavioural options; see the respective models.
    """

    markets: list[MarketConfig] = Field(min_length=1)
    allowed_assets: tuple[str, ...] = ("USDC", "USDT", "DAI", "USDS", "GHO", "PYUSD", "FRAX")
    stress_windows: list[StressWindow] = Field(default_factory=list)
    panel: PanelOptions = Field(default_factory=PanelOptions)
    http: HttpConfig = Field(default_factory=HttpConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)

    @model_validator(mode="after")
    def _check_unique_and_in_scope(self) -> UniverseConfig:
        seen_keys: set[str] = set()
        seen_pools: dict[str, str] = {}
        for market in self.markets:
            if market.key in seen_keys:
                raise ValueError(f"duplicate market key {market.key!r}")
            seen_keys.add(market.key)
            if market.pool_id in seen_pools:
                raise ValueError(
                    f"duplicate pool_id {market.pool_id!r} used by both "
                    f"{seen_pools[market.pool_id]!r} and {market.key!r}"
                )
            seen_pools[market.pool_id] = market.key
            if market.asset.upper() not in {a.upper() for a in self.allowed_assets}:
                raise ValueError(
                    f"market {market.key!r} uses asset {market.asset!r}, which is not in "
                    f"allowed_assets={list(self.allowed_assets)}. lendstats is "
                    "stablecoin-only and has no price feed; add the symbol to "
                    "allowed_assets only if it is USD-denominated."
                )

        window_keys: set[str] = set()
        for window in self.stress_windows:
            if window.key in window_keys:
                raise ValueError(f"duplicate stress window key {window.key!r}")
            window_keys.add(window.key)
        return self

    # ------------------------------------------------------------------ loading

    @classmethod
    def from_yaml(cls, path: str | Path) -> UniverseConfig:
        """Load and validate a universe from a YAML file.

        Parameters
        ----------
        path
            Path to the YAML document. Must contain a top-level mapping with at
            least a ``markets`` list.

        Returns
        -------
        UniverseConfig

        Raises
        ------
        ConfigError
            If the file is missing, is not a mapping, or fails validation. The
            underlying pydantic error is chained and included in the message.
        """
        p = Path(path).expanduser()
        try:
            raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ConfigError(f"universe config not found: {p}") from exc
        except yaml.YAMLError as exc:
            raise ConfigError(f"universe config {p} is not valid YAML: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"universe config {p} must contain a top-level mapping")
        return cls.from_dict(raw, source=str(p))

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, source: str = "<dict>") -> UniverseConfig:
        """Validate an already-decoded configuration mapping.

        Parameters
        ----------
        data
            Decoded configuration.
        source
            Label used in error messages.

        Returns
        -------
        UniverseConfig

        Raises
        ------
        ConfigError
            On any validation failure.
        """
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise ConfigError(f"invalid universe config ({source}):\n{exc}") from exc

    # ------------------------------------------------------------------ lookups

    @property
    def keys(self) -> list[str]:
        """Market keys in configuration order."""
        return [m.key for m in self.markets]

    def market(self, key: str) -> MarketConfig:
        """Return the market with ``key``.

        Raises
        ------
        ConfigError
            If no such market is configured.
        """
        for m in self.markets:
            if m.key == key:
                return m
        raise ConfigError(f"unknown market key {key!r}; configured keys: {self.keys}")

    def stress_window(self, key: str) -> StressWindow:
        """Return the stress window with ``key``.

        Raises
        ------
        ConfigError
            If no such window is configured.
        """
        for w in self.stress_windows:
            if w.key == key:
                return w
        known = [w.key for w in self.stress_windows]
        raise ConfigError(f"unknown stress window {key!r}; configured windows: {known}")
