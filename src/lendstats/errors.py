"""Typed exception hierarchy.

All exceptions raised deliberately by ``lendstats`` derive from
:class:`LendstatsError`, so a caller can wrap the whole library in a single
``except`` without swallowing genuine programming errors.

Hierarchy
---------
::

    LendstatsError
    +-- ConfigError          malformed / contradictory universe configuration
    +-- InsufficientDataError raised only where a caller explicitly opts out of NaN
    +-- SourceError          anything originating from an upstream data source
        +-- RateLimitError   HTTP 429, retries exhausted
        +-- PaidTierError    HTTP 402, endpoint requires a paid DefiLlama plan
        +-- NotFoundError    HTTP 404, unknown pool id or protocol slug
        +-- SchemaError      response parsed but did not match the expected shape
        +-- CacheMissError   offline mode requested and the cache is cold
"""

from __future__ import annotations

from .constants import FREE_ENDPOINTS_HELP

__all__ = [
    "CacheMissError",
    "ConfigError",
    "InsufficientDataError",
    "LendstatsError",
    "NotFoundError",
    "PaidTierError",
    "RateLimitError",
    "SchemaError",
    "SourceError",
]


class LendstatsError(Exception):
    """Base class for every error raised deliberately by ``lendstats``."""


class ConfigError(LendstatsError):
    """The universe configuration is malformed, duplicated, or self-contradictory."""


class InsufficientDataError(LendstatsError):
    """Not enough observations to compute a statistic.

    Metric functions return ``NaN`` rather than raising by default. This is raised
    only by callers that explicitly request strict behaviour via ``strict=True``.
    """


class SourceError(LendstatsError):
    """An upstream data source failed or returned something unusable."""

    def __init__(self, message: str, *, url: str | None = None) -> None:
        self.url = url
        super().__init__(f"{message} (url={url})" if url else message)


class RateLimitError(SourceError):
    """The source returned HTTP 429 and the retry budget was exhausted."""


class PaidTierError(SourceError):
    """The source returned HTTP 402: the endpoint requires a paid DefiLlama plan.

    ``lendstats`` is a free-tier-only library. If you see this, you (or a patch to
    this library) called an endpoint outside the supported set.
    """

    def __init__(self, message: str = "", *, url: str | None = None) -> None:
        base = message or "DefiLlama returned HTTP 402 (payment required)."
        super().__init__(f"{base} {FREE_ENDPOINTS_HELP}", url=url)


class NotFoundError(SourceError):
    """The source returned HTTP 404: unknown pool id or protocol slug."""


class SchemaError(SourceError):
    """The response was retrieved and decoded but did not match the expected shape."""


class CacheMissError(SourceError):
    """Offline mode was requested but the requested payload is not cached."""
