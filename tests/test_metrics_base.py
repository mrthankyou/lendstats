"""Result plumbing and numeric guards in :mod:`lendstats.metrics.base`."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from lendstats.metrics.base import (
    POOL_LEVEL,
    MetricResult,
    Provenance,
    as_float,
    as_int,
    as_timestamp,
    enough,
    finite,
    is_degenerate,
    nan_if_insufficient,
    to_jsonable,
)

# ------------------------------------------------------------------ serialising


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        (True, True),
        (3, 3),
        (2.5, 2.5),
        (float("nan"), None),
        (float("inf"), None),
        (np.float64(1.5), 1.5),
        (np.int64(7), 7),
        (pd.NaT, None),
        ({"a": 1}, {"a": 1}),
        ([1, 2], [1, 2]),
        ((1, 2), [1, 2]),
    ],
)
def test_to_jsonable_scalars(value: object, expected: object) -> None:
    assert to_jsonable(value) == expected


def test_to_jsonable_dates_become_iso_strings() -> None:
    assert to_jsonable(pd.Timestamp("2024-03-01")).startswith("2024-03-01")
    assert to_jsonable(dt.date(2024, 3, 1)) == "2024-03-01"


def test_to_jsonable_pandas_containers() -> None:
    series = pd.Series([1.0, np.nan], index=["a", "b"])
    assert to_jsonable(series) == {"a": 1.0, "b": None}

    frame = pd.DataFrame({"x": [1.0]}, index=pd.to_datetime(["2024-01-01"]))
    rows = to_jsonable(frame)
    assert isinstance(rows, list) and rows[0]["x"] == 1.0

    assert to_jsonable(pd.Index([1, 2])) == [1, 2]
    assert to_jsonable(np.array([1.0, 2.0])) == [1.0, 2.0]


def test_to_jsonable_falls_back_to_str() -> None:
    class Opaque:
        def __str__(self) -> str:
            return "opaque"

    assert to_jsonable(Opaque()) == "opaque"


def test_result_mixin_round_trips_through_json() -> None:
    result = MetricResult(
        name="realized_yield_30d",
        value=float("nan"),
        units="decimal_annualised",
        window_days=30,
        provenance=Provenance.aggregate(),
        n_obs=0,
        detail={"threshold": 0.95, "date": pd.Timestamp("2024-01-01")},
    )
    payload = json.loads(result.to_json())
    assert payload["value"] is None  # NaN is encoded as null, never as NaN
    assert payload["provenance"]["is_approximation"] is True
    assert result.granularity == "protocol_chain_asset_aggregate"
    assert result.is_approximation is True


def test_pool_level_provenance_defaults() -> None:
    assert POOL_LEVEL.granularity == "pool"
    assert POOL_LEVEL.is_approximation is False
    assert Provenance.aggregate("custom").note == "custom"


# ---------------------------------------------------------------- coercion


@pytest.mark.parametrize(("value", "expected"), [(1, 1.0), ("2.5", 2.5), (np.float64(3.0), 3.0)])
def test_as_float_converts(value: object, expected: float) -> None:
    assert as_float(value) == pytest.approx(expected)


@pytest.mark.parametrize("value", [None, "abc", object(), [1]])
def test_as_float_returns_nan_rather_than_raising(value: object) -> None:
    assert np.isnan(as_float(value))


def test_as_int_converts_and_falls_back() -> None:
    assert as_int(3.7) == 3
    assert as_int("nope", default=-1) == -1
    assert as_int(None) == 0


def test_as_timestamp_converts_and_falls_back() -> None:
    assert as_timestamp("2024-01-01") == pd.Timestamp("2024-01-01")
    assert as_timestamp(None) is None
    assert as_timestamp(pd.NaT) is None
    assert as_timestamp(object()) is None


# ------------------------------------------------------------------- guards


def test_finite_drops_nan_and_infinities_and_keeps_the_index() -> None:
    series = pd.Series([1.0, np.nan, np.inf, -np.inf, 2.0], index=list("abcde"))
    clean = finite(series)
    assert clean.tolist() == [1.0, 2.0]
    assert clean.index.tolist() == ["a", "e"]


def test_finite_accepts_a_plain_iterable() -> None:
    assert finite([1.0, float("nan"), 3.0]).tolist() == [1.0, 3.0]


def test_enough_counts_only_finite_values() -> None:
    assert enough(pd.Series([1.0, 2.0, 3.0]))
    assert not enough(pd.Series([1.0, np.nan, np.nan]))
    assert enough(pd.Series([1.0, 2.0]), minimum=2)


def test_nan_if_insufficient_returns_none_below_the_floor() -> None:
    assert nan_if_insufficient(pd.Series([1.0, 2.0])) is None
    clean = nan_if_insufficient(pd.Series([1.0, 2.0, 3.0]))
    assert clean is not None and len(clean) == 3


def test_is_degenerate_tolerates_floating_point_dust() -> None:
    """The reason ``std() == 0`` is not used anywhere in the library."""
    constant = pd.Series([0.05] * 100)
    assert float(constant.diff().dropna().std()) == pytest.approx(0.0)
    assert is_degenerate(constant)
    # A mathematically constant series can have a non-zero computed std.
    dusty = pd.Series([0.1 + 1e-17 * i for i in range(50)])
    assert is_degenerate(dusty)
    assert not is_degenerate(pd.Series([0.05, 0.06, 0.07]))
    assert is_degenerate(pd.Series([1.0]))
    assert is_degenerate(np.array([np.nan, np.nan]))
