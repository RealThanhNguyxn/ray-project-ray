"""Unit tests for skipping Delta data files with log statistics."""

import datetime
import math
import sys
from decimal import Decimal
from typing import Any, Dict, List, Sequence

import pyarrow as pa
import pyarrow.dataset as pds
import pytest
from hypothesis import given, strategies as st

from ray.data._internal.datasource_v2.formats.delta.delta_file_pruning import (
    statistics_keep_mask,
)
from ray.data.expressions import Expr, col, lit


def _actions(num_records: Sequence = (10, 10, 10), **stats) -> pa.Table:
    """Add actions for three files, with the given ``min.``/``max.``/
    ``null_count.`` columns."""
    columns = {"path": ["f0", "f1", "f2"], "num_records": pa.array(num_records)}
    for name, values in stats.items():
        columns[name.replace("__", ".")] = values
    return pa.table(columns)


# Three files holding x in [0, 9], [10, 19] and [20, 29].
_INT_ACTIONS = _actions(min__x=[0, 10, 20], max__x=[9, 19, 29])


def _kept(actions: pa.Table, predicate: Expr) -> List[str]:
    keep = statistics_keep_mask(actions, predicate)
    if keep is None:
        return actions["path"].to_pylist()
    return actions.filter(keep)["path"].to_pylist()


@pytest.mark.parametrize(
    "predicate, expected",
    [
        (col("x") > 19, ["f2"]),
        (col("x") >= 19, ["f1", "f2"]),
        (col("x") < 10, ["f0"]),
        (col("x") <= 10, ["f0", "f1"]),
        (col("x") == 15, ["f1"]),
        (col("x") == 100, []),
        # The column on the right.
        (lit(19) < col("x"), ["f2"]),
        (col("x").is_in([5, 25]), ["f0", "f2"]),
        ((col("x") > 5) & (col("x") < 12), ["f0", "f1"]),
        ((col("x") < 5) | (col("x") > 25), ["f0", "f2"]),
        (~(col("x") > 19), ["f0", "f1"]),
        # Nothing a range can rule out.
        (col("x") != 15, ["f0", "f1", "f2"]),
        (col("x").is_null(), ["f0", "f1", "f2"]),
        (col("x").not_in([15]), ["f0", "f1", "f2"]),
        (col("x") > col("y"), ["f0", "f1", "f2"]),
        # An OR side that rules nothing out could match anywhere.
        ((col("x") > 25) | (col("x") != 3), ["f0", "f1", "f2"]),
        # An AND side that rules nothing out leaves the other side's answer.
        ((col("x") > 25) & (col("x") != 3), ["f2"]),
        # No statistics for the column.
        (col("missing") > 5, ["f0", "f1", "f2"]),
        (col("x") == lit(None), ["f0", "f1", "f2"]),
        (col("x").is_in([5, None]), ["f0", "f1", "f2"]),
    ],
    ids=str,
)
def test_int_statistics(predicate, expected):
    assert _kept(_INT_ACTIONS, predicate) == expected


def test_null_statistics_keep_the_file():
    """A file without statistics, or with an all-null column, keeps."""
    actions = _actions(min__x=[0, None, 20], max__x=[9, None, None])

    assert _kept(actions, col("x") > 25) == ["f1", "f2"]
    assert _kept(actions, col("x") < 5) == ["f0", "f1"]


def test_null_counts():
    """``is_null`` skips files without nulls, and a file of only nulls (f1)
    matches no comparison."""
    actions = _actions(
        min__x=[0, None, 20], max__x=[9, None, 29], null_count__x=[0, 10, 3]
    )

    assert _kept(actions, col("x").is_null()) == ["f1", "f2"]
    assert _kept(actions, col("x").is_not_null()) == ["f0", "f2"]
    assert _kept(actions, col("x") > 5) == ["f0", "f2"]


def test_file_without_a_row_count_is_kept():
    actions = _actions(
        num_records=[10, None, 10], min__x=[0, 10, 20], max__x=[9, 19, 29]
    )

    assert _kept(actions, col("x") > 25) == ["f1", "f2"]


def test_empty_add_actions():
    actions = pa.table(
        {"path": pa.array([], pa.string()), "min.x": pa.array([], pa.int64())}
    )

    assert statistics_keep_mask(actions, col("x") > 1) is None


def test_incomparable_literal_keeps_every_file():
    assert _kept(_INT_ACTIONS, col("x") > "abc") == ["f0", "f1", "f2"]


def test_string_statistics_use_only_the_minimum():
    """Writers truncate long strings: a truncated maximum isn't an upper bound,
    but a truncated minimum is still a lower bound."""
    actions = _actions(min__s=["a", "m", "x"], max__s=["c", "o", "z"])

    # Ruled out by the minimum.
    assert _kept(actions, col("s") < "m") == ["f0"]
    # The maximum would rule out f0 and f1, but isn't trusted.
    assert _kept(actions, col("s") > "y") == ["f0", "f1", "f2"]
    assert _kept(actions, col("s") == "b") == ["f0"]


@pytest.mark.parametrize("tz", [None, "UTC"], ids=["timestamp_ntz", "timestamp"])
def test_timestamp_statistics_get_a_millisecond_margin(tz):
    """Spark and Databricks log timestamps cut to milliseconds: f0 holds a row
    at 12:00:00.000500, logged as 12:00:00.000."""
    tzinfo = datetime.timezone.utc if tz else None

    def at(hour: int, micros: int = 0) -> datetime.datetime:
        return datetime.datetime(2024, 1, 1, hour, 0, 0, micros, tzinfo=tzinfo)

    logged = pa.array([at(12), at(13), at(14)], pa.timestamp("us", tz=tz))
    actions = _actions(min__ts=logged, max__ts=logged)

    # The logged maximum alone would rule out f0.
    assert _kept(actions, col("ts") > at(12, 100)) == ["f0", "f1", "f2"]
    assert _kept(actions, col("ts") > at(12, 2000)) == ["f1", "f2"]
    assert _kept(actions, col("ts") < at(12, 500)) == ["f0"]


def _date(day: int) -> datetime.date:
    return datetime.date(2024, 1, day)


@pytest.mark.parametrize(
    "minimums, maximums, value",
    [
        (
            pa.array([_date(1), _date(11), _date(21)], pa.date32()),
            pa.array([_date(9), _date(19), _date(29)], pa.date32()),
            _date(15),
        ),
        (pa.array([0.0, 10.0, 20.0]), pa.array([9.0, 19.0, 29.0]), 15.0),
        (pa.array([False, True, True]), pa.array([False, True, True]), True),
    ],
    ids=["date", "float", "bool"],
)
def test_exact_statistic_types(minimums, maximums, value):
    actions = _actions(min__v=minimums, max__v=maximums)

    assert _kept(actions, col("v") == value) == (
        ["f1", "f2"] if value is True else ["f1"]
    )


@pytest.mark.parametrize("precision, exact", [(15, True), (16, False), (38, False)])
def test_decimal_statistics_are_used_up_to_15_digits(precision, exact):
    """``deltalake`` writes decimal statistics through float64, which rounds a
    decimal of more than 15 digits and clamps one beyond the int64 range."""
    decimal = pa.decimal128(precision, 0)
    actions = _actions(
        min__d=pa.array([Decimal(v) for v in (0, 10, 20)], decimal),
        max__d=pa.array([Decimal(v) for v in (9, 19, 29)], decimal),
    )

    assert _kept(actions, col("d") == Decimal(15)) == (
        ["f1"] if exact else ["f0", "f1", "f2"]
    )


def test_nan_bounds_keep_the_file():
    """A float column holding NaN can have NaN statistics."""
    actions = _actions(min__f=[0.0, math.nan, 20.0], max__f=[9.0, math.nan, 29.0])

    assert _kept(actions, col("f") > 25.0) == ["f1", "f2"]
    assert _kept(actions, col("f") < 5.0) == ["f0", "f1"]


_BASE = datetime.datetime(2024, 1, 1, 12)
_POOLS: Dict[str, st.SearchStrategy[Any]] = {
    "x": st.integers(-3, 3),
    "s": st.sampled_from(["", "a", "ab", "b", "ba", "c"]),
    # 250 µs apart, so some rows share a logged millisecond and some don't.
    "ts": st.integers(-4, 4).map(
        lambda k: _BASE + datetime.timedelta(microseconds=250 * k)
    ),
}
_TYPES = {"x": pa.int64(), "s": pa.string(), "ts": pa.timestamp("us")}


@st.composite
def _leaves(draw):
    column = draw(st.sampled_from(sorted(_POOLS)))
    pool = _POOLS[column]
    kind = draw(st.sampled_from(["<", "<=", ">", ">=", "==", "!=", "in", "null"]))
    if kind == "null":
        return col(column).is_null()
    if kind == "in":
        return col(column).is_in(draw(st.lists(pool, min_size=1, max_size=3)))
    literal = draw(pool)
    return {
        "<": col(column) < literal,
        "<=": col(column) <= literal,
        ">": col(column) > literal,
        ">=": col(column) >= literal,
        "==": col(column) == literal,
        "!=": col(column) != literal,
    }[kind]


_PREDICATES = st.recursive(
    _leaves(),
    lambda children: st.one_of(
        st.tuples(children, children).map(lambda pair: pair[0] & pair[1]),
        st.tuples(children, children).map(lambda pair: pair[0] | pair[1]),
        children.map(lambda child: ~child),
    ),
    max_leaves=3,
)


def _logged(draw, name, values):
    """The statistics a writer logs for ``values``: strings truncated, and
    timestamps cut to milliseconds."""
    present = [v for v in values if v is not None]
    if not present:
        return None, None
    low, high = min(present), max(present)
    if name == "s":
        return low[: draw(st.integers(0, 2))], high[: draw(st.integers(0, 2))]
    if name == "ts":

        def cut(t):
            return t - datetime.timedelta(microseconds=t.microsecond % 1000)

        return cut(low), cut(high)
    return low, high


@given(
    files=st.lists(
        st.fixed_dictionaries(
            {
                name: st.lists(st.none() | pool, min_size=1, max_size=4)
                for name, pool in _POOLS.items()
            }
        ),
        min_size=1,
        max_size=4,
    ),
    predicate=_PREDICATES,
    data=st.data(),
)
def test_never_drops_a_file_with_a_matching_row(files, predicate, data):
    """Every file holding a row the filter keeps is kept, from the statistics
    writers log."""
    tables = [
        pa.table(
            {
                name: pa.array(values[: min(map(len, file.values()))], _TYPES[name])
                for name, values in file.items()
            }
        )
        for file in files
    ]
    columns = {"path": [f"f{i}" for i in range(len(tables))]}
    columns["num_records"] = [table.num_rows for table in tables]
    for name in _POOLS:
        logged = [_logged(data.draw, name, table[name].to_pylist()) for table in tables]
        columns[f"min.{name}"] = pa.array([low for low, _ in logged], _TYPES[name])
        columns[f"max.{name}"] = pa.array([high for _, high in logged], _TYPES[name])
        if data.draw(st.booleans()):
            columns[f"null_count.{name}"] = [table[name].null_count for table in tables]

    kept = _kept(pa.table(columns), predicate)

    for i, table in enumerate(tables):
        schema = table.schema
        matching = pds.dataset(table).to_table(
            filter=predicate.to_pyarrow(schema=schema)
        )
        if matching.num_rows:
            assert f"f{i}" in kept


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
