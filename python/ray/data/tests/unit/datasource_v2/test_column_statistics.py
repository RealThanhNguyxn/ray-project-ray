"""Property tests for ``column_statistics``, the filter and ``min()``/``max()``
answers every format draws from per-unit column statistics.

``count_matching_rows`` must give, for every unit it decides, the number of rows
PyArrow's filter keeps; it may return ``None`` for any unit. The statistics it
gets are honest but may be loose or unknown, as a format's are.

``stand_in_values`` must give the min, max and nulls PyArrow computes over a row
group's rows, from the statistics PyArrow's writer stores, or decline.
"""

import io
import math
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as pds
import pyarrow.parquet as pq
import pytest
from hypothesis import example, given, strategies as st

from ray.data._internal.datasource_v2.common.column_statistics import (
    ColumnStatistics,
    count_matching_rows,
    stand_in_values,
)
from ray.data.expressions import BinaryExpr, Operation, col, lit

# The largest finite float64.
_LARGEST = float(np.finfo(np.float64).max)
_FLOATS = st.sampled_from(
    [-math.inf, -1.5, -1.0, -0.0, 0.0, 1.0, 1.5, math.inf, math.nan]
)
_INTS = st.integers(-3, 3)
_TYPES = {"i": pa.int64(), "f": pa.float64()}
_VALUES = {"i": _INTS, "f": _FLOATS}
_COMPARISONS = [
    Operation.LT,
    Operation.LE,
    Operation.GT,
    Operation.GE,
    Operation.EQ,
    Operation.NE,
]


@st.composite
def _leaves(draw):
    column = draw(st.sampled_from(sorted(_TYPES)))
    kind = draw(st.sampled_from(["compare", "listed", "null"]))
    if kind == "null":
        return (
            col(column).is_null() if draw(st.booleans()) else col(column).is_not_null()
        )
    if kind == "listed":
        values = draw(st.lists(st.none() | _VALUES[column], max_size=3))
        listed = col(column).is_in if draw(st.booleans()) else col(column).not_in
        return listed(values)
    # Integers compared with the float column check the casts.
    literal = draw(_VALUES[column] | _INTS)
    op = draw(st.sampled_from(_COMPARISONS))
    if draw(st.booleans()):
        return BinaryExpr(op=op, left=lit(literal), right=col(column))
    return BinaryExpr(op=op, left=col(column), right=lit(literal))


_PREDICATES = st.recursive(
    _leaves(),
    lambda children: st.one_of(
        st.tuples(children, children).map(lambda pair: pair[0] & pair[1]),
        st.tuples(children, children).map(lambda pair: pair[0] | pair[1]),
        children.map(lambda child: ~child),
    ),
    max_leaves=4,
)


@st.composite
def _units(draw):
    """1-3 units of 1-5 rows each, as Arrow tables."""
    units = []
    for _ in range(draw(st.integers(1, 3))):
        num_rows = draw(st.integers(1, 5))
        units.append(
            pa.table(
                {
                    name: pa.array(
                        draw(
                            st.lists(
                                st.none() | values,
                                min_size=num_rows,
                                max_size=num_rows,
                            )
                        ),
                        _TYPES[name],
                    )
                    for name, values in _VALUES.items()
                }
            )
        )
    return units


# Mostly known, so most units get decided.
_KNOWN = st.sampled_from([True, True, True, False])


def _honest_statistics(draw, name, units):
    """``name``'s statistics in ``units``: true, loosened, or unknown."""
    lows, highs, null_counts, nan_counts = [], [], [], []
    for unit in units:
        values = unit[name].to_pylist()
        non_null = [v for v in values if v is not None]
        ordered = [v for v in non_null if not (isinstance(v, float) and math.isnan(v))]
        # Loose bounds are still bounds, and either may be unknown.
        slack = st.sampled_from([0, 0, 1])
        lows.append(min(ordered) - draw(slack) if ordered and draw(_KNOWN) else None)
        highs.append(max(ordered) + draw(slack) if ordered and draw(_KNOWN) else None)
        null_counts.append(len(values) - len(non_null) if draw(_KNOWN) else None)
        nan_counts.append(len(non_null) - len(ordered) if draw(_KNOWN) else None)
    return ColumnStatistics(
        arrow_type=_TYPES[name],
        lows=lows,
        highs=highs,
        null_counts=null_counts,
        nan_counts=nan_counts if draw(_KNOWN) else None,
    )


@given(units=_units(), predicate=_PREDICATES, data=st.data())
def test_decided_counts_equal_the_rows_the_filter_keeps(units, predicate, data):
    """Every count the statistics decide is the number of rows PyArrow keeps."""
    columns = {
        name: _honest_statistics(draw=data.draw, name=name, units=units)
        for name in sorted(_TYPES)
    }

    counts = count_matching_rows(
        predicate=predicate,
        columns=columns,
        num_rows=[unit.num_rows for unit in units],
    )

    assert len(counts) == len(units)
    for unit, count in zip(units, counts):
        if count is not None:
            kept = pds.dataset(unit).to_table(
                filter=predicate.to_pyarrow(schema=unit.schema)
            )
            assert count == kept.num_rows


def test_counts_from_exact_bounds_and_nulls():
    """``x >= 450`` keeps the 7 non-null rows of a unit whose min is 500, none
    of one whose max is 100, and is undecided where 450 lies inside the bounds."""
    columns = {
        "x": ColumnStatistics(
            arrow_type=pa.int64(),
            lows=[500, 0, 400],
            highs=[600, 100, 500],
            null_counts=[3, 0, 0],
        )
    }

    counts = count_matching_rows(
        predicate=col("x") >= 450, columns=columns, num_rows=[10, 10, 10]
    )

    assert counts == [7, 0, None]


def test_listed_zero_is_not_decided_by_bounds():
    """``is_in`` matches -0.0 and 0.0 apart, and a footer stores a zero min as
    -0.0 whichever zero the rows hold, so a unit of 0.0 may not hold -0.0."""
    unit = pa.table({"f": [0.0]})
    predicate = col("f").not_in([-0.0])
    columns = {
        "f": ColumnStatistics(
            arrow_type=pa.float64(),
            lows=[-0.0],
            highs=[0.0],
            null_counts=[0],
            nan_counts=[0],
        )
    }

    counts = count_matching_rows(predicate=predicate, columns=columns, num_rows=[1])

    kept = pds.dataset(unit).to_table(filter=predicate.to_pyarrow(schema=unit.schema))
    assert kept.num_rows == 1
    assert counts == [None]


_EDGE_FLOATS = st.sampled_from(
    [math.inf, -math.inf, 0.0, -0.0, _LARGEST, -_LARGEST, math.nan, 1.0, -1.0]
)


@given(
    values=st.lists(st.none() | _EDGE_FLOATS | st.floats(), min_size=1, max_size=6),
    arrow_type=st.sampled_from([pa.float64(), pa.float32()]),
)
# Arrow's writer stores the largest finite float as the min of only +inf.
@example(values=[math.inf], arrow_type=pa.float64())
@example(values=[-math.inf, None], arrow_type=pa.float32())
def test_stand_ins_from_footers_give_the_rows_min_max_and_nulls(values, arrow_type):
    """The stand-ins have the min, max and nulls of the rows the footer
    describes, or are declined."""
    rows = pa.array(values, pa.float64()).cast(arrow_type)
    buffer = io.BytesIO()
    pq.write_table(pa.table({"x": rows}), buffer)
    metadata = pq.ParquetFile(buffer).metadata.row_group(0)
    stats = metadata.column(0).statistics
    has_bounds = stats is not None and stats.has_min_max

    stand_ins = stand_in_values(
        low=stats.min if has_bounds else None,
        high=stats.max if has_bounds else None,
        null_count=stats.null_count if stats is not None else None,
        num_rows=metadata.num_rows,
        arrow_type=arrow_type,
    )

    if stand_ins is not None:
        # pyrefly: ignore[missing-attribute]  # pc functions are runtime-generated.
        expected = pc.min_max(rows).as_py()
        # pyrefly: ignore[missing-attribute]  # pc functions are runtime-generated.
        actual = pc.min_max(pa.array(stand_ins, arrow_type)).as_py()
        # ``==``, so a -0.0 min equals 0.0, as ``min()`` doesn't tell them apart.
        assert actual["min"] == expected["min"]
        assert actual["max"] == expected["max"]
        assert (None in stand_ins) == (rows.null_count > 0)


@pytest.mark.parametrize(
    "low, high, null_count, num_rows, expected",
    [
        pytest.param(1.0, 2.0, None, 3, None, id="unknown_null_count"),
        pytest.param(None, None, 3, 3, [None, None, None], id="all_null"),
        pytest.param(None, None, 1, 3, None, id="unknown_bounds"),
        pytest.param(math.nan, 2.0, 0, 3, None, id="nan_bound"),
        pytest.param(_LARGEST, math.inf, 0, 3, None, id="largest_min"),
        pytest.param(-math.inf, -_LARGEST, 0, 3, None, id="largest_negative_max"),
        pytest.param(-0.0, 1.0, 1, 3, [0.0, 1.0, None], id="negative_zero"),
        pytest.param(math.inf, math.inf, 0, 3, [math.inf] * 3, id="infinity"),
    ],
)
def test_stand_in_values(low, high, null_count, num_rows, expected):
    """Statistics that may not be exact are declined."""
    assert (
        stand_in_values(
            low=low,
            high=high,
            null_count=null_count,
            num_rows=num_rows,
            arrow_type=pa.float64(),
        )
        == expected
    )


if __name__ == "__main__":
    sys.exit(pytest.main(["-v", __file__]))
