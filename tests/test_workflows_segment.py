from __future__ import annotations

import itertools
from datetime import datetime, timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin import io
from dolphin.workflows.config import SegmentOptions
from dolphin.workflows.segment import SegmentInfo, merge_timeseries, plan_segments


def _dates(days):
    return [datetime(2020, 12, 30) + timedelta(days=int(d)) for d in days]


def _write(path, data, *, nodata=np.nan, units="meters", x_origin=100.0):
    path.parent.mkdir(exist_ok=True, parents=True)
    io.write_arr(
        arr=np.asarray(data, dtype=np.float32),
        output_name=path,
        nodata=nodata,
        units=units,
        geotransform=(x_origin, 5, 0, 200, 0, -5),
        projection=32611,
    )
    return path


def _write_segments(tmp_path, segments, truth, fmt="%Y%m%d"):
    """Write the time series of each segment with respect to its first date.

    The files of each segment are in reverse date order.
    """
    paths = []
    for seg in segments:
        group = []
        for idx, date in enumerate(seg.dates[1:], 1):
            name = f"{seg.dates[0]:{fmt}}_{date:{fmt}}.tif"
            arr = truth[seg.start + idx] - truth[seg.start]
            group.append(_write(tmp_path / seg.label / name, arr))
        paths.append(group[::-1])
    return paths


class TestSegmentOptions:
    def test_default_is_days(self):
        opts = SegmentOptions()
        assert opts.segment_size is None
        assert opts.overlap_size is None
        assert (opts.segment_days, opts.overlap_days) == (456, 91)

    def test_count_options_have_no_days(self):
        opts = SegmentOptions(segment_size=10, overlap_size=3)
        assert opts.segment_days is None
        assert opts.overlap_days is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {},
            {"segment_days": 100, "overlap_days": 20},
            {"segment_size": 10, "overlap_size": 3, "merge_method": "mean"},
        ],
    )
    def test_dump_and_load_give_equal_options(self, kwargs):
        opts = SegmentOptions(**kwargs)
        assert SegmentOptions.model_validate(opts.model_dump()) == opts
        assert SegmentOptions.model_validate_json(opts.model_dump_json()) == opts

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"segment_size": 2, "overlap_size": 2},
            {"overlap_size": 0},
            {"overlap_size": 1},
            {"segment_size": 4},
            {"segment_days": 7, "overlap_days": 7},
            {"segment_size": 3, "overlap_size": 1, "segment_days": 20},
            # A value equal to the default of the days mode is also a conflict.
            {"segment_size": 3, "overlap_size": 1, "segment_days": 456},
            {"segment_size": 3, "overlap_size": 1, "overlap_days": 91},
            {"merge_method": "median"},
        ],
    )
    def test_invalid_options(self, kwargs):
        with pytest.raises(ValueError):
            SegmentOptions(**kwargs)


class TestPlanSegments:
    def test_no_options_gives_one_segment(self):
        dates = _dates([0, 5, 6, 7])
        [segment] = plan_segments(dates, None)
        assert (segment.start, segment.stop) == (0, 4)
        assert segment.dates == tuple(dates)

    def test_count(self):
        dates = _dates([0, 5, 6, 7, 10, 19, 20, 28])
        opts = SegmentOptions(segment_size=4, overlap_size=1)
        plan = plan_segments(dates, opts)
        assert [(s.start, s.stop) for s in plan] == [(0, 4), (3, 7), (6, 8)]
        assert [s.label for s in plan] == [
            "segment_0000_0004",
            "segment_0003_0007",
            "segment_0006_0008",
        ]
        assert all(s.dates == tuple(dates[s.start : s.stop]) for s in plan)
        assert len(plan_segments(dates[:4], opts)) == 1

    def test_days(self):
        dates = _dates([0, 5, 6, 7, 10, 19, 20, 28])
        plan = plan_segments(dates, SegmentOptions(segment_days=10, overlap_days=4))
        # The second segment starts at day 10, not at day 6: a segment from
        # day 6 ends at day 16 and has no date after day 10.
        assert [(s.start, s.stop) for s in plan] == [(0, 5), (4, 7), (5, 8)]

    def test_default_days_add_one_year_per_segment(self):
        plan = plan_segments(_dates(range(1500)), SegmentOptions())
        assert [s.start for s in plan] == [0, 365, 730, 1095]
        assert [len(s.dates) for s in plan[:-1]] == [457, 457, 457]

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"segment_days": 60, "overlap_days": 15},
            {"segment_days": 45, "overlap_days": 44},
            {"segment_size": 7, "overlap_size": 2},
            {"segment_size": 5, "overlap_size": 4},
        ],
    )
    def test_segments_overlap_and_cover_all_dates(self, seed, kwargs):
        rng = np.random.default_rng(seed)
        dates = _dates(np.cumsum(rng.integers(1, 40, size=60)))
        opts = SegmentOptions(**kwargs)

        plan = plan_segments(dates, opts)

        assert plan[0].start == 0
        assert plan[-1].stop == len(dates)
        for seg in plan:
            assert seg.dates == tuple(dates[seg.start : seg.stop])
            assert len(seg.dates) >= 2
        for prev, cur in itertools.pairwise(plan):
            # Two consecutive segments share a date, and each adds a date.
            assert prev.start < cur.start < prev.stop < cur.stop
        if opts.segment_size is not None:
            assert all(len(s.dates) == opts.segment_size for s in plan[:-1])
            assert all(
                prev.stop - cur.start == opts.overlap_size
                for prev, cur in itertools.pairwise(plan)
            )
        else:
            span = timedelta(days=opts.segment_days)
            assert all(s.dates[-1] - s.dates[0] <= span for s in plan)

    def test_gap_longer_than_segment(self):
        with pytest.raises(ValueError, match="Gap"):
            plan_segments(_dates([0, 1, 500]), SegmentOptions())

    @pytest.mark.parametrize("days", [[0], [0, 0], [0, 2, 1]])
    def test_dates_must_increase(self, days):
        opts = SegmentOptions(segment_size=4, overlap_size=1)
        with pytest.raises(ValueError, match="strictly increasing"):
            plan_segments(_dates(days), opts)


class TestMergeTimeseries:
    @pytest.mark.parametrize("overlap", [1, 2, 3])
    @pytest.mark.parametrize("method", ["linear_blend", "mean"])
    def test_consistent_segments_give_the_full_series(self, tmp_path, overlap, method):
        dates = _dates(range(11))
        segments = plan_segments(
            dates, SegmentOptions(segment_size=4, overlap_size=overlap)
        )
        truth = np.arange(11)[:, None, None] ** 2 * np.arange(6).reshape(2, 3)
        fmt = "%Y%m%d%H%M%S"
        inputs = _write_segments(tmp_path, segments, truth, fmt)

        merged, ties, residuals = merge_timeseries(
            inputs, segments, tmp_path / "out", method, fmt, block_shape=(1, 2)
        )

        assert [p.name for p in merged] == [
            f"20201230000000_{d:{fmt}}.tif" for d in dates[1:]
        ]
        assert_allclose([io.load_gdal(p) for p in merged], truth[1:])
        assert io.get_raster_units(merged[0]) == "meters"
        assert np.isnan(io.get_raster_nodata(merged[0]))
        assert [p.name for p in ties] == [
            f"{s.label}_tie_count.tif" for s in segments[1:]
        ]
        assert [p.name for p in residuals] == [
            f"{s.label}_residual.tif" for s in segments[1:]
        ]
        assert {p.parent for p in ties + residuals} == {tmp_path / "out" / "joins"}
        for tie, residual in zip(ties, residuals, strict=True):
            assert_array_equal(io.load_gdal(tie), overlap)
            assert_allclose(io.load_gdal(residual), 0, atol=1e-4)
            assert io.get_raster_nodata(tie) == 65535
            assert io.get_raster_units(residual) == "meters"

    def test_one_segment_has_no_joins(self, tmp_path):
        dates = _dates(range(4))
        segments = plan_segments(dates, None)
        truth = np.arange(4)[:, None, None] * np.ones((2, 3))
        inputs = _write_segments(tmp_path, segments, truth)

        merged, ties, residuals = merge_timeseries(inputs, segments, tmp_path / "out")

        assert_allclose([io.load_gdal(p) for p in merged], truth[1:])
        assert ties == []
        assert residuals == []
        assert not (tmp_path / "out" / "joins").exists()

    @pytest.fixture
    def inconsistent(self, tmp_path):
        """Make two segments that share two dates and do not agree.

        The true displacement is 0, 1, ..., 5 at the six dates. At the second
        shared date, the second segment has 4 where the consistent value is 1.
        In the first segment, column 1 has no value at the second shared date,
        and column 2 has no value at the two shared dates.
        """
        segments = plan_segments(
            _dates(range(6)), SegmentOptions(segment_size=4, overlap_size=2)
        )
        truth = np.arange(6)[:, None, None] * np.ones((1, 2, 3))
        inputs = _write_segments(tmp_path, segments, truth)
        last, middle, _ = inputs[0]
        for path in (last, middle):
            data = io.load_gdal(path)
            data[:, 2] = -999
            if path == last:
                data[:, 1] = -999
            _write(path, data, nodata=-999)
        _write(inputs[1][-1], np.full((2, 3), 4))
        return inputs, segments

    @pytest.mark.parametrize(
        "method, expected",
        [("linear_blend", [1, 1.5, 4, 2.5, 3.5]), ("mean", [1, 1.25, 3.75, 2.5, 3.5])],
    )
    def test_offset_is_median_of_ties(self, tmp_path, inconsistent, method, expected):
        inputs, segments = inconsistent
        merged, [ties], [residual] = merge_timeseries(
            inputs, segments, tmp_path / "out", merge_method=method
        )
        result = np.stack([io.load_gdal(p) for p in merged])
        # The ties are 2 - 0 and 3 - 4. Their median, 0.5, is the offset. The
        # second segment then has 0.5 and 4.5 where the first has 2 and 3.
        assert_allclose(result[:, :, 0], np.tile(expected, (2, 1)).T)
        assert_array_equal(io.load_gdal(ties)[:, 0], 2)
        assert_allclose(io.load_gdal(residual)[:, 0], 1.5)

    def test_one_tie_gives_the_offset(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        merged, [ties], [residual] = merge_timeseries(inputs, segments, tmp_path / "o")
        result = np.stack([io.load_gdal(p) for p in merged])
        # The second shared date has a value only in the second segment.
        assert_allclose(result[:, :, 1], np.tile([1, 2, 6, 4, 5], (2, 1)).T)
        assert_array_equal(io.load_gdal(ties)[:, 1], 1)
        assert_allclose(io.load_gdal(residual)[:, 1], 0)

    def test_no_tie_gives_nan(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        merged, [ties], [residual] = merge_timeseries(inputs, segments, tmp_path / "o")
        result = np.stack([io.load_gdal(p) for p in merged])
        assert_allclose(result[0, :, 2], 1)
        assert np.all(np.isnan(result[1:, :, 2]))
        assert_array_equal(io.load_gdal(ties)[:, 2], 0)
        assert np.all(np.isnan(io.load_gdal(residual)[:, 2]))

    def test_missing_date(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        with pytest.raises(ValueError, match="Incomplete"):
            merge_timeseries([inputs[0], inputs[1][1:]], segments, tmp_path / "out")

    def test_file_of_other_segment(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        with pytest.raises(ValueError, match="Unexpected"):
            merge_timeseries([inputs[1], inputs[1]], segments, tmp_path / "out")

    def test_segments_without_shared_date(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        apart = [segments[0], SegmentInfo(4, 6, segments[1].dates[2:])]
        with pytest.raises(ValueError, match="overlap"):
            merge_timeseries(inputs, apart, tmp_path / "out")

    def test_other_grid(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        _write(inputs[1][0], np.ones((2, 3)), x_origin=110.0)
        with pytest.raises(ValueError, match="grid"):
            merge_timeseries(inputs, segments, tmp_path / "out")

    def test_other_units(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        _write(inputs[1][0], np.ones((2, 3)), units="radians")
        with pytest.raises(ValueError, match="units"):
            merge_timeseries(inputs, segments, tmp_path / "out")

    def test_unknown_method(self, tmp_path, inconsistent):
        inputs, segments = inconsistent
        with pytest.raises(ValueError, match="Unknown merge method"):
            merge_timeseries(inputs, segments, tmp_path / "out", merge_method="max")
