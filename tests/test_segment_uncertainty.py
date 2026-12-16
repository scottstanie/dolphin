"""Check the fixed-order derivative of Dolphin's production segment merge."""

from datetime import datetime, timedelta

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin.phase_link import phase_link_sandwich
from dolphin.workflows.config import SegmentOptions
from dolphin.workflows.segment import _merge_block, merge_segment_factors, plan_segments


def _plan(size, overlap, n=18):
    start = datetime(2025, 1, 1)
    dates = [start + timedelta(days=12 * i) for i in range(n)]
    return plan_segments(dates, SegmentOptions(segment_size=size, overlap_size=overlap))


def _production(plan, series, method):
    shape = (plan[-1].stop, *series[0].shape[:-1], 1)
    values = np.full(shape, np.nan)
    count = np.zeros(shape, dtype=np.uint32)
    stop = 0
    for segment, y in zip(plan, series, strict=True):
        local = np.moveaxis(y[..., 1:], -1, 0)[..., None].copy()
        _merge_block(values, count, segment, local, stop - segment.start, method)
        stop = segment.stop
    return np.moveaxis(values[..., 0], 0, -1)


@pytest.mark.parametrize("method", ["linear_blend", "mean"])
@pytest.mark.parametrize("overlap", [1, 2, 3, 4, 5])
def test_merge_perturbations(method, overlap):
    rng = np.random.default_rng(207)
    plan = _plan(7, overlap)
    y = [rng.normal(size=(2, 3, len(seg.dates))) for seg in plan]
    f = [rng.normal(size=(*history.shape, 4)) for history in y]
    for value, matrix in zip(y, f, strict=True):
        value[..., 0] = 0
        matrix[..., 0, :] = 0
    originals = [x.copy() for x in y + f]
    out = merge_segment_factors(plan, y, f, method)
    assert_allclose(out.timeseries, _production(plan, y, method))
    assert np.all(out.median_margin > 0)
    assert np.all(np.isinf(out.median_margin)) == (overlap <= 2)
    for column in range(4):

        def shifted(scale, column=column):
            return _production(
                plan,
                [a + scale * b[..., column] for a, b in zip(y, f, strict=True)],
                method,
            )

        dy = (shifted(1e-6) - shifted(-1e-6)) / 2e-6
        assert_allclose(dy, out.factor[..., column], atol=2e-9)
    for original, actual in zip(originals, y + f, strict=True):
        assert_array_equal(original, actual)


def test_join_derivative_including_linked_windows():
    """The same spatial weights perturb every acquisition and segment."""
    rng = np.random.default_rng(440)
    z = rng.normal(size=(13, 9, 9, 2)).view(np.complex128)[..., 0]
    z += z[:1].copy()
    plan = _plan(7, 4, n=len(z))

    def solve(weights):
        return [
            phase_link_sandwich(z[s.start : s.stop], weights=weights, use_evd=True)
            for s in plan
        ]

    base = solve(None)
    y = [np.unwrap(r.phase) for r in base]
    result = merge_segment_factors(plan, y, [r.factor for r in base])
    assert result.factor.shape == (len(z), 9)
    assert result.median_margin.shape == (len(plan) - 1,)
    assert_allclose(result.timeseries, _production(plan, y, "linear_blend"))
    block = np.zeros((9, 9))
    block[3:6, 3:6] = 1
    perturbed = [
        _production(
            plan, [np.unwrap(r.phase) for r in solve(1 + eps * block)], "linear_blend"
        )
        for eps in [1e-5, -1e-5]
    ]
    diff = (perturbed[0] - perturbed[1]) / 2e-5
    assert_allclose(result.factor[:, 4], np.sqrt(9 / 8) * diff, atol=2e-9)


def test_median_ties():
    plan = _plan(6, 4, n=8)
    y = [np.array([0, 2, 1, 2, 2, 5]), np.zeros(6)]
    f = [np.arange(6.0)[:, None], np.zeros((6, 1))]
    # Two middle values can agree. Their mean is differentiable.
    out = merge_segment_factors(plan, y, f)
    assert_allclose(out.timeseries[-1], 2)
    assert_allclose(out.factor[-1], 3.5)
    assert_allclose(out.median_margin, 0.5)
    y[0][2] = 2  # A third candidate at the middle changes the derivative.
    out = merge_segment_factors(plan, y, f)
    assert_allclose(out.median_margin, 0)
    assert np.isnan(out.factor[-1]).all()
    assert np.isfinite(out.timeseries).all()


def test_invalid_joins():
    plan = _plan(7, 3, n=11)
    y, f = [np.zeros(7)] * 2, [np.zeros((7, 2))] * 2
    with pytest.raises(ValueError, match="time axis"):
        merge_segment_factors(plan[::-1], y, f)
    with pytest.raises(ValueError, match="one history"):
        merge_segment_factors(plan, y, f[:1])
    with pytest.raises(ValueError, match="complete"):
        merge_segment_factors(plan, y, [f[0], np.ones((7, 2))])
    with pytest.raises(ValueError, match="complete"):
        merge_segment_factors(plan, y, [f[0], np.zeros((7, 1))])
    y[0][3] = np.nan
    with pytest.raises(ValueError, match="complete"):
        merge_segment_factors(plan, y, f)
