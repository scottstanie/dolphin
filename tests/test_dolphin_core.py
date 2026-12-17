"""Compare the optional Rust extension to the public JAX/Numba entry points."""

import os

import numpy as np
import pytest

from dolphin import HalfWindow, Strides, ps, shp, similarity
from dolphin.phase_link import run_phase_linking
from dolphin.phase_link._core import PhaseLinkRuntimeError, run_cpl
from dolphin.phase_link._ps_filling import get_max_idxs

core = pytest.importorskip("dolphin_core")
HALF = HalfWindow(2, 3)
STEP = Strides(3, 2)


@pytest.mark.parametrize("dates", [2, 25, 45, 78])
def test_amplitude_dispersion(dates):
    """Round mean, dispersion and threshold decisions exactly as the PS pass."""
    rng = np.random.default_rng(196)
    data = rng.uniform(0.5, 1.5, (dates, 83, 119)).astype("f4")
    data[:, :2] = 0
    data[:, 2] = 1
    data[:, 3] = np.nan
    data[0, 4, :3] = [np.nan, np.inf, 0]
    for block in (data, data[:, 1::2, 2::3], data[:, -1:, -1:], data[:, 3:4, :1]):
        expected = ps.calc_ps_block(block, min_count=dates)
        for ref, actual in zip(expected, core.calc_ps_block(block), strict=True):
            np.testing.assert_array_equal(ref, actual)


def test_amplitude_input():
    """Reject complex SLCs, missing axes and empty amplitude stacks."""
    for arr in (np.empty((2, 3, 3), "c8"), np.empty((3, 3)), np.empty((0, 2, 3))):
        with pytest.raises(ValueError, match="amplitude"):
            core.calc_ps_block(arr)


@pytest.fixture(
    params=[
        "rust",
        pytest.param(
            "cubecl",
            marks=pytest.mark.skipif(
                os.environ.get("DOLPHIN_TEST_GPU") != "1",
                reason="Set DOLPHIN_TEST_GPU=1 on a Metal/CUDA host",
            ),
        ),
    ]
)
def backend(request):
    return request.param


def stack(n=7):
    rng = np.random.default_rng(45)
    z = rng.standard_normal((n, 13, 15, 2), dtype="f4").view("c8")[..., 0]
    return (z + 1.3 * z[:1]) * np.exp(
        1j * np.linspace(-1, 2, n, dtype="f4")[:, None, None]
    )


def check_fields(actual, expected):
    for name in core.LinkOutput._fields:
        a = np.asarray(getattr(actual, name))
        b = np.asarray(getattr(expected, name))
        assert a.shape == b.shape, name
        assert a.dtype == b.dtype, name
        if name == "closure_phases":
            a, b = np.exp(1j * a), np.exp(1j * b)
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=3e-5, err_msg=name)


@pytest.mark.parametrize(
    "evd,flatten,crlb,neighbors,lag",
    [
        (True, False, False, None, None),
        (True, False, True, "bool", None),
        (False, False, True, "float", None),
        (False, True, True, "bool", None),
        (True, True, False, None, 4),
        (True, False, False, "float", 4),
    ],
)
def test_outputs(backend, evd, flatten, crlb, neighbors, lag):
    slcs = stack()[:, :, ::-1]
    slcs[2, 6:8, 3] = np.nan
    rng = np.random.default_rng(48)
    values = rng.random((4, 7, 5, 7), dtype="f4")
    weights = {None: None, "bool": values > 0.2, "float": values}[neighbors]
    if weights is not None and not flatten:
        weights[2, 4] = 0
    saved = slcs.copy()
    options = {
        "half_window": HALF,
        "strides": STEP,
        "use_evd": evd,
        "flatten": flatten,
        "compute_crlb": crlb,
        "crlb_num_looks": 13.5,
        "nearest_n_coherence": 3,
        "baseline_lag": lag,
        "neighbor_arrays": weights,
        "beta": 0.15,
        "reference_idx": -2,
    }
    expected = run_cpl(slcs, **options)
    actual = run_cpl(slcs, **options, backend=backend)
    check_fields(actual, expected)
    np.testing.assert_array_equal(slcs, saved)


def test_partial_support(backend):
    slcs = stack()
    slcs[2, :5, :7] = 0
    kwargs = {
        "half_window": HALF,
        "strides": STEP,
        "use_evd": True,
        "flatten": False,
        "compute_crlb": False,
    }
    result = run_cpl(slcs, backend=backend, **kwargs)
    assert np.isnan(result.cpx_phase[:, 0, 0]).all()
    assert np.isfinite(result.eigenvalues[0, 0])
    check_fields(result, run_cpl(slcs, **kwargs))


def test_fallback_and_disconnected_bound(backend):
    slcs = stack()
    kwargs = {
        "half_window": HALF,
        "strides": STEP,
        "flatten": False,
        "compute_crlb": True,
    }
    result = run_cpl(slcs, backend=backend, baseline_lag=2, **kwargs)
    assert (result.estimator == 0).any()
    assert np.isnan(result.crlb_std_dev[:, result.estimator == 0]).all()
    check_fields(result, run_cpl(slcs, baseline_lag=2, **kwargs))
    isolated = run_cpl(slcs, backend=backend, beta=1, use_evd=True, **kwargs)
    assert np.isnan(isolated.crlb_std_dev).all()


@pytest.mark.parametrize("use_evd", [False, True])
def test_public_masks_ps_and_sandwich(backend, use_evd):
    slcs = stack()
    mask = np.zeros(slcs.shape[1:], dtype=bool)
    mask[:3, :2] = True
    ps = np.zeros_like(mask)
    ps[6:8, 6:8] = True
    kwargs = {
        "half_window": HALF,
        "strides": STEP,
        "nodata_mask": mask,
        "ps_mask": ps,
        "mask_input_ps": True,
        "use_evd": use_evd,
        "beta": 0.1,
        "reference_idx": -1,
        "flatten": False,
        "uncertainty_block_grid": (2, 3),
    }
    expected = run_phase_linking(slcs, **kwargs)
    result = run_phase_linking(slcs, backend=backend, **kwargs)
    check_fields(result, expected)
    unc = result.uncertainty
    assert np.isfinite(unc.factor).any()
    assert np.isnan(unc.factor[0, 0]).all()
    assert np.isnan(unc.factor[2, 3]).all()
    np.testing.assert_array_equal(unc.block_count, expected.uncertainty.block_count)
    np.testing.assert_allclose(unc.factor, expected.uncertainty.factor, atol=1e-6)


@pytest.mark.parametrize("flatten", [False, True])
def test_missing_date_masks_whole_sample(backend, flatten):
    """Keep nodata and PS handling identical when an input contains NaNs."""
    slcs = stack()
    slcs[1, 3, 4] = complex(1, np.nan)
    slcs[:, 5, 4] = 0
    slcs.flags.writeable = False
    ps_mask = np.zeros(slcs.shape[1:], dtype=bool)
    ps_mask[3, 4] = ps_mask[6, 8] = True
    nodata = np.zeros_like(ps_mask)
    nodata[:, :3] = True
    options = {
        "half_window": HALF,
        "strides": STEP,
        "ps_mask": ps_mask,
        "mask_input_ps": True,
        "nodata_mask": nodata,
        "use_evd": True,
        "compute_crlb": False,
        "flatten": flatten,
        "uncertainty_block_grid": None if flatten else (2, 3),
    }
    expected = run_phase_linking(slcs, **options)
    result = run_phase_linking(slcs, backend=backend, **options)
    check_fields(result, expected)
    if not flatten:
        np.testing.assert_array_equal(
            result.uncertainty.block_count, expected.uncertainty.block_count
        )
        np.testing.assert_allclose(
            result.uncertainty.factor, expected.uncertainty.factor, atol=1e-6
        )


@pytest.mark.parametrize("method", ["glrt", "ks", "gaussian"])
def test_neighbors(method):
    amp = np.abs(stack(21))
    amp[:, :2, 3:5] = 0
    kwargs = {
        "halfwin_rowcol": tuple(HALF),
        "alpha": 0.05,
        "nslc": len(amp),
        "amp_stack": amp,
        "method": method,
        "strides": STEP,
    }
    expected = shp.estimate_neighbors(**kwargs)
    actual = shp.estimate_neighbors(**kwargs, backend="rust")
    np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_brightest():
    mag = np.array([[3, 3, np.nan, 1, 2], [2, 1, np.nan, np.nan, 8]], dtype="f4")
    np.testing.assert_equal(core.brightest(mag, 2, 2), get_max_idxs(mag, 2, 2))


@pytest.mark.parametrize(
    "func", [similarity.median_similarity, similarity.max_similarity]
)
def test_similarity(func, backend):
    z = stack()
    z[:, 3, 7] = 0
    z[2, 4, 8] = np.nan
    mask = np.ones(z.shape[1:], bool)
    mask[:2] = False
    expected = func(z, 3, mask=mask.copy())
    actual = func(z, 3, mask=mask.copy(), backend=backend)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


def test_evd_stopping_rule_on_a_slow_window(backend):
    """Recover a known quarter-cycle phase when the power spectrum is crowded."""
    slc = np.array([[[1, 0, 0]], [[0.1j, np.sqrt(0.99), 0]]], "c8")

    def solve(**kwargs):
        linked = run_phase_linking(
            slc,
            HalfWindow(0, 1),
            Strides(1, 3),
            backend=backend,
            use_evd=True,
            flatten=False,
            compute_crlb=False,
            **kwargs,
        )
        return np.angle(linked.cpx_phase[1, 0, 0])

    np.testing.assert_allclose(solve(evd_max_updates=1), 2 * np.arctan(0.01), atol=1e-6)
    assert solve(evd_tolerance=0.5) == solve(evd_max_updates=1)
    assert solve() == solve(evd_max_updates=49, evd_tolerance=1e-5)
    assert abs(solve() - np.pi / 2) > 0.5
    np.testing.assert_allclose(
        solve(evd_max_updates=1000, evd_tolerance=1e-7), np.pi / 2, atol=2e-5
    )


def test_sampling_requires_convergence_within_each_window(backend):
    """Recover a nonzero factor only after resolving a small eigenvalue gap."""
    slc = np.tile(np.array([[[1, 0, 0]], [[0.1j, np.sqrt(0.99), 0]]], "c8"), (1, 1, 5))
    # Keep the net covariance imaginary with opposing cluster contributions.
    slc[1, 0, 0] += 0.125
    slc[1, 0, -3] -= 0.125
    opts = {
        "half_window": HalfWindow(0, 7),
        "strides": Strides(1, 15),
        "use_evd": True,
        "flatten": False,
        "compute_crlb": False,
        "uncertainty_block_grid": (1, 3),
    }
    for method in ("jax", backend):
        result = run_phase_linking(slc, backend=method, **opts)
        assert np.isfinite(result.cpx_phase).all()
        assert result.uncertainty.block_count.item() == 3
        assert np.isnan(result.uncertainty.factor).all()
    opts.update(evd_max_updates=1000, evd_tolerance=1e-7)
    reference = run_phase_linking(slc, **opts)
    actual = run_phase_linking(slc, backend=backend, **opts)
    expected = reference.uncertainty.factor
    assert np.isfinite(expected).all() and np.max(np.abs(expected)) > 0.1
    np.testing.assert_allclose(actual.uncertainty.factor, expected, atol=1e-6)


@pytest.mark.parametrize("flatten", [False, True])
@pytest.mark.parametrize("use_evd", [False, True])
def test_custom_power_limit_across_passes(backend, use_evd, flatten):
    opts = {
        "half_window": HALF,
        "strides": STEP,
        "use_evd": use_evd,
        "beta": 0.25,
        "compute_crlb": False,
        "flatten": flatten,
        "evd_max_updates": 2,
        "evd_tolerance": 0.0,
    }
    slcs = stack()
    actual = run_cpl(slcs, backend=backend, **opts)
    check_fields(actual, run_cpl(slcs, **opts))
    if not use_evd and not flatten:
        assert (actual.estimator == 1).all()
        default = dict(opts, evd_max_updates=49, evd_tolerance=1e-5)
        check_fields(actual, run_cpl(slcs, backend=backend, **default))


def test_validation():
    slcs = stack()
    with pytest.raises(ValueError, match="reference_idx"):
        core.run_cpl(slcs, HALF, STEP, reference_idx=7)
    with pytest.raises(ValueError, match="window"):
        core.run_cpl(slcs, (9, 1))
    with pytest.raises(ValueError, match="shape"):
        core.run_cpl(slcs, HALF, STEP, neighbor_arrays=np.ones((4, 7, 7, 5)))
    with pytest.raises(ValueError, match="weights"):
        core.run_cpl(slcs, HALF, STEP, neighbor_arrays=-np.ones((4, 7, 5, 7)))
    with pytest.raises(ValueError, match="positive"):
        core.run_cpl(slcs, HALF, STEP, crlb_num_looks=0)
    with pytest.raises(ValueError, match="evd_max_updates"):
        core.run_cpl(slcs, HALF, STEP, evd_max_updates=0)
    with pytest.raises(ValueError, match="evd_tolerance"):
        core.run_cpl(slcs, HALF, STEP, evd_tolerance=np.nan)
    with pytest.raises(ValueError, match="backend"):
        run_phase_linking(slcs, HALF, STEP, backend="unknown")
    slcs[1] = np.nan
    with pytest.raises(PhaseLinkRuntimeError):
        run_phase_linking(slcs, HALF, STEP, backend="rust")


@pytest.mark.parametrize("reference", [0, -1, None])
def test_compress_block(reference):
    from dolphin.phase_link import compress
    from dolphin.ps import calc_ps_block

    slcs = stack(14)[:, :, ::-1]
    slcs[2:4, 3, 2] = np.nan
    slcs[3:, 6, 1] = np.nan
    phase = np.exp(1j * np.angle(slcs[:, :12:3, :14:2]))
    phase[:, 0, 0] = 0
    mean, dispersion, _ = calc_ps_block(np.abs(slcs[2:]))
    expected = compress(slcs, phase, 2, mean, reference)
    actual, disp = core.compress_block(slcs, phase, 2, reference)
    np.testing.assert_allclose(actual, expected, atol=2e-6)
    np.testing.assert_allclose(disp, dispersion, atol=1e-6)


@pytest.mark.parametrize("radius", [2, 7, 10])
def test_similarity_nearest(backend, radius):
    from dolphin.timeseries import get_incidence_matrix

    z = stack()
    z[:, 2, 1] = 0
    offsets = similarity.get_circle_idxs(radius)
    pairs = similarity._create_nearest_n_pairs(len(z) + 1, 3)
    near = similarity._calc_nearest_diffs(z, get_incidence_matrix(pairs))
    expected = similarity.median_similarity(near, radius)
    actual = core.similarity(z, offsets, nearest_n=3, backend=backend)
    np.testing.assert_allclose(actual, expected, atol=1e-6)


@pytest.mark.parametrize(
    "n,evd,beta,threshold,lag",
    [
        (2, True, 0, 0, None),
        (7, False, 0.15, 0.45, None),
        (8, False, 0, 0, 2),
        (13, False, 0.22, 0, None),
        (25, True, 0, 0, 5),
        (45, True, 0, 0, None),
    ],
)
def test_sampling_factor(n, evd, beta, threshold, lag):
    """Compare against the dense double precision derivative on uneven blocks."""
    from dolphin.phase_link import phase_link_sandwich

    z = stack(n)
    z[0, 1, 5] = np.nan
    w = np.random.default_rng(13).uniform(0.1, 1.3, (13, 15)).astype("f4")
    w[:5, :4] = 0
    opts = {
        "use_evd": evd,
        "beta": beta,
        "zero_correlation_threshold": threshold,
        "baseline_lag": lag,
        "reference_idx": -2,
        "block_grid": (3, 4),
    }
    expected = phase_link_sandwich(z, weights=w, **opts)
    assert np.isfinite(expected.factor).all()
    phase = expected.phase.reshape(1, 1, n)
    estimator = expected.estimator.reshape(1, 1)
    excluded = np.array([[False]])

    def compute():
        return core.sampling_factors(
            z,
            phase,
            estimator,
            excluded,
            (6, 7),
            (13, 15),
            neighbor_arrays=w[None, None],
            **opts,
        )

    factor, count = compute()
    assert count[0, 0] == expected.block_count == 11
    np.testing.assert_allclose(factor[0, 0], expected.factor, atol=2e-7, rtol=2e-5)
    np.testing.assert_allclose(factor.sum(axis=-1), 0, atol=2e-6)
    estimator[:] ^= 1
    assert np.isnan(compute()[0]).all()
    estimator[:] ^= 1
    phase[..., 1] += 0.01
    assert np.isnan(compute()[0]).all()
    excluded[:] = True
    assert compute()[1][0, 0] == 0


def test_rayons_worker_budget():
    """Set the pool size before any worker is started, as in a burst process."""
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "from dolphin_core import set_num_threads; "
                "assert set_num_threads(2) == 2; assert set_num_threads(3) == 2"
            ),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="positive"):
        core.set_num_threads(0)


def test_normalize_strided_vectors():
    z = stack(7).transpose(1, 2, 0)[:, ::-1]
    z[2, 1, 4] = np.nan
    z[0, 0, 0] = 0
    actual = core.unit_phases(z)
    assert actual.flags.c_contiguous
    np.testing.assert_allclose(actual, np.exp(1j * np.angle(z)), atol=3e-7)


def test_odd_pixel_stride():
    """Keep odd f32 record strides intact when packing complex eigenvectors."""
    vectors = core.run_cpl(
        stack(),
        HALF,
        STEP,
        nearest_n_coherence=2,
        use_evd=True,
        compute_crlb=False,
        flatten=False,
    ).cpx_phase
    assert vectors.strides[-1] % vectors.itemsize != 0
    np.testing.assert_allclose(
        core.unit_phases(vectors), np.exp(1j * np.angle(vectors)), atol=3e-7
    )


@pytest.mark.skipif(os.environ.get("DOLPHIN_TEST_GPU") != "1", reason="GPU only")
@pytest.mark.parametrize("n", [16, 17, 22, 25, 30, 31, 32, 33])
def test_gpu_weighted_covariance_tiles(n):
    """Cover tile tails, circular pairs and opposite dates in even stacks."""
    slcs = stack(n)
    weights = np.zeros((4, 7, 5, 7), dtype="f4")
    weights[..., ::2, ::2] = 0.5
    weights[..., -1, -1] = 2
    options = {
        "half_window": HALF,
        "strides": STEP,
        "neighbor_arrays": weights,
        "reference_idx": n - 1,
        "use_evd": True,
        "compute_crlb": False,
        "flatten": False,
    }
    cpu = core.run_cpl(slcs, **options)
    check_fields(core.run_cpl(slcs, backend="cubecl", **options), cpu)


@pytest.mark.skipif(os.environ.get("DOLPHIN_TEST_GPU") != "1", reason="GPU only")
@pytest.mark.parametrize("n", [25, 48, 49])
def test_batched_solver(n):
    """Exercise sparse host retries and the workgroup memory limit."""
    slcs = stack(n)
    # A missing date in just one independent window must not change its peers.
    slcs[2, 5:10, 5:10] = 0
    kwargs = {
        "half_window": (2, 2),
        "strides": (5, 5),
        "use_evd": False,
        "compute_crlb": True,
        "beta": 0.3,
        "flatten": False,
        "reference_idx": n // 2,
        "nearest_n_coherence": 2,
    }
    cpu = core.run_cpl(slcs, **kwargs)
    gpu = core.run_cpl(slcs, backend="cubecl", **kwargs)
    assert np.count_nonzero(~np.isfinite(gpu.temp_coh)) == 1
    assert np.count_nonzero(np.isfinite(gpu.crlb_std_dev)) == 5 * n
    check_fields(gpu, cpu)


@pytest.mark.skipif(os.environ.get("DOLPHIN_TEST_GPU") != "1", reason="GPU only")
def test_missing_device():
    """Reject an invalid device instead of silently using the CPU."""
    with pytest.raises((ValueError, RuntimeError), match="device"):
        core.run_cpl(stack(), HALF, STEP, backend="cubecl", cubecl_device=10_000)


@pytest.mark.parametrize(
    ("shape", "window"),
    [
        ((1, 1), (11, 11)),
        ((3, 4), (11, 2)),
        ((37, 53), (1, 1)),
        ((531, 504), (9, 13)),
    ],
)
def test_phase_correlation(shape, window):
    """Match the reference at invalid pixels, edges and internal stripe seams."""
    from dolphin.interferogram import estimate_correlation_from_phase

    rng = np.random.default_rng(35)
    a = rng.standard_normal((*shape, 2), dtype="f4").view("c8")[..., 0]
    if a.size >= 10:
        a.flat[:8] = [
            0j,
            1j,
            np.nan,
            complex(1, np.nan),
            complex(-0.0, -0.0),
            1e-33j,
            1e28 + 5e28j,
            complex(-np.inf, 5.0),
        ]
        a[::17, ::31] = 0
    expected = estimate_correlation_from_phase(a[:, ::-1], window)
    actual = core.phase_correlation(a[:, ::-1], window)
    assert actual.dtype == np.float32
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=3e-7)
    assert np.all(actual[a[:, ::-1] == 0] == 0)


def test_conjugate_product():
    """Round the two products only after addition, even for strided SLCs."""
    a, b = stack(2)[:, ::-1]
    expected = (a.astype("c16") * b.conj()).astype("c8")
    assert not np.array_equal(expected, a * b.conj())
    actual = core.conjugate_product(a, b)
    assert actual.dtype == np.complex64
    np.testing.assert_array_equal(expected, actual)
    for bad in (a.real, a.T, a[None], a.ravel()):
        with pytest.raises(ValueError, match="aligned"):
            core.conjugate_product(a, bad)
    with pytest.raises(ValueError, match="nonempty"):
        core.conjugate_product(a[:0], b[:0])


def test_correlation_sparse_stripes():
    """Retain the full Gaussian halo near irregular zero and NaN borders."""
    from dolphin.interferogram import estimate_correlation_from_phase

    rng = np.random.default_rng(22)
    phase = np.zeros((650, 537), dtype="c8")
    phase[:, 350:] = np.nan
    phase[200:320, 115:246] = np.exp(1j * rng.random((120, 131)))
    phase[317, -1] = -1j
    phase[329, 320] = 1j
    phase[112, 0] = complex(0, np.nan)
    phase[116, 4] = complex(-0.0, 0.0)
    phase[117, 8] = -1.0
    actual = core.phase_correlation(phase)
    expected = estimate_correlation_from_phase(phase, (11, 11))
    np.testing.assert_allclose(actual, expected, atol=3e-7, rtol=3e-7)


def test_correlation_validation():
    """Reject incompatible images or window sizes."""
    with pytest.raises(ValueError, match="complex"):
        core.phase_correlation(np.ones((5, 4)))
    with pytest.raises(ValueError, match="positive window"):
        core.phase_correlation(np.ones((4, 5), dtype="c8"), (0, 3))
    with pytest.raises(ValueError, match="nonempty"):
        core.phase_correlation(np.ones((0, 5), dtype="c8"))


def test_native_block_does_not_load_workflow_dependencies():
    """Exercise the public block API with only the native wheel and NumPy."""
    import subprocess
    import sys

    code = """
import sys

for name in ("jax","numba","scipy","osgeo"):
    sys.modules[name] = None

import numpy as np
from dolphin import HalfWindow, Strides, shp
from dolphin.phase_link import run_phase_linking

rng = np.random.default_rng(411)
samples = rng.standard_normal((8,16,21,2),dtype="f4").view("c8")[...,0]
samples += samples[:1]
amplitude = np.abs(samples)
mask = np.zeros((16,21), bool)
mask[5,8] = True
half = HalfWindow(3,4)
step = Strides(2,3)
for method in ("glrt","ks","gaussian","rect"):
    neighbors = shp.estimate_neighbors(
        halfwin_rowcol=tuple(half), strides=step, alpha=.001, nslc=8,
        amp_stack=amplitude, method=method, backend="rust",
    )
    out = run_phase_linking(
        samples, half, step, neighbor_arrays=neighbors, ps_mask=mask,
        avg_mag=amplitude.mean(axis=0), backend="rust", flatten=False,
        uncertainty_block_grid=(2,3),
    )
    assert np.isfinite(out.cpx_phase).any()
    assert np.isfinite(out.uncertainty.factor).any()
    assert out.uncertainty.factor.shape == (8,7,8,6)
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("n,iterations", [(4, 1), (7, 20), (25, 20), (78, 20)])
def test_native_inversion(n, iterations):
    """Compare the fixed-budget solution and both residual products on a network."""
    from dolphin import timeseries as ts

    rng = np.random.default_rng(125)
    edges = [(a, b) for a in range(n) for b in range(a + 1, min(a + 4, n))]
    # Reverse one row and use an interior temporal reference.
    edges[0] = edges[0][::-1]
    a = np.zeros((len(edges), n), np.float32)
    for i, (ref, sec) in enumerate(edges):
        a[i, ref] = -1
        a[i, sec] = 1
    a = np.delete(a, n // 2, axis=1)
    stack = rng.standard_normal((len(a), 3, 17), dtype=np.float32)
    stack[:, 0, 3] = 0
    stack[::4, 1, 8] += np.float32(2 * np.pi)
    x, total = ts.invert_stack_l1(a, stack, max_iter=iterations)
    residual = ts._get_residuals_per_date(a, stack, x)
    result = core.invert_l1(a, stack[:, :, ::-1], max_iter=iterations)
    np.testing.assert_allclose(result.phase[:, :, ::-1], x, atol=1.5e-4)
    np.testing.assert_allclose(result.total[:, ::-1], total, atol=1.5e-4)
    np.testing.assert_allclose(result.residuals[:, :, ::-1], residual, atol=1.5e-4)


@pytest.mark.parametrize("weighted", [True, False])
def test_native_velocity(weighted):
    """Use the same observation weights as the reference polyfit."""
    from dolphin.timeseries import estimate_velocity

    rng = np.random.default_rng(455)
    days = np.array([0.0, 3.5, 13.6, 21.0, 28.0, 46.0, 52.0])
    stack = rng.standard_normal((7, 11, 61), dtype="f4")
    weights = rng.uniform(0.1, 1.0, size=stack.shape).astype("f4") if weighted else None
    actual = core.velocity(days, stack, weights)
    expected = estimate_velocity(days, stack, weights)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=3e-5)
    if weights is not None:
        weights[1:, 0, 0] = 0
        assert np.isnan(core.velocity(days, stack, weights)[0, 0])


def test_native_inversion_validation():
    """Reject disconnected graphs and invalid weight stacks early."""
    from dolphin.workflows.config import TimeseriesOptions

    with pytest.raises(ValueError, match="disconnected"):
        core.invert_l1([[1.0, 0.0], [1.0, 0.0]], np.zeros((2, 2, 3)))
    with pytest.raises(ValueError, match="positive"):
        core.invert_l1([[1.0]], np.ones((1, 2, 3)), max_iter=0)
    with pytest.raises(ValueError, match="one time"):
        core.velocity([1.0, 2.0], np.ones((3, 1, 1)))
    with pytest.raises(ValueError, match="matching"):
        core.velocity([1.0, 2.0], np.ones((2, 1, 1)), np.ones((2, 3, 4)))
    with pytest.raises(ValueError, match="matching"):
        core.invert_l2([[1.0]], np.ones((1, 2, 3)), weights=np.ones((1, 3, 2)))
    bad = np.full((1, 2, 3), -1.0)
    with pytest.raises(ValueError, match="nonnegative"):
        core.invert_l2([[1.0]], np.ones_like(bad), weights=bad)
    assert TimeseriesOptions(method="L2", backend="rust").method == "L2"


@pytest.mark.parametrize("weighted", [False, True])
def test_native_least_squares(weighted):
    """Check non-contiguous input, a missing anchor and uneven final batches."""
    from dolphin import timeseries as ts

    rng = np.random.default_rng(114)
    pairs = [(i, j) for i in range(9) for j in range(i + 1, min(i + 4, 9))]
    a = ts.get_incidence_matrix(pairs)
    stack = rng.standard_normal((len(a), 3, 11), dtype="f4")[:, :, ::-1]
    weights = rng.uniform(0.05, 1, stack.shape).astype("f4") if weighted else None
    if weights is not None:
        weights[:3, 1, 3] = 0
        weights[4::5, 2] = 0
    result = core.invert_l2(a, stack, weights)
    phase, cost = ts.invert_stack(a, stack, weights)
    np.testing.assert_allclose(result.phase, phase, atol=1e-5)
    np.testing.assert_allclose(result.total, cost, atol=2e-5)
    resids = ts._get_residuals_per_date(a, stack, phase)
    np.testing.assert_allclose(result.residuals, resids, atol=3e-5)
    for i, j in np.ndindex(stack.shape[1:]):
        b = stack[:, i, j]
        scale = 1 if weights is None else np.sqrt(weights[:, i, j, None])
        expected = np.linalg.lstsq(a * scale, b[:, None] * scale, rcond=None)[0]
        np.testing.assert_allclose(
            result.phase[:, i, j], expected[:, 0], rtol=1e-6, atol=1e-6
        )


def test_l2_all_subnetworks():
    """Compare every censoring pattern of a five-date network to a dense solve."""
    from dolphin import timeseries as ts

    pairs = [(i, j) for i in range(5) for j in range(i + 1, min(i + 3, 5))]
    a = ts.get_incidence_matrix(pairs)
    flags = np.arange(2 ** len(a)) >> np.arange(len(a))[:, None]
    rng = np.random.default_rng(412)
    weights = ((flags & 1) * rng.uniform(0.1, 3, flags.shape)).astype("f4")
    values = rng.standard_normal(flags.shape, dtype="f4")
    fit = core.invert_l2(a, values[:, None, :], weights[:, None, :])
    for k, (w, y) in enumerate(zip(weights.T, values.T, strict=True)):
        scale = np.sqrt(w.astype("f8"))
        design = scale[:, None] * a
        expected = np.linalg.lstsq(design, y * scale, rcond=None)[0]
        phase = fit.phase[:, 0, k]
        np.testing.assert_allclose(phase, expected, atol=2e-6)
        np.testing.assert_array_equal(phase[~design.any(axis=0)], 0)
        cost = np.sum(w * (a @ expected - y) ** 2)
        np.testing.assert_allclose(fit.total[0, k], cost, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("backend", ["jax", "rust"])
@pytest.mark.parametrize("aux", ["labels", "correlation", "none"])
def test_l2_raster_inversion(tmp_path, backend, aux):
    """Reference a network and exclude an outlier using labels or low coherence."""
    from dolphin import io, timeseries

    dates = ["20240301", "20240313", "20240325"]

    def write(i, j, image, suffix, nodata):
        path = tmp_path / f"{dates[i]}_{dates[j]}.{suffix}.tif"
        io.write_arr(
            arr=image,
            output_name=path,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
            nodata=nodata,
        )
        return path

    unw, labels, cor = [], [], []
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        phase = np.full((3, 5), 2 + j - i, dtype="f4")
        phase[0, 0] = 2
        valid = np.ones_like(phase, dtype="uint8")
        if i == 1:
            phase[1, 2] += 9
            valid[1, 2] = 0
        if j == 2:
            valid[2, 4] = 0
        unw.append(write(i, j, phase, "unw", np.nan))
        labels.append(write(i, j, valid, "conncomp", 0))
        cor.append(write(i, j, np.where(valid, 0.8, 0.1).astype("f4"), "cor", 0))
    out = tmp_path / "results"
    out.mkdir()
    paths, _ = timeseries.invert_unw_network(
        unw,
        reference=(0, 0),
        output_dir=out,
        method="L2",
        backend=backend,
        conncomp_file_list=labels if aux == "labels" else None,
        cor_file_list=cor if aux == "correlation" else None,
        cor_threshold=0.5,
        num_threads=1,
    )
    result = np.stack([io.load_gdal(p) for p in paths])
    # Dolphin flips the interferometric phase for the LOS convention.
    np.testing.assert_allclose(result[:, 1, 1], [-1, -2], atol=1e-5)
    if aux == "none":
        np.testing.assert_allclose(result[:, 1, 2], [2, -5], atol=1e-5)
    else:
        np.testing.assert_allclose(result[:, 1, 2], [-1, -2], atol=1e-5)
        assert np.isnan(result[:, 2, 4]).all()
    total = io.load_gdal(out / "unw_inversion_residuals.tif")
    np.testing.assert_allclose(total[1, 2], 27 if aux == "none" else 0, atol=1e-5)


def test_scan_chunk_boundaries():
    """Catch missing samples in either component and the last partial batch."""
    data = np.zeros((2, 257, 257), dtype="c8")
    data[0, 0, 0] = complex(np.inf, -np.inf)
    assert not core.has_nan(data)
    for offset in [65535, 65536, -1]:
        for z in (complex(np.nan, 1), complex(0, np.nan), complex(np.inf, np.nan)):
            data.flat[offset] = z
            assert core.has_nan(data)
        data.flat[offset] = 0
    assert not core.has_nan(data)


def test_weight_validation_partial_batch():
    """Validate even sparse tail weights before choosing an execution path."""
    data = np.ones((2, 257, 257), dtype="c8")
    weights = np.full((1, 1, 257, 257), -0.0, dtype="f4")
    weights[0, 0, 0, 0] = 1.0
    options = {"half_window": (128, 128), "strides": (257, 257), "use_evd": True}
    actual = core.run_cpl(data, neighbor_arrays=weights, **options)
    np.testing.assert_allclose(actual.cpx_phase, 1 / np.sqrt(2), atol=1e-6)
    for invalid in (-1.0, np.nan, np.inf, -np.inf):
        weights.flat[-1] = invalid
        with pytest.raises(ValueError, match="weights"):
            core.run_cpl(data, neighbor_arrays=weights, **options)
