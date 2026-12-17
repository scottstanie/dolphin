"""Exercise the optional direct HDF5 chunk reader against the GDAL VRT."""

import h5py
import numpy as np
import pytest
from make_netcdf import create_test_nc

from dolphin import io
from dolphin.io._h5_chunks import open_h5_windows

core = pytest.importorskip("dolphin_core")


def _stack(tmp_path, **options):
    rng = np.random.default_rng(548)
    z = rng.standard_normal((3, 53, 81, 2), dtype="f4").view("c8")[..., 0]
    z[1, 3, 11] = np.nan
    z[2, 50, 80] = -1j
    files = []
    for i, band in enumerate(z):
        path = tmp_path / f"t042_088917_iw3_2024010{i + 1}.h5"
        create_test_nc(
            path,
            subdir="/data",
            data_ds_name="VV",
            data=band,
            dataset_options=options,
        )
        files.append(path)
    return io.VRTStack(files, subdataset="/data/VV", outfile=tmp_path / "slc.vrt"), z


def test_jax_chunk_reader_shares_ps_pass(tmp_path, monkeypatch):
    """Opting into native I/O also avoids the GDAL PS pass with a JAX solver."""
    from dolphin import ps
    from dolphin.workflows import wrapped_phase
    from dolphin.workflows.config import DisplacementWorkflow

    stack, data = _stack(tmp_path, chunks=(16, 20), shuffle=True, compression="gzip")
    cfg = DisplacementWorkflow(
        cslc_file_list=stack.file_list,
        work_directory=tmp_path / "test",
        input_options={"subdataset": "/data/VV"},
        phase_linking={
            "backend": "jax",
            "half_window": {"y": 2, "x": 3},
            "use_evd": True,
            "write_crlb": False,
            "shp_method": "rect",
        },
        output_options={"strides": {"y": 2, "x": 3}},
        interferogram_network={"max_bandwidth": 1},
        worker_settings={"gpu_enabled": False, "h5_chunk_reader": True},
    )
    cfg.create_dir_tree()
    monkeypatch.setattr(ps, "create_ps", lambda **kw: pytest.fail("separate PS pass"))
    result = wrapped_phase.run(cfg)
    assert result.ps_looked_file.exists()
    assert result.amp_disp_looked_file.exists()
    assert len(result.ifg_file_list) == 2
    _, dispersion, selected = ps.calc_ps_block(
        np.abs(data), cfg.ps_options.amp_dispersion_threshold, min_count=len(data)
    )
    expected = np.where(dispersion == 0, 255, selected)
    np.testing.assert_array_equal(io.load_gdal(cfg.ps_options._output_file), expected)


def test_raw_chunk_windows(tmp_path):
    """Check unaligned windows, padding, negative indices and partial chunks."""
    stack, expected = _stack(
        tmp_path, chunks=(16, 20), shuffle=True, compression="gzip"
    )
    with open_h5_windows(stack) as read:
        for r, c in [
            (slice(None), slice(None)),
            (slice(14, 49), slice(13, 72)),
            (slice(-4, None), slice(80, None)),
            (slice(0, 16), slice(20, 40)),
        ]:
            data = read(r, c)
            assert data.dtype == np.complex64
            np.testing.assert_array_equal(data.view("u4"), expected[:, r, c].view("u4"))
            y = slice(*r.indices(expected.shape[1]))
            x = slice(*c.indices(expected.shape[2]))
            np.testing.assert_array_equal(data, stack[..., y, x])
        with pytest.raises(ValueError, match="contiguous"):
            read(slice(None, None, 2), slice(1))


@pytest.mark.parametrize("case", ["plain", "flipped", "scaled"])
def test_reject_other_layouts(tmp_path, case):
    """Require GDAL when the HDF5 encoding or coordinate convention differs."""
    stack, _ = _stack(
        tmp_path, chunks=(8, 8), shuffle=case != "plain", compression="gzip"
    )
    with h5py.File(stack.file_list[-1], "r+") as f:
        if case == "flipped":
            f["data/y"][:] = f["data/y"][:][::-1]
        elif case == "scaled":
            f["data/VV"].attrs["scale_factor"] = 2
    with pytest.raises(ValueError, match="default GDAL"), open_h5_windows(stack):
        pytest.fail("Accepted an incompatible HDF5 dataset")


def test_invalid_chunk():
    """Reject a damaged stream and inconsistent window metadata."""
    with pytest.raises(ValueError, match="invalid zlib"):
        core.decode_h5_chunks([b"bad"], (1, 2, 3), (2, 3), (0, 0))
    with pytest.raises(ValueError, match="inconsistent chunk"):
        core.decode_h5_chunks([b"bad"], (1, 2, 3), (2, 3), (1, 1))


def test_report_corrupt_input_chunk(tmp_path, monkeypatch):
    """Locate the original payload on a later date without rereading it."""
    import hashlib

    from dolphin.io import _h5_chunks

    stack, _ = _stack(tmp_path, chunks=(16, 20), shuffle=True, compression="gzip")
    with open_h5_windows(stack) as read:
        original = _h5_chunks._read_payloads
        calls = 0

        def damage(datasets, ys, xs):
            nonlocal calls
            calls += 1
            chunks = original(datasets, ys, xs)
            # Second date, second chunk row, last chunk column.
            chunks[len(ys) * len(xs) + 2 * len(xs) - 1] = b"truncated"
            return chunks

        monkeypatch.setattr(_h5_chunks, "_read_payloads", damage)
        with pytest.raises(ValueError, match="invalid zlib") as error:
            read(slice(21, 48), slice(22, 71))
        message = str(error.value)
        assert "20240102.h5" in message and "/data/VV" in message
        assert "row 32, column 60" in message
        assert hashlib.sha256(b"truncated").hexdigest() in message
        assert calls == 1


@pytest.mark.parametrize("keep_open", [False, True])
def test_gdal_ps_retry_after_failed_chunk(tmp_path, keep_open):
    """Exercise a real GDAL block error and repeat the PS pass in place."""
    from pathlib import Path
    from shutil import copyfile

    from dolphin import ps

    stack, data = _stack(tmp_path, chunks=(16, 20), shuffle=True, compression="gzip")
    if keep_open:
        stack = io.VRTStack(
            stack.file_list,
            subdataset="/data/VV",
            outfile=tmp_path / "held.vrt",
            keep_open=True,
        )
    source = Path(stack.file_list[1])
    original = tmp_path / "original.h5"
    copyfile(source, original)
    with h5py.File(source, "r+") as f:
        f["data/VV"].id.write_direct_chunk((32, 60), b"damaged")
    outputs = {
        "output_file": tmp_path / "ps_pixels.tif",
        "output_amp_dispersion_file": tmp_path / "dispersion.tif",
        "output_amp_mean_file": tmp_path / "mean.tif",
    }

    def run():
        ps.create_ps(
            reader=stack,
            like_filename=stack.outfile,
            block_shape=(16, 20),
            disable=True,
            **outputs,
        )

    with pytest.raises(RuntimeError, match=r"IReadBlock|HDF|ReadAsArray"):
        run()
    assert not any(p.exists() for p in outputs.values())
    original.replace(source)
    run()
    assert all(p.is_file() for p in outputs.values())
    mean = io.load_gdal(outputs["output_amp_mean_file"])
    truth = np.abs(data[:, 32:48, 60:80]).mean(axis=0)
    np.testing.assert_allclose(mean[32:48, 60:80], truth, rtol=1e-3)


def test_reuse_adjacent_column(tmp_path, monkeypatch):
    """Read each shared column once and only for the same row interval."""
    from dolphin.io import _h5_chunks

    stack, expected = _stack(
        tmp_path, chunks=(16, 20), shuffle=True, compression="gzip"
    )
    calls = []
    original = _h5_chunks._read_payloads

    def track(datasets, ys, xs):
        calls.append(list(xs))
        return original(datasets, ys, xs)

    with open_h5_windows(stack) as read:
        monkeypatch.setattr(_h5_chunks, "_read_payloads", track)
        for y0, y1, x0, x1, columns in [
            (3, 48, 0, 21, [0, 20]),
            (3, 48, 20, 72, [40, 60]),
            (3, 48, 60, 81, [80]),
            (3, 48, 20, 48, [20, 40]),
            (2, 47, 40, 79, [40, 60]),
            (2, 48, 60, 81, [60, 80]),
            (2, 48, 0, 41, [0, 20, 40]),
            (2, 48, 41, 69, [40, 60]),
            (2, 48, 60, 81, [60, 80]),
            (2, 48, 80, 81, [80]),
        ]:
            result = read(slice(y0, y1), slice(x0, x1))
            assert calls[-1] == columns
            np.testing.assert_array_equal(
                result.view("u4"), expected[:, y0:y1, x0:x1].view("u4")
            )
            result.fill(0)  # Workflow masking must leave the cached data intact.


def test_boundary_failure(tmp_path, monkeypatch):
    """Report the physical origin of a bad chunk and discard stale data."""
    from dolphin.io import _h5_chunks

    stack, expected = _stack(
        tmp_path, chunks=(16, 20), shuffle=True, compression="gzip"
    )
    original = _h5_chunks._read_payloads
    calls = []

    def damage_once(datasets, ys, xs):
        calls.append(list(xs))
        chunks = original(datasets, ys, xs)
        if len(calls) == 1:
            chunks[len(ys) * len(xs)] = b"bad"
        return chunks

    with open_h5_windows(stack) as read:
        rows = slice(16, 49)
        read(rows, slice(0, 24))
        monkeypatch.setattr(_h5_chunks, "_read_payloads", damage_once)
        with pytest.raises(ValueError, match=r"20240102.h5.*row 16, column 40"):
            read(rows, slice(20, 70))
        data = read(rows, slice(20, 70))
        assert calls == [[40, 60], [20, 40, 60]]
        np.testing.assert_array_equal(data, expected[:, rows, 20:70])


def test_boundary_layout():
    """Reject swapped dimensions and non-C-contiguous columns."""
    for prefix in (np.zeros((2, 3, 2), "c8"), np.zeros((2, 2, 3), "c8", order="F")):
        with pytest.raises(ValueError, match="boundary column"):
            core.decode_h5_strip([], (2, 2, 4), (2, 3), 0, prefix)
