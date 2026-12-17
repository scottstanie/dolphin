"""Verify single-pass scatterer selection, including masks and the last strides."""

import numpy as np
import pytest

from dolphin import HalfWindow, Strides, io, ps
from dolphin.workflows import single
from dolphin.workflows._inline_ps import InlinePS
from dolphin.workflows.config import DisplacementWorkflow

pytest.importorskip("dolphin_core")


@pytest.mark.parametrize("block_shape", [(36, 36), (35, 37), (120, 144)])
def test_inline_ps_matches_two_pass(tmp_path, block_shape):
    """Match all saved rasters and the values seen by the GLRT per halo."""
    rng = np.random.default_rng(217)
    shape = (83, 119)
    stride = Strides(3, 6)
    data = rng.normal(size=(6, *shape, 2)).astype("f4").view("c8")[..., 0]
    data += 3 * data[:1]
    data[:, :4, :10] = 0
    data[-1, -2, -4] = np.nan
    data[:, 19, 4] = 3j
    bad = np.zeros(shape, dtype=bool)
    # The top left phase block *and its halo* can be skipped for the
    # small block shapes. Several boundary windows still need PS samples.
    bad[:72, :76] = True
    bad[-4:, :] = True
    files = []
    for i, arr in enumerate(data, 1):
        path = tmp_path / f"202401{i:02d}.tif"
        io.write_arr(
            arr=arr,
            output_name=path,
            nodata=0,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
        )
        files.append(path)
    cfg = DisplacementWorkflow(
        cslc_file_list=files,
        work_directory=tmp_path / "out",
        output_options={"strides": stride._asdict()},
        worker_settings={"block_shape": block_shape},
    )
    cfg.create_dir_tree()
    vrt = io.VRTStack(files, outfile=tmp_path / "stack.vrt", keep_open=True)
    inline = InlinePS(cfg, shape, bad)
    refs = {k: tmp_path / p.name for k, p in inline.outputs.items()}
    ps.create_ps(
        reader=vrt,
        like_filename=vrt.outfile,
        output_file=refs["ps"],
        output_amp_mean_file=refs["amp_mean"],
        output_amp_dispersion_file=refs["amp_dispersion"],
        amp_dispersion_threshold=cfg.ps_options.amp_dispersion_threshold,
        nodata_mask=bad,
        block_shape=block_shape,
    )
    expected_ps = single._get_ps_mask(refs["ps"], *shape)
    expected_mean, expected_var = single._get_amp_mean_variance(
        refs["amp_mean"], refs["amp_dispersion"]
    )
    tmp = tmp_path / "stage"
    tmp.mkdir()
    inline.setup(tmp, vrt.outfile)
    manager = io.StridedBlockManager(
        arr_shape=shape,
        block_shape=block_shape,
        strides=stride,
        half_window=HalfWindow(5, 11),
    )
    blocks = list(manager.iter_blocks())
    needed = [b for b in blocks if not inline.can_skip(*b[2])]
    assert (len(needed) < len(blocks)) == (block_shape[0] < shape[0])
    writer = io.BackgroundBlockWriter(max_open_files=3)
    try:
        for block, slcs in single._read_blocks(vrt, needed, block_shape, inline):
            rows, cols = block[2]
            selected, mean, var = inline.process(slcs, rows, cols, writer)
            np.testing.assert_array_equal(selected, expected_ps[rows, cols])
            np.testing.assert_array_equal(mean, expected_mean[rows, cols])
            np.testing.assert_array_equal(var, expected_var[rows, cols])
    finally:
        writer.notify_finished()
    inline.finish()
    for name, path in inline.outputs.items():
        np.testing.assert_array_equal(io.load_gdal(path), io.load_gdal(refs[name]))
        assert io.get_raster_nodata(path) == io.get_raster_nodata(refs[name])
