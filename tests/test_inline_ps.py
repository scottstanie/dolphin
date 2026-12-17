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


@pytest.mark.parametrize("corrupt,zstd", [(True, None), (False, None), (False, 1)])
def test_inline_ps_checks_tiles_before_publishing(tmp_path, corrupt, zstd):
    """Reject a lost partial tile even when the file still decodes."""
    import rasterio
    from osgeo import gdal

    driver = gdal.GetDriverByName("GTiff")
    if zstd and "<Value>ZSTD</Value>" not in driver.GetMetadataItem(
        "DMD_CREATIONOPTIONLIST"
    ):
        pytest.skip("GDAL has no ZSTD writer")
    shape = (777, 795)
    files = []
    for i in (1, 2):
        path = tmp_path / f"2024010{i}.tif"
        io.write_arr(
            arr=np.full(shape, i, dtype="complex64"),
            output_name=path,
            nodata=0,
            geotransform=(500000, 5, 0, 3500000, 0, -5),
            projection=32611,
        )
        files.append(path)
    cfg = DisplacementWorkflow(
        cslc_file_list=files,
        work_directory=tmp_path / "out",
        output_options={
            "strides": {"y": 3, "x": 6},
            "gtiff_creation_options": io.zstd_options(zstd),
        },
        worker_settings={"block_shape": (384, 384)},
    )
    cfg.create_dir_tree()
    vrt = io.VRTStack(files, outfile=tmp_path / "stack.vrt")
    stage = tmp_path / "stage"
    stage.mkdir()
    inline = InlinePS(cfg, shape, None)
    inline.setup(stage, vrt.outfile)
    manager = io.StridedBlockManager(
        arr_shape=shape,
        block_shape=(384, 384),
        strides=Strides(3, 6),
        half_window=HalfWindow(5, 11),
    )
    writer = io.BackgroundBlockWriter(max_open_files=3)
    try:
        for b in manager.iter_blocks():
            rows, cols = b[2]
            data = vrt[(slice(None), *inline.read_slices(rows, cols))]
            inline.process(data, rows, cols, writer)
    finally:
        writer.notify_finished()
    if corrupt:
        # The top half of a 256-pixel tile ending at the next 384-row block.
        io.write_block(np.zeros((128, 256), "f4"), inline.files["amp_mean"], 256, 256)
        with pytest.raises(RuntimeError, match="amp_mean"):
            inline.finish()
        assert not any(path.exists() for path in inline.outputs.values())
    else:
        inline.finish()
        with rasterio.open(inline.outputs["amp_mean"]) as src:
            assert src.block_shapes == [(384, 384)]
            assert src.compression.name.lower() == ("zstd" if zstd else "lzw")
            np.testing.assert_array_equal(src.read(1), 1.5)


@pytest.mark.parametrize(
    "value", [0j, complex(-0.0, 0), complex(np.nan, 1), complex(0, np.nan)]
)
def test_uniform_empty_block(value):
    """Keep a single observed sample or a mixture of missing values and zeros."""
    import dolphin_core

    data = np.full((7, 195, 208), value, "c8")
    assert dolphin_core.is_blank(data)
    for replacement in [1j, np.inf, 0j if np.isnan(value) else np.nan]:
        data[-1, -1, -1] = replacement
        assert not dolphin_core.is_blank(data)
        assert not dolphin_core.is_blank(data[:, ::-1, ::-1])
        data[-1, -1, -1] = value


def test_blank_window_preserves_ps_values_and_partial_strides(tmp_path, monkeypatch):
    """Keep unlooked PS samples when every linked sample in the tile is empty."""
    import dolphin_core
    import rasterio

    from dolphin import stack

    rng = np.random.default_rng(771)
    shape = (197, 197)
    files = []
    for i in range(4):
        path = tmp_path / f"2024010{i+1}.tif"
        data = np.zeros(shape, "c8")
        data[120:180, :60] = rng.normal(size=(60, 60)) + 1j
        data[:86, 89:] = np.nan
        data[-1, -1] = (i + 1) * 1j
        io.write_arr(
            arr=data,
            output_name=path,
            nodata=0,
            geotransform=(500, 10, 0, 1000, 0, -10),
            projection=32611,
        )
        files.append(path)
    vrt = io.VRTStack(files, outfile=tmp_path / "stack.vrt")
    info = stack.MiniStackInfo(
        file_list=files, dates=vrt.dates, is_compressed=[False] * len(files)
    )

    def run(name):
        cfg = DisplacementWorkflow(
            cslc_file_list=files,
            work_directory=tmp_path / name,
            output_options={"strides": {"y": 3, "x": 6}},
            worker_settings={"block_shape": (72, 72)},
        )
        cfg.create_dir_tree()
        inline = InlinePS(cfg, shape, None)
        root = tmp_path / name / "linked"
        single.run_wrapped_phase_single(
            vrt_stack=vrt,
            ministack=info,
            half_window={"y": 2, "x": 3},
            strides={"y": 3, "x": 6},
            use_evd=True,
            flatten=False,
            write_crlb=False,
            block_shape=(72, 72),
            backend="rust",
            output_folder=root,
            inline_ps=inline,
        )
        return inline

    actual = run("skip")
    # Force the ordinary scatterer calculation on every window as a control.
    monkeypatch.setattr(dolphin_core, "is_blank", lambda _: False)
    expected = run("all")
    assert len(actual._checks["ps"]) < len(expected._checks["ps"])
    for name in actual.outputs:
        with (
            rasterio.open(actual.outputs[name]) as a,
            rasterio.open(expected.outputs[name]) as b,
        ):
            np.testing.assert_array_equal(a.read(), b.read())
            np.testing.assert_array_equal(a.read_masks(), b.read_masks())
            if name == "amp_mean":
                assert a.read(1)[-1, -1] == 2.5
