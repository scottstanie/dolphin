import datetime
from pathlib import Path

import pytest

from dolphin import stack
from dolphin.io import _readers
from dolphin.phase_link import simulate
from dolphin.utils import gpu_is_available
from dolphin.workflows import single

GPU_AVAILABLE = gpu_is_available()
simulate._seed(1234)


@pytest.mark.parametrize("write_extra", [False, True])
def test_sequential_gtiff(tmp_path, slc_file_list, write_extra: bool):
    """Run through the sequential estimation with a GeoTIFF stack."""
    vrt_file = tmp_path / "slc_stack.vrt"
    files = slc_file_list[:3]
    vrt_stack = _readers.VRTStack(files, outfile=vrt_file)
    is_compressed = [False] * len(files)
    ministack = stack.MiniStackInfo(
        file_list=vrt_stack.file_list,
        dates=vrt_stack.dates,
        is_compressed=is_compressed,
    )

    hy, hx = 1, 2
    half_window = {"x": hx, "y": hy}
    strides = {"x": 1, "y": 1}
    output_folder = tmp_path / "single"
    single.run_wrapped_phase_single(
        vrt_stack=vrt_stack,
        ministack=ministack,
        output_folder=output_folder,
        half_window=half_window,
        strides=strides,
        shp_method="rect",
        write_crlb=write_extra,
        write_closure_phase=write_extra,
    )

    assert output_folder.exists()
    # Check that all the expected outputs are there
    assert len(list(output_folder.glob("2*.slc.tif"))) == 3
    assert len(list(output_folder.glob("compressed_*tif"))) == 1
    assert len(list(output_folder.glob("temporal_coherence*tif"))) == 1


def _duplicate_compressed_base_ministack() -> stack.MiniStackInfo:
    """Build a ministack with two compressed SLCs sharing base date 20220101.

    Mirrors the ``CompressedSlcPlan.ALWAYS_FIRST`` sequential case where every
    compressed SLC carries the same base (reference) phase date.
    """
    ref = datetime.datetime(2022, 1, 1)
    return stack.MiniStackInfo(
        file_list=[Path(f"f{i}.tif") for i in range(5)],
        dates=[
            [ref, datetime.datetime(2022, 1, 1), datetime.datetime(2022, 1, 2)],
            [ref, datetime.datetime(2022, 1, 2), datetime.datetime(2022, 1, 3)],
            [datetime.datetime(2022, 1, 3)],
            [datetime.datetime(2022, 1, 4)],
            [datetime.datetime(2022, 1, 5)],
        ],
        is_compressed=[True, True, False, False, False],
    )


def test_get_multilooked_coherence_output_info_all_real():
    ms = stack.MiniStackInfo(
        file_list=[Path(f"f{i}.tif") for i in range(4)],
        dates=[[datetime.datetime(2022, 1, i + 1)] for i in range(4)],
        is_compressed=[False] * 4,
    )
    fns, bands = single._get_multilooked_coherence_output_info(ms, n=2)
    # For 4 SLCs, n=2: pairs (0,1),(1,2),(2,3),(0,2),(1,3) — all have distinct dates.
    assert bands == [0, 1, 2, 3, 4]
    assert fns == [
        "multilooked_coherence_20220101_20220102.tif",
        "multilooked_coherence_20220102_20220103.tif",
        "multilooked_coherence_20220103_20220104.tif",
        "multilooked_coherence_20220101_20220103.tif",
        "multilooked_coherence_20220102_20220104.tif",
    ]


def test_get_multilooked_coherence_output_info_duplicate_compressed_base():
    ms = _duplicate_compressed_base_ministack()
    fns, bands = single._get_multilooked_coherence_output_info(ms, n=2)
    # Raw pairs for 5 SLCs, n=2: (0,1),(1,2),(2,3),(3,4),(0,2),(1,3),(2,4).
    # (0,1) is dropped: both compressed SLCs carry base date 20220101 → self-pair.
    # (0,2) is dropped: same filename as (1,2) — both yield 20220101_20220103.
    assert bands == [1, 2, 3, 5, 6]
    assert fns == [
        "multilooked_coherence_20220101_20220103.tif",
        "multilooked_coherence_20220103_20220104.tif",
        "multilooked_coherence_20220104_20220105.tif",
        "multilooked_coherence_20220101_20220104.tif",
        "multilooked_coherence_20220103_20220105.tif",
    ]
    assert len(fns) == len(set(fns))


def test_get_closure_phase_output_info_all_real():
    ms = stack.MiniStackInfo(
        file_list=[Path(f"f{i}.tif") for i in range(5)],
        dates=[[datetime.datetime(2022, 1, i + 1)] for i in range(5)],
        is_compressed=[False] * 5,
    )
    fns, bands = single._get_closure_phase_output_info(ms)
    # 5 SLCs → 3 triplets (0,1,2), (1,2,3), (2,3,4), all with distinct dates.
    assert bands == [0, 1, 2]
    assert fns == [
        "closure_phase_20220101_20220102_20220103.tif",
        "closure_phase_20220102_20220103_20220104.tif",
        "closure_phase_20220103_20220104_20220105.tif",
    ]


def test_get_closure_phase_output_info_duplicate_compressed_base():
    ms = _duplicate_compressed_base_ministack()
    fns, bands = single._get_closure_phase_output_info(ms)
    # Triplets (i, i+1, i+2) for 5 SLCs → i in {0, 1, 2}.
    # i=0 → (20220101, 20220101, 20220103) dropped: d0 == d1.
    # i=1 → (20220101, 20220103, 20220104) kept.
    # i=2 → (20220103, 20220104, 20220105) kept.
    assert bands == [1, 2]
    assert fns == [
        "closure_phase_20220101_20220103_20220104.tif",
        "closure_phase_20220103_20220104_20220105.tif",
    ]
    assert len(fns) == len(set(fns))


def test_run_single_closure_phase_duplicate_compressed_base(tmp_path, slc_file_list):
    """Two compressed SLCs sharing a base date must not yield degenerate triplets."""
    vrt_file = tmp_path / "slc_stack.vrt"
    files = slc_file_list[:5]
    vrt_stack = _readers.VRTStack(files, outfile=vrt_file)

    ms = _duplicate_compressed_base_ministack()
    ministack = stack.MiniStackInfo(
        file_list=vrt_stack.file_list,
        dates=ms.dates,
        is_compressed=ms.is_compressed,
    )

    output_folder = tmp_path / "single"
    single.run_wrapped_phase_single(
        vrt_stack=vrt_stack,
        ministack=ministack,
        output_folder=output_folder,
        half_window={"x": 2, "y": 1},
        strides={"x": 1, "y": 1},
        shp_method="rect",
        write_crlb=False,
        write_closure_phase=True,
    )

    closure_files = sorted((output_folder / "closure_phases").glob("*.tif"))
    names = [p.name for p in closure_files]
    # No degenerate triplet (any two dates equal) was written.
    for name in names:
        # name looks like "closure_phase_<d0>_<d1>_<d2>.tif"
        d0, d1, d2 = name.removeprefix("closure_phase_").removesuffix(".tif").split("_")
        assert len({d0, d1, d2}) == 3, f"Degenerate triplet written: {name}"
    assert len(names) == len(set(names))
    assert set(names) == {
        "closure_phase_20220101_20220103_20220104.tif",
        "closure_phase_20220103_20220104_20220105.tif",
    }


def test_run_single_nearest_n_coherence_duplicate_compressed_base(
    tmp_path, slc_file_list
):
    """Two compressed SLCs sharing a base date must not yield colliding rasters."""
    vrt_file = tmp_path / "slc_stack.vrt"
    files = slc_file_list[:5]
    vrt_stack = _readers.VRTStack(files, outfile=vrt_file)

    ms = _duplicate_compressed_base_ministack()
    # Swap in the real on-disk file paths (the VRT reader is what matters for I/O;
    # `dates`/`is_compressed` drive the filename generation we are testing).
    ministack = stack.MiniStackInfo(
        file_list=vrt_stack.file_list,
        dates=ms.dates,
        is_compressed=ms.is_compressed,
    )

    output_folder = tmp_path / "single"
    single.run_wrapped_phase_single(
        vrt_stack=vrt_stack,
        ministack=ministack,
        output_folder=output_folder,
        half_window={"x": 2, "y": 1},
        strides={"x": 1, "y": 1},
        shp_method="rect",
        write_crlb=False,
        write_closure_phase=False,
        nearest_n_coherence=2,
    )

    coh_files = sorted((output_folder / "multilooked_coherence").glob("*.tif"))
    names = [p.name for p in coh_files]
    # No self-date pair written, and every filename is unique on disk.
    assert "multilooked_coherence_20220101_20220101.tif" not in names
    assert len(names) == len(set(names))
    assert set(names) == {
        "multilooked_coherence_20220101_20220103.tif",
        "multilooked_coherence_20220103_20220104.tif",
        "multilooked_coherence_20220104_20220105.tif",
        "multilooked_coherence_20220101_20220104.tif",
        "multilooked_coherence_20220103_20220105.tif",
    }


def test_read_ahead():
    """Keep each halo paired with its indices and propagate read errors."""
    from threading import Event

    import numpy as np

    from dolphin.io import BlockIndices

    second_read = Event()
    reads = []

    class Reader:
        shape = (3, 12, 5)

        def __getitem__(self, key):
            start = key[1].start
            reads.append(start)
            if start == 4:
                second_read.set()
            if start == 8:
                raise OSError("test input failure")
            return np.full((3, 4, 5), start, np.complex64)

    blocks = [(BlockIndices(i, i + 4, 0, 5),) * 5 for i in (0, 4, 8)]
    stream = single._read_blocks(Reader(), blocks, (4, 5))
    block, data = next(stream)
    assert block is blocks[0]
    np.testing.assert_equal(data, 0)
    assert second_read.wait(5)
    assert reads == [0, 4]
    block, data = next(stream)
    assert block is blocks[1]
    np.testing.assert_equal(data, 4)
    with pytest.raises(OSError, match="test input failure"):
        next(stream)


@pytest.mark.parametrize("zstd_level", [None, 1])
def test_native_direct_output_matches_repacking(
    tmp_path, slc_file_list, monkeypatch, zstd_level
):
    """Round linked and closure phases once and honor supported half-float TIFFs."""
    import numpy as np

    from dolphin import io

    pytest.importorskip("dolphin_core")
    from osgeo import gdal

    driver = gdal.GetDriverByName("GTiff")
    if zstd_level and "<Value>ZSTD</Value>" not in driver.GetMetadataItem(
        "DMD_CREATIONOPTIONLIST"
    ):
        pytest.skip("GDAL lacks ZSTD")
    vrt = _readers.VRTStack(slc_file_list[:5], outfile=tmp_path / "stack.vrt")
    info = stack.MiniStackInfo(
        file_list=vrt.file_list,
        dates=vrt.dates,
        is_compressed=[False] * vrt.shape[0],
    )
    opts = {
        "vrt_stack": vrt,
        "ministack": info,
        "half_window": {"y": 2, "x": 3},
        "strides": {"y": 1, "x": 2},
        "use_evd": True,
        "flatten": False,
        "write_crlb": True,
        "write_closure_phase": True,
        "nearest_n_coherence": 2,
        "block_shape": (12, 14),
        "backend": "rust",
        "zstd_level": zstd_level,
    }

    def unexpected_repack(*args, **kwargs):
        pytest.fail("Direct output should not launch repacking workers")

    monkeypatch.setattr(io, "repack_rasters", unexpected_repack)
    direct = tmp_path / "direct"
    single.run_wrapped_phase_single(**opts, output_folder=direct)
    for path in [*direct.glob("*.slc.tif"), *direct.glob("compressed_*.tif")]:
        ds = gdal.Open(str(path))
        assert ds.GetMetadataItem("COMPRESSION", "IMAGE_STRUCTURE") == (
            "ZSTD" if zstd_level else "LZW"
        )
    # Repeating mantissa rounding must leave the stored samples unchanged.
    for pattern, keep_bits in (("*.slc.tif", 12), ("closure_phases/*.tif", 10)):
        paths = list(direct.glob(pattern))
        assert paths
        for path in paths:
            data = io.load_gdal(path)
            rounded = data.copy()
            io.round_mantissa(rounded, keep_bits=keep_bits)
            np.testing.assert_array_equal(data, rounded)
    for folder in ("crlb", "multilooked_coherence"):
        paths = list((direct / folder).glob("*.tif"))
        assert paths
        for path in paths:
            repacked = io.repack_raster(
                path, output_dir=tmp_path / "repacked", use_16_bits=True
            )
            np.testing.assert_array_equal(io.load_gdal(path), io.load_gdal(repacked))


@pytest.mark.parametrize("backend", ["jax", "rust"])
def test_empty_window_output_masks(tmp_path, slc_file_list, backend):
    """Mask an unsupported estimate and keep a valid constant reflector."""
    import numpy as np

    from dolphin import io

    if backend == "rust":
        pytest.importorskip("dolphin_core")
    files = slc_file_list[:4]
    samples = np.ones((5, 10), dtype="c8")
    samples[:, 1:4] = 0
    for f in files:
        io.write_block(samples, f, 0, 0)
    vrt = _readers.VRTStack(files, outfile=tmp_path / "stack.vrt")
    info = stack.MiniStackInfo(
        file_list=vrt.file_list, dates=vrt.dates, is_compressed=[False] * len(files)
    )
    folder = tmp_path / "linked"
    single.run_wrapped_phase_single(
        vrt_stack=vrt,
        ministack=info,
        output_folder=folder,
        half_window={"y": 1, "x": 1},
        strides={"y": 1, "x": 1},
        use_evd=True,
        flatten=False,
        write_crlb=False,
        write_closure_phase=False,
        backend=backend,
    )
    for kind in ("compressed", "eigenvalues", "closure_phase_coh"):
        path = next(folder.glob(f"{kind}_*.tif"))
        band = io.load_gdal(path, band=1, masked=True)
        assert np.ma.is_masked(band[2, 2]), kind
        assert np.isfinite(band[2, 7]), kind
        assert band[2, 7].real > 0, kind
    # An exactly constant amplitude has valid dispersion zero.
    dispersion = io.load_gdal(
        next(folder.glob("compressed_*.tif")), band=2, masked=True
    )
    assert dispersion[2, 7] == 0
