"""Test reference choice under spatially varying integer loop errors."""

from pathlib import Path

import numpy as np
import pytest

from dolphin import io, timeseries


def _network(directory: Path, cycles: np.ndarray, gauge: int = 0) -> list[Path]:
    """Create a four-edge loop with no triangles and a free phase origin."""
    directory.mkdir()
    paths = []
    ramp = np.arange(cycles.size).reshape(cycles.shape) * 0.07
    for i, j in [(1, 2), (1, 4), (2, 3), (3, 4)]:
        path = directory / f"2026010{i}012345_2026010{j}012345.unw.tif"
        phase = (j - i) * (ramp + 1.0)
        if j - i == 3:
            phase += 2 * np.pi * (cycles + gauge)
        io.write_arr(arr=phase.astype("float32"), output_name=path)
        paths.append(path)
    return paths


def _quality(directory: Path, shape: tuple[int, int]) -> Path:
    quality = directory / "quality.tif"
    io.write_arr(arr=np.ones(shape, dtype="float32"), output_name=quality)
    return quality


@pytest.mark.parametrize("gauge", [0, 19, -5])
def test_reject_rare_cycle_at_centroid(tmp_path, gauge):
    """Keep a common nonzero closure and reject an isolated central error."""
    cycles = np.ones((7, 7))
    cycles[3, 3] = 0
    paths = _network(tmp_path / "network", cycles, gauge)
    quality = _quality(tmp_path, cycles.shape)
    parameters = {
        "quality_file": quality,
        "output_dir": tmp_path,
        "closure_networks": [paths],
        "file_date_fmt": "%Y%m%d%H%M%S",
    }
    actual = timeseries.select_reference_point(**parameters)
    assert actual == (2, 3)
    assert timeseries.select_reference_point(**parameters) == actual
    assert (tmp_path / "reference_point.txt").read_text() == "2,3"
    (tmp_path / "reference_point.txt").write_text("3,3")
    with pytest.raises(timeseries.ReferencePointError, match="Cached reference"):
        timeseries.select_reference_point(**parameters)
    assert (tmp_path / "reference_point.txt").read_text() == "3,3"


def test_unique_joint_plurality_with_masked_and_noninteger_samples(tmp_path):
    """Respect all segments and omit phase samples incompatible with linking."""
    first = np.array([[4, 4, 4, 4, 3], [2, 2, 2, 2, 3], [1, 1, 1, 1, 1.0]])
    second = np.array([[1, 2, 1, 2, 3], [4, 4, 4, 4, 3], [5, 5, 5, 5, 5.0]])
    first[2, 0] = np.nan
    second[2, 1] += 0.2
    second[2, 2] += 0.3
    second[1, 2] = 1
    networks = [_network(tmp_path / str(i), a) for i, a in enumerate([first, second])]
    actual = timeseries.select_reference_point(
        quality_file=_quality(tmp_path, first.shape),
        output_dir=tmp_path,
        closure_networks=networks,
        file_date_fmt="%Y%m%d%H%M%S",
    )
    assert actual == (1, 1)


def test_tied_or_missing_closures(tmp_path):
    """Fail explicitly when the expected loop evidence is unavailable."""
    cycles = np.array([[0, 0], [1, 1]])
    paths = _network(tmp_path / "network", cycles)
    parameters = {
        "quality_file": _quality(tmp_path, cycles.shape),
        "output_dir": tmp_path,
        "file_date_fmt": "%Y%m%d%H%M%S",
    }
    with pytest.raises(timeseries.ReferencePointError, match="No unique"):
        timeseries.select_reference_point(**parameters, closure_networks=[paths])
    with pytest.raises(timeseries.ReferencePointError, match="redundant"):
        timeseries.select_reference_point(**parameters, closure_networks=[paths[:-1]])
    assert not (tmp_path / "reference_point.txt").exists()


def test_real_inversion_selects_representative_origin(tmp_path):
    """Use a coherent reference on the Rust inversion, including custom dates."""
    cycles = np.zeros((7, 7))
    cycles[3, 3] = 1
    paths = _network(tmp_path / "network", cycles)
    outputs, _, ref = timeseries.run(
        unwrapped_paths=paths,
        conncomp_paths=None,
        output_dir=tmp_path / "ts",
        quality_file=_quality(tmp_path, cycles.shape),
        reference_by_closure=True,
        backend="rust",
        file_date_fmt="%Y%m%d%H%M%S",
        add_overviews=False,
        num_threads=1,
    )
    assert ref == (2, 3)
    assert len(outputs) == 3
    measured = io.load_gdal(outputs[-1])
    # Outputs use positive-toward phase, opposite to the pair differences.
    np.testing.assert_allclose(measured[2, 4], -3 * 0.07, atol=1e-4)
