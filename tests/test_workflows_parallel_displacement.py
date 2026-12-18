from __future__ import annotations

import json
import logging
import sys
from datetime import datetime

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from dolphin import io, timeseries
from dolphin.cli import main
from dolphin.workflows import parallel_displacement
from dolphin.workflows.config import (
    DisplacementWorkflow,
    ParallelDisplacementWorkflow,
    SegmentOptions,
    load_workflow,
    workflow_from_dict,
)
from dolphin.workflows.segment import plan_segments

SHAPE = (72, 80)
WAVELENGTH = 0.055


def _write(path, data, *, nodata=np.nan, x_origin=100.0):
    path.parent.mkdir(exist_ok=True, parents=True)
    dtype = np.complex64 if np.iscomplexobj(data) else np.float32
    io.write_arr(
        arr=np.asarray(data, dtype=dtype),
        output_name=path,
        nodata=nodata,
        geotransform=(x_origin, 5, 0, 200, 0, -5),
        projection=32611,
    )
    return path


@pytest.fixture(scope="module")
def slc_files(tmp_path_factory):
    """Make six daily SLCs with a phase ramp that increases with time."""
    directory = tmp_path_factory.mktemp("slcs")
    rng = np.random.default_rng(213)
    common = rng.normal(size=SHAPE) + 1j * rng.normal(size=SHAPE)
    columns = np.arange(SHAPE[1])
    files = []
    for i in range(6):
        phase = 0.001 * i * columns + 0.15 * rng.normal(size=SHAPE)
        slc = common * np.exp(1j * phase)
        files.append(_write(directory / f"2024010{i + 1}.tif", slc, nodata=0))
    return files


def _workflow_options(slc_files, work_directory, **kwargs):
    return {
        "cslc_file_list": slc_files,
        "work_directory": work_directory,
        "input_options": {"wavelength": WAVELENGTH},
        "phase_linking": {
            "half_window": {"x": 3, "y": 3},
            "use_evd": True,
            "shp_method": "rect",
            "write_crlb": False,
            "uncertainty_block_grid": (3, 3),
        },
        "ps_options": {"amp_dispersion_threshold": 0},
        "interferogram_network": {"max_bandwidth": 2},
        "timeseries_options": {"num_parallel_blocks": 1},
        "output_options": {"add_overviews": False},
        "unwrap_options": {
            "unwrap_method": "whirlwind",
            "n_parallel_jobs": 1,
            "whirlwind_options": {"num_threads": 1},
        },
        **kwargs,
    }


SEGMENT_OPTIONS = {"segment_size": 4, "overlap_size": 2}


class TestConfig:
    @pytest.mark.parametrize("segment_options", [{}, SEGMENT_OPTIONS])
    def test_load_workflow_selects_the_workflow(
        self, tmp_path, slc_files, segment_options
    ):
        args = {"cslc_file_list": slc_files, "work_directory": tmp_path / "work"}
        plain = DisplacementWorkflow(**args)
        plain.to_yaml(tmp_path / "plain.yaml")
        segmented = ParallelDisplacementWorkflow(
            **args, segment_options=segment_options, n_workers=3
        )
        segmented.to_yaml(tmp_path / "segmented.yaml")

        loaded = load_workflow(tmp_path / "plain.yaml")
        assert type(loaded) is DisplacementWorkflow
        assert loaded.model_dump() == plain.model_dump()

        loaded = load_workflow(tmp_path / "segmented.yaml")
        assert type(loaded) is ParallelDisplacementWorkflow
        assert loaded.model_dump() == segmented.model_dump()
        assert loaded.segment_options == SegmentOptions(**segment_options)
        assert loaded.n_workers == 3

    def test_workflow_from_dict(self, tmp_path, slc_files):
        args = {"cslc_file_list": slc_files, "work_directory": tmp_path}
        assert type(workflow_from_dict(args)) is DisplacementWorkflow
        assert type(workflow_from_dict({**args, "segment_options": None})) is (
            DisplacementWorkflow
        )
        cfg = workflow_from_dict({**args, "segment_options": {}})
        assert type(cfg) is ParallelDisplacementWorkflow
        assert cfg.segment_options == SegmentOptions()
        assert cfg.n_workers == 1

    @pytest.mark.parametrize("data", [None, ["cslc_file_list"], "work_directory"])
    def test_workflow_from_dict_needs_a_mapping(self, data):
        with pytest.raises(TypeError, match="mapping"):
            workflow_from_dict(data)

    @pytest.mark.parametrize("option", [{"segment_options": {}}, {"n_workers": 2}])
    def test_displacement_workflow_rejects_parallel_options(
        self, tmp_path, slc_files, option
    ):
        """Do not accept an option that `DisplacementWorkflow` does not use."""
        args = {"cslc_file_list": slc_files, "work_directory": tmp_path}
        with pytest.raises(ValueError, match="ParallelDisplacementWorkflow"):
            DisplacementWorkflow(**args, **option)
        with pytest.raises(ValueError, match="ParallelDisplacementWorkflow"):
            workflow_from_dict({**args, "n_workers": 2})

        ParallelDisplacementWorkflow(**args, **option).to_yaml(tmp_path / "cfg.yaml")
        with pytest.raises(ValueError, match="ParallelDisplacementWorkflow"):
            DisplacementWorkflow.from_yaml(tmp_path / "cfg.yaml")

        (key,) = option
        DisplacementWorkflow(**args, **{key: None})

    @pytest.mark.parametrize(
        "option, match",
        [
            ({"unwrap_options": {"run_unwrap": False}}, "run_unwrap"),
            ({"timeseries_options": {"run_inversion": False}}, "run_inversion"),
            (
                {"output_options": {"extra_reference_date": "2024-01-03"}},
                "extra_reference_date",
            ),
            ({"n_workers": 0}, "n_workers"),
            ({"segment_options": None}, "segment_options"),
            ({"segment_options": {"segment_size": 4}}, "overlap_size"),
        ],
    )
    def test_invalid_options(self, tmp_path, slc_files, option, match):
        with pytest.raises(ValueError, match=match):
            ParallelDisplacementWorkflow(
                cslc_file_list=slc_files, work_directory=tmp_path, **option
            )

    def test_velocity_needs_three_slcs(self, tmp_path, slc_files):
        args = {"cslc_file_list": slc_files[:2], "work_directory": tmp_path}
        with pytest.raises(ValueError, match="run_velocity"):
            ParallelDisplacementWorkflow(**args)
        ParallelDisplacementWorkflow(**args, timeseries_options={"run_velocity": False})

    def test_compressed_slc_inputs(self, tmp_path, slc_files):
        compressed = tmp_path / "compressed_20240101_20240101_20240103.tif"
        with pytest.raises(ValueError, match="compressed"):
            ParallelDisplacementWorkflow(
                cslc_file_list=[compressed, *slc_files], work_directory=tmp_path
            )


class TestSegmentConfig:
    @pytest.fixture
    def cfg(self, tmp_path, slc_files):
        return ParallelDisplacementWorkflow(
            **_workflow_options(
                slc_files,
                tmp_path / "work",
                segment_options=SEGMENT_OPTIONS,
                n_workers=2,
            )
        )

    @pytest.fixture
    def segment(self, cfg):
        dates = [datetime(2024, 1, day) for day in range(1, 7)]
        return plan_segments(dates, cfg.segment_options)[1]

    def test_segment_is_one_ministack_of_its_slcs(self, tmp_path, cfg, segment):
        child = parallel_displacement._segment_config(cfg, segment, tmp_path, (1, 2))

        assert type(child) is DisplacementWorkflow
        assert not child.model_extra
        assert child.cslc_file_list == cfg.cslc_file_list[2:6]
        assert child.phase_linking.ministack_size == 4
        assert child.work_directory == tmp_path / "segment_0002_0006"
        assert child.timeseries_options._directory == (
            tmp_path / "segment_0002_0006" / "timeseries"
        )
        assert child.log_file is None

    def test_segment_keeps_the_other_options(self, tmp_path, cfg, segment):
        child = parallel_displacement._segment_config(cfg, segment, tmp_path, (1, 2))

        exclude = {
            "segment_options": True,
            "n_workers": True,
            "work_directory": True,
            "cslc_file_list": True,
            "phase_linking": {"ministack_size"},
            "timeseries_options": {"run_velocity", "reference_point"},
        }
        assert child.model_dump(exclude=exclude) == cfg.model_dump(exclude=exclude)

    def test_reference_selects_the_inversion(self, tmp_path, cfg, segment):
        """Stop after the unwrapping step if there is no reference point."""
        child = parallel_displacement._segment_config(cfg, segment, tmp_path, None)
        assert not child.timeseries_options.run_inversion
        assert not child.timeseries_options.run_velocity
        assert child.timeseries_options.reference_point is None

        child = parallel_displacement._segment_config(cfg, segment, tmp_path, (1, 2))
        assert child.timeseries_options.run_inversion
        assert not child.timeseries_options.run_velocity
        assert child.timeseries_options.reference_point == (1, 2)


class TestManifest:
    @pytest.fixture
    def cfg(self, tmp_path, slc_files):
        return ParallelDisplacementWorkflow(
            cslc_file_list=slc_files,
            work_directory=tmp_path,
            segment_options=SEGMENT_OPTIONS,
            timeseries_options={"reference_point": (3, 4)},
        )

    def test_manifest_loads_to_the_configuration(self, tmp_path, cfg):
        manifest = tmp_path / "parallel_config.json"
        parallel_displacement._write_manifest(cfg, manifest)

        saved = json.loads(manifest.read_text())
        assert saved["timeseries_options"]["reference_point"] == [3, 4]
        assert saved["segment_options"]["segment_size"] == 4
        loaded = workflow_from_dict(saved)
        assert type(loaded) is ParallelDisplacementWorkflow
        assert loaded.model_dump() == cfg.model_dump()

    def test_same_configuration_is_accepted(self, tmp_path, cfg):
        manifest = tmp_path / "parallel_config.json"
        parallel_displacement._write_manifest(cfg, manifest)
        text = manifest.read_text()
        parallel_displacement._write_manifest(cfg.model_copy(deep=True), manifest)
        assert manifest.read_text() == text

    def test_changed_configuration_is_rejected(self, tmp_path, cfg):
        manifest = tmp_path / "parallel_config.json"
        parallel_displacement._write_manifest(cfg, manifest)
        text = manifest.read_text()
        changed = cfg.model_copy(
            update={"segment_options": SegmentOptions(segment_size=5, overlap_size=2)}
        )
        with pytest.raises(ValueError, match="Configuration changed"):
            parallel_displacement._write_manifest(changed, manifest)
        assert manifest.read_text() == text


class TestReference:
    def test_reference_needs_data_in_all_rasters(self, tmp_path):
        valid = _write(tmp_path / "valid.tif", [[0.0, 1.0]])
        parallel_displacement._check_reference((0, 0), [valid, valid], [])

        nan = _write(tmp_path / "nan.tif", [[np.nan, 1.0]])
        with pytest.raises(
            parallel_displacement.MissingReferenceError, match=r"nan\.tif"
        ):
            parallel_displacement._check_reference((0, 0), [valid, nan], [])

        nodata = _write(tmp_path / "nodata.tif", [[-999.0, 1.0]], nodata=-999)
        with pytest.raises(
            parallel_displacement.MissingReferenceError, match=r"nodata\.tif"
        ):
            parallel_displacement._check_reference((0, 0), [nodata, valid], [])
        parallel_displacement._check_reference((0, 1), [valid, nan, nodata], [])

    def test_zero_at_reference_is_data(self, tmp_path):
        zero = _write(tmp_path / "zero.tif", [[0.0, 1.0]])
        parallel_displacement._check_reference((0, 0), [zero], [])

    def test_reference_without_component_label_gives_warning(
        self, tmp_path, caplog, monkeypatch
    ):
        monkeypatch.setattr(logging.getLogger("dolphin"), "propagate", True)
        phase = _write(tmp_path / "phase.tif", [[0.5, 1.0]])
        labels = _write(tmp_path / "labels.tif", [[0, 1]], nodata=65535)

        with caplog.at_level(logging.WARNING, logger="dolphin"):
            parallel_displacement._check_reference((0, 1), [phase], [labels, labels])
        assert not caplog.records

        with caplog.at_level(logging.WARNING, logger="dolphin"):
            parallel_displacement._check_reference((0, 0), [phase], [labels, labels])
        assert "no connected component label in 2 of 2" in caplog.text

    def _select(self, tmp_path, labels):
        """Select from two quality rasters and one connected component raster.

        Pixel 0 has the best quality. Pixel 1 has no quality in the second
        raster. Pixels 2 and 3 have quality in the two rasters.
        """
        quality = [
            _write(tmp_path / "quality_1.tif", [[1, 0.91, 0.5, 0.4]]),
            _write(tmp_path / "quality_2.tif", [[1, np.nan, 0.7, 0.8]]),
        ]
        component = _write(tmp_path / "component.tif", [labels], nodata=65535)
        return parallel_displacement._select_reference(
            quality_files=quality,
            conncomp_files=[component],
            output_dir=tmp_path / "reference",
            block_shape=(4, 4),
            num_threads=1,
        )

    def test_reference_has_best_minimum_quality_in_common_component(self, tmp_path):
        # The minimum quality is 1, NaN, 0.5 and 0.4. Pixel 0 has no label.
        assert tuple(self._select(tmp_path, [0, 1, 1, 1])) == (0, 2)
        assert_allclose(
            io.load_gdal(tmp_path / "reference" / "min_temporal_coherence.tif"),
            [[1, np.nan, 0.5, 0.4]],
        )
        saved = (tmp_path / "reference" / "reference_point.txt").read_text()
        assert saved == "0,2"

    def test_reference_needs_a_common_component(self, tmp_path):
        with pytest.raises(timeseries.ReferencePointError):
            self._select(tmp_path, [0, 0, 0, 0])


class TestRun:
    def test_slcs_must_have_one_grid(self, tmp_path):
        """Raise an error before the workflow writes a file."""
        samples = np.ones((3, 4), dtype=np.complex64)
        files = [
            _write(tmp_path / f"2024010{i + 1}.tif", samples, x_origin=100.0 + (i == 1))
            for i in range(3)
        ]
        cfg = ParallelDisplacementWorkflow(
            cslc_file_list=files, work_directory=tmp_path / "work"
        )
        with pytest.raises(ValueError, match=r"Input SLC grid.*20240102\.tif"):
            parallel_displacement.run(cfg)
        assert not cfg.work_directory.exists()

    def test_gap_longer_than_segment(self, tmp_path, slc_files):
        """Raise an error before the workflow writes a file."""
        cfg = ParallelDisplacementWorkflow(
            cslc_file_list=[slc_files[0], *slc_files[3:]],
            work_directory=tmp_path / "work",
            segment_options={"segment_days": 2, "overlap_days": 1},
        )
        with pytest.raises(ValueError, match="Gap"):
            parallel_displacement.run(cfg)
        assert not cfg.work_directory.exists()

    def test_cli_selects_the_segments(self, tmp_path, slc_files, monkeypatch):
        """Use the segments for a file with `segment_options`.

        Only the workflow with segments rejects a gap between two dates.
        """
        cfg = ParallelDisplacementWorkflow(
            cslc_file_list=[slc_files[0], *slc_files[3:]],
            work_directory=tmp_path / "work",
            segment_options={"segment_days": 2, "overlap_days": 1},
        )
        cfg.to_yaml(tmp_path / "config.yaml")
        monkeypatch.setattr(
            sys, "argv", ["dolphin", "run", str(tmp_path / "config.yaml")]
        )
        with pytest.raises(ValueError, match="Gap"):
            main()


def _load(paths):
    return np.stack([io.load_gdal(p) for p in paths])


@pytest.mark.slow
class TestEndToEnd:
    @pytest.fixture(scope="class")
    def work_directory(self, tmp_path_factory):
        return tmp_path_factory.mktemp("segments") / "work"

    @pytest.fixture(scope="class")
    def cfg(self, slc_files, work_directory):
        pytest.importorskip("whirlwind")
        return ParallelDisplacementWorkflow(
            **_workflow_options(
                slc_files, work_directory, segment_options=SEGMENT_OPTIONS
            )
        )

    @pytest.fixture(scope="class")
    def out(self, cfg, work_directory):
        """Run the workflow from the command line, then run it again."""
        config_file = work_directory.parent / "config.yaml"
        cfg.to_yaml(config_file)
        with pytest.MonkeyPatch.context() as m:
            m.setattr(sys, "argv", ["dolphin", "run", str(config_file)])
            main()
        first = {p: p.stat().st_mtime_ns for p in work_directory.rglob("*.tif")}

        out = parallel_displacement.run_workflow(load_workflow(config_file))
        changed = {p for p, t in first.items() if p.stat().st_mtime_ns != t}
        return out, set(first), changed

    def test_output_layout(self, cfg, out, work_directory):
        paths, _, _ = out
        observed = work_directory / "observed"
        assert [(s.start, s.stop) for s in paths.segments] == [(0, 4), (2, 6)]
        assert sorted(p.name for p in observed.iterdir()) == [
            "merged_timeseries",
            "reference",
            "segment_0000_0004",
            "segment_0002_0006",
        ]
        assert [
            p.relative_to(observed).as_posix() for p in paths.merged_timeseries_paths
        ] == [f"merged_timeseries/20240101_2024010{day}.tif" for day in range(2, 7)]
        assert paths.velocity_path == observed / "merged_timeseries" / "velocity.tif"
        joins = observed / "merged_timeseries" / "joins"
        assert paths.join_tie_count_paths == [joins / "segment_0002_0006_tie_count.tif"]
        assert paths.join_residual_paths == [joins / "segment_0002_0006_residual.tif"]
        for seg, seg_out in zip(paths.segments, paths.segment_outputs, strict=True):
            assert all(
                p.is_relative_to(observed / seg.label) for p in seg_out.timeseries_paths
            )
        manifest = json.loads((work_directory / "parallel_config.json").read_text())
        assert manifest == cfg.model_dump(mode="json")
        assert (
            "Merging the time series" in (work_directory / "parallel.log").read_text()
        )

    def test_all_segments_have_one_reference(self, out, work_directory):
        paths, _, _ = out
        saved = (work_directory / "observed/reference/reference_point.txt").read_text()
        row, col = paths.reference_point
        assert tuple(map(int, saved.split(","))) == (row, col)
        for seg_out in paths.segment_outputs:
            assert tuple(seg_out.reference_point) == tuple(paths.reference_point)
            for path in [*seg_out.unwrapped_paths, *seg_out.timeseries_paths]:
                assert np.isnan(io.get_raster_nodata(path))
            assert np.all(_load(seg_out.timeseries_paths)[:, row, col] == 0)

    def test_merged_series(self, out):
        paths, _, _ = out
        merged = _load(paths.merged_timeseries_paths)
        first, second = (_load(o.timeseries_paths) for o in paths.segment_outputs)
        valid = np.isfinite(merged).all(axis=0)
        row, col = paths.reference_point
        assert valid.mean() > 0.8
        assert np.all(merged[:, row, col] == 0)
        for path in paths.merged_timeseries_paths:
            assert io.get_raster_units(path) == "meters"
            assert np.isnan(io.get_raster_nodata(path))

        # Date 2 is before the shared dates: it has the values of segment 1.
        assert_array_equal(merged[0], first[0])
        # Dates 5 and 6 have the values of segment 2 plus one offset per pixel.
        assert_allclose(
            (merged[4] - merged[3])[valid], (second[2] - second[1])[valid], atol=1e-7
        )
        # At the shared dates 3 and 4, the two segments agree to much less
        # than one phase cycle (half of the wavelength).
        ties = io.load_gdal(paths.join_tie_count_paths[0])
        residual = io.load_gdal(paths.join_residual_paths[0])
        assert_array_equal(ties[valid], 2)
        assert_array_equal(ties[~valid], 0)
        assert residual[row, col] == 0
        assert np.nanmax(residual) < WAVELENGTH / 2 / 100
        assert np.all(np.isnan(residual[~valid]))

    def test_velocity_is_fit_to_merged_series(self, out):
        paths, _, _ = out
        merged = _load(paths.merged_timeseries_paths)
        valid = np.isfinite(merged).all(axis=0)
        days = np.arange(1, 6)
        expected = np.polyfit(days, merged[:, valid].astype(float), 1)[0] * 365.25

        velocity = io.load_gdal(paths.velocity_path)
        assert io.get_raster_units(paths.velocity_path) == "meters / year"
        assert_allclose(velocity[valid], expected, rtol=1e-3, atol=1e-6)
        assert np.all(np.isnan(velocity[~valid]))

    def test_each_segment_is_one_ministack(self, out):
        paths, _, _ = out
        for seg, seg_out in zip(paths.segments, paths.segment_outputs, strict=True):
            factors = [
                p
                for p in seg_out.phase_uncertainty_files
                if p.name.startswith("phase_factor_")
            ]
            assert [p.name for p in factors] == [
                f"phase_factor_{d:%Y%m%d}.tif" for d in seg.dates
            ]
            assert len({p.parent for p in factors}) == 1
            assert io.get_raster_metadata(factors[0])["compressed_inputs"] == "0"

    def test_second_run_keeps_the_segment_results(self, out):
        """Write only the merged rasters and the velocity in a second run."""
        paths, files, changed = out
        assert changed == {
            *paths.merged_timeseries_paths,
            paths.velocity_path,
            *paths.join_tie_count_paths,
            *paths.join_residual_paths,
        }
        assert any("segment_0000_0004" in p.parts for p in files - changed)

    def test_number_of_workers_does_not_change_the_result(
        self, slc_files, out, tmp_path
    ):
        paths, _, _ = out
        cfg = ParallelDisplacementWorkflow(
            **_workflow_options(
                slc_files, tmp_path, segment_options=SEGMENT_OPTIONS, n_workers=2
            )
        )
        result = parallel_displacement.run(cfg)

        assert tuple(result.reference_point) == tuple(paths.reference_point)
        assert_allclose(
            _load(result.merged_timeseries_paths),
            _load(paths.merged_timeseries_paths),
            rtol=0,
            atol=1e-7,
        )

    def test_cli_without_segment_options(self, tmp_path, slc_files, monkeypatch):
        """Use the displacement workflow for a file with no `segment_options`."""
        options = _workflow_options(slc_files, tmp_path / "work")
        options["unwrap_options"] = {"run_unwrap": False}
        DisplacementWorkflow(**options).to_yaml(tmp_path / "config.yaml")

        monkeypatch.setattr(
            sys, "argv", ["dolphin", "run", str(tmp_path / "config.yaml")]
        )
        main()

        assert len(list((tmp_path / "work" / "interferograms").glob("*.int.tif"))) == 9
        assert not (tmp_path / "work" / "observed").exists()
        assert not (tmp_path / "work" / "parallel_config.json").exists()

    @pytest.mark.usefixtures("out")
    def test_changed_configuration_needs_new_work_directory(
        self, slc_files, work_directory
    ):
        cfg = ParallelDisplacementWorkflow(
            **_workflow_options(
                slc_files,
                work_directory,
                segment_options={"segment_size": 5, "overlap_size": 2},
            )
        )
        with pytest.raises(ValueError, match="Configuration changed"):
            parallel_displacement.run(cfg)
