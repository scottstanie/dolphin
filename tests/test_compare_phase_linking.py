"""Exercise the rotating, multi-process phase benchmark."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import compare_phase_linking

    return compare_phase_linking


def test_schedule(bench, monkeypatch, tmp_path, capsys):
    """Rotate every backend through all positions and retain one reference."""
    old = tmp_path / "src"
    (old / "dolphin").mkdir(parents=True)
    (old / "dolphin" / "__init__.py").touch()
    json_path = tmp_path / "results.json"
    argv = [
        "compare",
        "--jax-source",
        str(old),
        "--jax-cuda",
        "--report",
        str(json_path),
        "--",
        "--dates",
        "25",
    ]
    calls = []

    def run(command, *, env):
        backend = command[2]
        gpu = env["JAX_PLATFORMS"] == "cuda,cpu"
        assert backend == "jax" or not gpu
        assert command[3:6] == ["--dates", "25", "--expect-source"]
        source = Path(env["PYTHONPATH"].split(os.pathsep)[0])
        assert source == Path(command[6])
        assert (source == old) == (backend == "jax")
        ref = Path(command[-1])
        result = {
            "device": "CUDA" if gpu else "cpu",
            "first_s": 10.0,
            "median_s": 0.25 if gpu else 0.5,
            "median_cpu_s": 0.6,
            "sha256": "same",
        }
        if calls:
            assert command[-2] == "--compare" and ref.is_file()
            result["errors"] = {
                "cpx_phase": {"above_1e-3": len(calls), "mask_changes": 2}
            }
        else:
            assert command[-2] == "--save"
            ref.touch()
        calls.append((backend, gpu))
        return json.dumps(result).encode()

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(bench.subprocess, "check_output", run)
    bench.main()
    results = json.loads(json_path.read_text())
    assert len(results) == 16
    for index in range(4):
        assert len(set(calls[index::4])) == 4
    assert [d["round"] for d in results] == [i // 4 + 1 for i in range(16)]
    table = capsys.readouterr().out
    row = next(s for s in table.splitlines() if s.startswith("jax-cuda"))
    assert row.split()[1:6] == ["10000.00", "250.00", "600.00", "2.00x", "1.00x"]
    assert row.split()[6:] == ["12", "2"]
    with pytest.raises(SystemExit):
        bench.main()


def test_grid_coverage(bench):
    """Count complete factors per pixel, including changes with equal totals."""
    from benchmarks.phase_link_core import _complete_factors, compare

    reference = np.ones((2, 3, 5, 4))
    reference[1, 0] = np.nan
    actual = np.ones_like(reference)
    actual[0, 1, 4, 0] = np.nan
    errors = compare({"factor": actual}, {"factor": reference})
    assert errors["factor"]["mask_changes"] == 21
    assert errors["factor"]["pixel_mask_changes"] == 2
    errors["cpx_phase"] = {"mask_changes": 0, "above_1e-3": 0}
    row = {"median_s": 1, "median_cpu_s": 2, "first_s": 3, "pixels": 6}
    n = int(_complete_factors(actual).sum())
    assert n == _complete_factors(reference).sum() == 5
    table = bench.summarize(
        [
            dict(row, label="jax-cpu", factor_pixels=n),
            dict(row, label="rust", factor_pixels=n, errors=errors),
            dict(row, label="rust", factor_pixels=n - 1, errors=errors),
        ]
    )
    header, jax, rust, *_ = table.splitlines()
    assert "Factors/total" in header
    assert jax.split()[-2:] == ["5/6", "0"]
    assert rust.split()[-2:] == ["4/6", "2"]


def test_changed_inputs(bench, monkeypatch):
    results = iter([{"sha256": "initial"}, {"sha256": "changed"}])
    monkeypatch.setattr(bench, "_run", lambda *_: next(results))
    monkeypatch.setattr(sys, "argv", ["compare", "--cpu-only", "--rounds", "1"])
    with pytest.raises(ValueError, match="settings changed"):
        bench.main()


def test_cpu_fallback(bench, monkeypatch, tmp_path):
    monkeypatch.setattr(
        bench.subprocess, "check_output", lambda *a, **k: b'{"device":"cpu"}'
    )
    with pytest.raises(RuntimeError, match="JAX CUDA"):
        bench._run("jax-cuda", tmp_path, [], tmp_path / "test.npz")


def test_wrong_source_stops_before_reading(monkeypatch, tmp_path, capsys):
    """Catch an editable install shadowing a requested baseline."""
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks import phase_link_core

    monkeypatch.setattr(
        sys, "argv", ["block", "rust", "--expect-source", str(tmp_path)]
    )
    with pytest.raises(SystemExit):
        phase_link_core.main()
    assert "Expected Dolphin from" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options",
    [
        ["--rounds", "0"],
        ["--cpu-only", "--jax-cuda"],
        ["--", "--save=other.npz"],
        ["--", "--comp", "other.npz"],
        ["--", "--diagnose"],
    ],
)
def test_invalid_options(bench, monkeypatch, options):
    monkeypatch.setattr(sys, "argv", ["compare", *options])
    with pytest.raises(SystemExit):
        bench.main()
