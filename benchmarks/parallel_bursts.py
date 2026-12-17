"""Measure one batch of Sentinel-1 wrapped-phase jobs under a shared CPU budget.

Each input folder is one real burst with dated `<burst>_YYYYMMDD.tif` files or
`YYYYMMDD/<burst>_YYYYMMDD.h5` files. With `--archive`, pass burst IDs to
select full original OPERA products. By default each burst runs in a fresh
process through Dolphin's wrapped-phase workflow, with no cross-track mosaic.
`--stitch` runs Dolphin's own multiprocessing and mosaicking on common dates
on a single track. Add `--through-velocity ROW COL` to include Whirlwind,
L1 inversion and velocity at a shared reference pixel on the stitched grid.
Whirlwind uses one shared thread pool across concurrent pairs. Tune that
pool separately from the threads per burst worker.
For a native solver, `--shp-backend jax` runs neighbor selection on CPU.
Use `--shp-backend jaxgpu` to compare with JAX CUDA neighbor selection.

Requires psutil. Use `taskset` on Linux for a fixed CPU budget. The measured
time includes imports, PS, SHP, compression, similarity, IFGs and file I/O.
Use `sampled_tree_cpu_s` and `sampled_mean_cores` to include burst workers
whose fork server exits after the parent. Stitched runs also report sampled
CPU and memory by stage. The first stage includes startup and the last
includes shutdown.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import resource
import subprocess
import sys
import time
from bisect import bisect_left
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import yaml


def select(
    roots: list[Path], count: int, start: int, stitch: bool, archive: Path | None = None
) -> dict[str, list[str]]:
    """Select equal date counts, with common dates within each track."""
    paths = {}
    by_track: dict[str, set[str]] = {}
    for root in roots:
        burst = root.name.lower().replace("-", "_")
        track = burst.split("_")[0]
        if burst in paths:
            raise ValueError(f"Duplicate burst {burst}")
        if archive is None:
            files = sorted(root.glob(f"{burst}_????????.tif")) or sorted(
                root.glob(f"????????/{burst}_????????.h5")
            )
            dates = {f.stem[-8:]: str(f.resolve()) for f in files}
        else:
            key = burst.upper().replace("_", "-")
            files = sorted(archive.glob(f"OPERA_L2_CSLC-S1_{key}_*_VV_*.h5"))
            dates = {f.name.split("_")[4][:8]: str(f.resolve()) for f in files}
        if len(dates) != len(files):
            raise ValueError(f"Duplicate dates for {burst}")
        paths[burst] = dates
        by_track.setdefault(track, set(dates)).intersection_update(dates)
    if stitch and len(by_track) != 1:
        raise ValueError("Only stitch neighboring bursts on one track")
    selected = {}
    for burst, dates in paths.items():
        available = sorted(by_track[burst.split("_")[0]])
        chosen = available[start : start + count]
        if len(chosen) != count:
            raise ValueError(f"Too few common dates for {burst}")
        selected[burst] = [dates[k] for k in chosen]
    return selected


def run_burst(path: Path) -> None:
    """Run a single wrapped-phase workflow in a child process."""
    from dolphin import utils
    from dolphin.workflows import wrapped_phase
    from dolphin.workflows.config import DisplacementWorkflow

    cfg = DisplacementWorkflow(**yaml.safe_load(path.read_text()))
    if getattr(cfg.phase_linking, "backend", "jax") == "jax":
        utils.set_num_threads(cfg.worker_settings.threads_per_worker)
    else:
        utils.set_num_threads(cfg.worker_settings.threads_per_worker, limit_numba=False)
    cfg.create_dir_tree()
    wrapped_phase.run(cfg)


def _jax_cuda(args: argparse.Namespace) -> bool:
    return args.backend == "jaxgpu" or args.shp_backend == "jaxgpu"


def config(
    args: argparse.Namespace, files: list[str], work: Path, backend: str
) -> dict:
    """Apply a common EVD configuration, with the appropriate raster dataset."""
    through = args.through_velocity is not None
    support = "jax" if args.shp_backend == "jaxgpu" else args.shp_backend
    unwrap: dict[str, object] = {"run_unwrap": through}
    if args.keep_pure_imaginary:
        unwrap["keep_pure_imaginary"] = True
    extra = {}
    if through:
        unwrap.update(
            unwrap_method="whirlwind",
            n_parallel_jobs=args.unwrap_workers,
            whirlwind_options={
                "num_threads": args.whirlwind_threads,
                "interpolate": True,
                "interp_cutoff": 0.3,
            },
        )
        extra["timeseries_options"] = {
            **({"backend": "rust"} if backend != "jax" else {}),
            "method": "L1",
            "num_parallel_blocks": 1,
            "reference_point": args.through_velocity,
            "run_inversion": True,
            "run_velocity": True,
        }
    return {
        "cslc_file_list": files,
        "work_directory": str(work),
        "input_options": {
            "wavelength": 0.05546576,
            "subdataset": "/data/VV" if files[0].endswith(".h5") else None,
        },
        "output_options": {
            "strides": dict(zip(("y", "x"), args.strides, strict=True)),
            "add_overviews": False,
            **(
                {"gtiff_creation_options": ["COMPRESS=ZSTD", "ZSTD_LEVEL=1"]}
                if args.zstd
                else {}
            ),
        },
        "worker_settings": {
            **({"h5_chunk_reader": True} if args.h5_chunks else {}),
            **(
                {"interferogram_cache_mib": args.ifg_cache_mib}
                if args.ifg_cache_mib is not None
                else {}
            ),
            "n_parallel_bursts": args.workers if args.stitch else 1,
            "block_shape": args.block,
            "threads_per_worker": args.threads,
            "gpu_enabled": args.backend == "cubecl" or _jax_cuda(args),
        },
        "phase_linking": {
            **({"backend": backend} if backend != "jax" else {}),
            **({"shp_backend": support} if support else {}),
            "half_window": dict(zip(("y", "x"), args.half, strict=True)),
            "ministack_size": args.dates,
            "use_evd": True,
            "write_crlb": False,
            "shp_method": "glrt",
        },
        "ps_options": {"amp_dispersion_threshold": 0.25},
        "interferogram_network": {"max_bandwidth": 3},
        "unwrap_options": unwrap,
        **extra,
    }


def stage_resources(
    log: Path,
    started: float,
    samples: list[tuple[float, float, int]],
    through_velocity: bool,
) -> dict[str, dict[str, float]]:
    """Split cumulative process-tree CPU seconds and RSS at workflow boundaries.

    `started` is the benchmark's Unix start time. Sample columns are elapsed
    wall time, cumulative CPU seconds and current bytes of summed RSS. Include
    both endpoints. Interpolate CPU between polls when stages change.
    """
    pattern = re.compile(
        r"Total elapsed time for dolphin\.workflows\.(stitching_bursts|unwrapping)"
        r"\.run .*\(([\d.]+) seconds\)"
    )
    timers = {}
    with log.open() as stream:
        for line in stream:
            if "Total elapsed time" not in line:
                continue
            event = json.loads(line)
            if match := pattern.search(event["message"]):
                end = datetime.fromisoformat(event["timestamp"]).timestamp() - started
                timers[match[1]] = end, float(match[2])

    stitch_end, duration = timers["stitching_bursts"]
    stages = [("bursts", stitch_end - duration)]
    if through_velocity:
        stages.extend([("stitch", stitch_end), ("unwrap", timers["unwrapping"][0])])
    stages.append(("velocity" if through_velocity else "stitch", samples[-1][0]))

    result = {}
    last_time = last_cpu = 0.0
    first = 0
    for name, end in stages:
        if not last_time < end <= samples[-1][0]:
            raise ValueError(f"Unexpected end time for {name}: {end}")
        idx = bisect_left(samples, end, key=lambda row: row[0])
        t0, cpu0, _ = samples[idx - 1]
        t1, cpu1, _ = samples[idx]
        cpu = cpu0 + (cpu1 - cpu0) * ((end - t0) / (t1 - t0))
        resident = max((rss for _, _, rss in samples[first:idx]), default=0)
        result[name] = {
            "elapsed_s": end - last_time,
            "sampled_tree_cpu_s": cpu - last_cpu,
            "sampled_mean_cores": (cpu - last_cpu) / (end - last_time),
            "peak_sum_rss_gib": resident / 2**30,
        }
        last_time, last_cpu, first = end, cpu, idx
    return result


def benchmark(args: argparse.Namespace) -> None:
    """Measure wall, child CPU time and sampled process-tree resident memory."""
    import psutil

    inputs = select(args.bursts, args.dates, args.start, args.stitch, args.archive)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    env["JAX_PLATFORMS"] = "cuda,cpu" if _jax_cuda(args) else "cpu"
    if args.backend != "cubecl" and not _jax_cuda(args):
        env["CUDA_VISIBLE_DEVICES"] = ""
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["RAYON_NUM_THREADS"] = str(args.threads)
    env["NUMBA_NUM_THREADS"] = str(args.threads)
    env["WHIRLWIND_NUM_THREADS"] = str(args.whirlwind_threads)
    backend = "jax" if args.backend.startswith("jax") else args.backend
    jobs = []
    if args.stitch:
        groups = {"stitched": [path for files in inputs.values() for path in files]}
        command = [sys.executable, "-m", "dolphin", "run"]
        if args.profile:
            command = [
                sys.executable,
                str(Path(__file__).resolve().with_name("profile_workflow.py")),
            ]
    else:
        groups = inputs
        command = [sys.executable, str(Path(__file__).resolve()), "--child"]
    for name, files in groups.items():
        path = out / f"{name}.yaml"
        work = out / "products"
        cfg = config(args, files, work if args.stitch else work / name, backend)
        path.write_text(yaml.safe_dump(cfg))
        jobs.append(path)

    observer = psutil.Process()
    peak_rss = 0
    sampled_cpu: dict[tuple[int, float], float] = {}
    samples = [(0.0, 0.0, 0)]
    running: dict[subprocess.Popen, Path] = {}
    errors = []
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.time()
    start = time.perf_counter()
    with ExitStack() as stack:
        while running or jobs:
            while jobs and len(running) < args.workers:
                path = jobs.pop(0)
                log = stack.enter_context(path.with_suffix(".log").open("w"))
                proc = stack.enter_context(
                    subprocess.Popen(
                        [*command, str(path)],
                        cwd=out,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    )
                )
                running[proc] = path
            resident = 0
            for child in observer.children(recursive=True):
                try:
                    resident += child.memory_info().rss
                    # Fork servers can exit after their parent. Keep a second,
                    # sampled accounting that includes every observed descendant.
                    times = child.cpu_times()
                    sampled_cpu[child.pid, child.create_time()] = (
                        times.user + times.system
                    )
                except psutil.NoSuchProcess:
                    continue
            peak_rss = max(peak_rss, resident)
            samples.append(
                (time.perf_counter() - start, sum(sampled_cpu.values()), resident)
            )
            for proc, path in list(running.items()):
                status = proc.poll()
                if status is None:
                    continue
                del running[proc]
                if status:
                    errors.append(path.with_suffix(".log"))
                    jobs.clear()
            if running:
                time.sleep(0.1)
    elapsed = time.perf_counter() - start
    samples.append((elapsed, sum(sampled_cpu.values()), 0))
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    if errors:
        raise RuntimeError(f"Failed jobs, see {errors}")
    cpu = usage.ru_utime + usage.ru_stime - before.ru_utime - before.ru_stime
    num_phases = len(list((out / "products").glob("*/linked_phase/[0-9]*.slc.tif")))
    if num_phases != len(inputs) * args.dates:
        raise ValueError(f"Unexpected number of output phase rasters {num_phases}")
    if args.through_velocity is not None:
        unw = out / "products/unwrapped"
        ts = out / "products/timeseries"
        expected = sum(min(i, 3) for i in range(args.dates))
        if (
            len(list(unw.glob("*.unw.tif"))) != expected
            or len(list(ts.glob("[0-9]*.tif"))) != args.dates - 1
            or not (ts / "velocity.tif").is_file()
        ):
            raise ValueError("Missing unwrapped pairs, displacements or velocity")
    report = {
        "backend": args.backend,
        "stitch": args.stitch,
        "through_velocity": args.through_velocity,
        "keep_pure_imaginary": args.keep_pure_imaginary,
        "whirlwind_threads": args.whirlwind_threads if args.through_velocity else None,
        "unwrap_workers": args.unwrap_workers if args.through_velocity else None,
        "opera_archive": args.archive is not None,
        "h5_chunk_reader": args.h5_chunks,
        "interferogram_cache_mib": args.ifg_cache_mib,
        "shp_backend": args.shp_backend,
        "zstd": args.zstd,
        "workers": args.workers,
        "threads": args.threads,
        "cpus": (
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count()
        ),
        "bursts": list(inputs),
        "dates": args.dates,
        "start": args.start,
        "half_window": args.half,
        "strides": args.strides,
        "block": args.block,
        "elapsed_s": elapsed,
        "cpu_s": cpu,
        "sampled_tree_cpu_s": sum(sampled_cpu.values()),
        "sampled_mean_cores": sum(sampled_cpu.values()) / elapsed,
        "mean_cores": cpu / elapsed,
        "peak_sum_rss_gib": peak_rss / 2**30,
        "phase_files": num_phases,
    }
    if args.stitch:
        report["stages"] = stage_resources(
            out / "products/dolphin.log",
            started,
            samples,
            args.through_velocity is not None,
        )
    (out / "timing.json").write_text(json.dumps(report) + "\n")
    print(json.dumps(report))


def main() -> None:
    """Benchmark wrapped phases for real spatial bursts."""
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        run_burst(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["jaxcpu", "jaxgpu", "rust", "cubecl"])
    parser.add_argument("output", type=Path)
    parser.add_argument("bursts", type=Path, nargs="+")
    parser.add_argument("--archive", type=Path, help="Directory of OPERA VV CSLCs")
    parser.add_argument("--dates", default=25, type=int)
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--threads", default=2, type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--h5-chunks", action="store_true")
    parser.add_argument(
        "--ifg-cache-mib",
        type=int,
        help="Override native stitching cache size. Use zero for GDAL VRT evaluation.",
    )
    parser.add_argument(
        "--shp-backend",
        choices=("jax", "jaxgpu", "rust"),
        help="GLRT override. With a native solver, jax uses CPU and jaxgpu uses CUDA.",
    )
    parser.add_argument(
        "--zstd", action="store_true", help="Use lossless ZSTD level 1."
    )
    parser.add_argument("--stitch", action="store_true")
    parser.add_argument(
        "--through-velocity",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="Unwrap and invert at a common zero-based pixel in the stitched grid.",
    )
    parser.add_argument(
        "--unwrap-workers",
        type=int,
        help="Maximum concurrent pairs during unwrapping (default 1).",
    )
    parser.add_argument("--keep-pure-imaginary", action="store_true")
    parser.add_argument(
        "--whirlwind-threads",
        type=int,
        help="Shared Whirlwind thread pool size (defaults to --threads).",
    )
    parser.add_argument("--block", type=int, nargs=2, default=(512, 576))
    parser.add_argument("--half", type=int, nargs=2, default=(5, 11))
    parser.add_argument("--strides", type=int, nargs=2, default=(3, 6))
    args = parser.parse_args()
    if args.backend == "jaxcpu" and args.shp_backend == "jaxgpu":
        parser.error("JAX phase linking and GLRT must use the same JAX platform")
    if args.profile and not args.stitch:
        parser.error("--profile requires --stitch")
    if args.through_velocity is not None and (
        not args.stitch or min(args.through_velocity) < 0 or args.dates < 3
    ):
        parser.error("--through-velocity requires --stitch, valid indices and 3+ dates")
    if args.through_velocity is None and (
        args.unwrap_workers is not None or args.whirlwind_threads is not None
    ):
        parser.error("Unwrapping concurrency options require --through-velocity")
    if args.whirlwind_threads is None:
        args.whirlwind_threads = args.threads
    if args.unwrap_workers is None:
        args.unwrap_workers = 1
    if min(args.whirlwind_threads, args.unwrap_workers) < 1:
        parser.error("Whirlwind thread and worker counts must be positive")
    if args.ifg_cache_mib is not None and (
        not args.stitch or args.backend.startswith("jax") or args.ifg_cache_mib < 0
    ):
        parser.error("--ifg-cache-mib needs a nonnegative size and native stitching")
    if args.workers is None:
        args.workers = len(args.bursts)
    if min(args.threads, args.workers, args.dates) < 1 or args.start < 0:
        parser.error("Provide positive counts and a nonnegative start")
    benchmark(args)


if __name__ == "__main__":
    main()
