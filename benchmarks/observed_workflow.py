"""Replay an observed Dolphin workflow into a new directory.

Run separately for each backend. The base configuration should be a case-study
YAML with a relative or absolute CSLC glob. Segment boundaries, strides, input
dates, unwrapping and inversion settings come from the same configuration.
Replicates are disabled unless explicitly requested. When enabled, override
only the counts, keeping simulation settings such as seeds and kernel sizes.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml


def main() -> None:
    """Time one fresh end-to-end process, including imports and compilation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("backend", choices=["jaxcpu", "jaxgpu", "rust", "cubecl"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--grid", type=int, nargs=2, help="Also write sampling factors."
    )
    parser.add_argument("--crlb", action="store_true", help="Also write Fisher bounds.")
    parser.add_argument("--emi", action="store_true", help="Request EMI.")
    parser.add_argument("--shp-backend", choices=["jax", "rust"])
    parser.add_argument("--keep-pure-imaginary", action="store_true")
    parser.add_argument("--timeseries-backend", choices=["jax", "rust"])
    parser.add_argument(
        "--method", choices=["L1", "L2"], help="Override the study's inversion method."
    )
    parser.add_argument("--members", type=int, default=0)
    parser.add_argument(
        "--cache-ensemble-input",
        action="store_true",
        help="Share one decoded observed stack across all simulation workers.",
    )
    parser.add_argument("--groups", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    sources = cfg["cslc_file_list"]
    if not isinstance(sources, str):
        raise TypeError("Expected a CSLC glob")
    cfg["cslc_file_list"] = str(args.config.resolve().parent / sources)
    for name, field, count in (
        ("ensemble_options", "n_members", args.members),
        ("jackknife_options", "n_groups", args.groups),
    ):
        if count == 0:
            cfg.pop(name, None)
        elif count < 2:
            parser.error(f"{field} must be zero or at least two")
        else:
            cfg[name] = {**(cfg.get(name) or {}), field: count}
    if args.cache_ensemble_input:
        if not args.members:
            parser.error("--cache-ensemble-input requires --members")
        cfg["ensemble_options"]["cache_input"] = True
    if cfg.get("segment_options") is None and not (args.members or args.groups):
        cfg.pop("n_workers", None)
    else:
        cfg["n_workers"] = args.workers
    if args.backend.startswith("jax"):
        # Also allow the unmodified reference checkout to run this benchmark.
        cfg["phase_linking"].pop("backend", None)
    else:
        cfg["phase_linking"]["backend"] = args.backend
    if args.shp_backend:
        cfg["phase_linking"]["shp_backend"] = args.shp_backend
    if args.keep_pure_imaginary:
        cfg["unwrap_options"] = {
            **(cfg.get("unwrap_options") or {}),
            "keep_pure_imaginary": True,
        }
    timeseries = cfg.get("timeseries_options") or {}
    if args.timeseries_backend:
        timeseries["backend"] = args.timeseries_backend
    if args.method:
        timeseries["method"] = args.method
    if timeseries:
        cfg["timeseries_options"] = timeseries
    if args.grid:
        cfg["phase_linking"]["uncertainty_block_grid"] = args.grid
    if args.crlb:
        cfg["phase_linking"]["write_crlb"] = True
    if args.emi:
        cfg["phase_linking"]["use_evd"] = False
    cfg["worker_settings"]["gpu_enabled"] = args.backend in ("cubecl", "jaxgpu")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    cfg["work_directory"] = str(out / "products")
    path = out / "config.yaml"
    path.write_text(yaml.safe_dump(cfg))
    env = dict(os.environ)
    # Reserve the GPU for the selected implementation. Dolphin still uses
    # JAX for some operations outside phase linking.
    env["JAX_PLATFORMS"] = "cuda,cpu" if args.backend == "jaxgpu" else "cpu"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    with (out / "process.log").open("w") as log:
        start = time.perf_counter()
        subprocess.run(
            [sys.executable, "-m", "dolphin", "run", str(path)],
            env=env,
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
        seconds = time.perf_counter() - start
    summary = {
        "backend": args.backend,
        "elapsed_s": seconds,
        "phase_linking": cfg["phase_linking"],
        "keep_pure_imaginary": (
            (cfg.get("unwrap_options") or {}).get("keep_pure_imaginary", False)
        ),
        "timeseries_backend": timeseries.get("backend", "jax"),
        "method": timeseries.get("method", "L1"),
        "members": args.members,
        "cache_ensemble_input": (
            (cfg.get("ensemble_options") or {}).get("cache_input", False)
        ),
        "groups": args.groups,
    }
    (out / "timing.json").write_text(json.dumps(summary) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
