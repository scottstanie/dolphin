"""Compare phase linking in fresh processes with the same inputs and support.

Run from the Dolphin checkout with the native extension installed. Pass
phase_link_core.py options after --. The first JAX CPU solve supplies the
reference arrays. Each round rotates the order of the processes. The first
call in every process includes initialization and is excluded from the warm
timings. Raster reads and output comparisons happen outside both timers.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path


def _run(
    label: str,
    source: Path,
    block_args: list[str],
    reference: Path,
) -> dict:
    backend = "jax" if label.startswith("jax") else label
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, [str(source), env.get("PYTHONPATH", "")])
    )
    env["JAX_PLATFORMS"] = "cuda,cpu" if label == "jax-cuda" else "cpu"
    script = Path(__file__).with_name("phase_link_core.py")
    action = "--compare" if reference.exists() else "--save"
    command = [
        sys.executable,
        str(script),
        backend,
        *block_args,
        "--expect-source",
        str(source),
        action,
        str(reference),
    ]
    data = json.loads(subprocess.check_output(command, env=env))
    if label == "jax-cuda" and data["device"].lower() == "cpu":
        raise RuntimeError("JAX CUDA requested but JAX used CPU")
    return data


def trials(
    labels: list[str], rounds: int, jax_source: Path, block_args: list[str]
) -> list[dict]:
    """Run a rotating schedule and require matching inputs in every process."""
    results: list[dict] = []
    local = Path(__file__).resolve().parents[1] / "src"
    with tempfile.TemporaryDirectory() as directory:
        reference = Path(directory) / "jax.npz"
        for r in range(rounds):
            offset = r % len(labels)
            for label in labels[offset:] + labels[:offset]:
                print(f"Round {r + 1}/{rounds}  {label}", file=sys.stderr, flush=True)
                source = jax_source if label.startswith("jax") else local
                data = _run(label, source, block_args, reference)
                if results and data["sha256"] != results[0]["sha256"]:
                    raise ValueError("The stack, support or estimator settings changed")
                results.append({"label": label, "round": r + 1, **data})
    return results


def summarize(results: list[dict]) -> str:
    """Report medians across processes and the largest counts of differences."""
    times: dict[str, float] = {}
    rows = [
        "Backend       First ms   Warm ms    CPU ms  vs JAX CPU  vs JAX CUDA"
        "    >1 mrad    Masks"
    ]
    grid = "factor_pixels" in results[0]
    if grid:
        rows[0] += "   Factors/total  Changed"
    groups = {
        label: [r for r in results if r["label"] == label]
        for label in dict.fromkeys(r["label"] for r in results)
    }
    for label, group in groups.items():
        times[label] = statistics.median(d["median_s"] for d in group)
    for label, group in groups.items():
        wall = times[label]
        cpu = statistics.median(d["median_cpu_s"] for d in group)
        cold = statistics.median(d["first_s"] for d in group)
        cuda = f"{times['jax-cuda'] / wall:.2f}x" if "jax-cuda" in times else "-"
        errors = [d["errors"]["cpx_phase"] for d in group if "errors" in d]
        count = max((e["above_1e-3"] for e in errors), default=0)
        masks = max((e["mask_changes"] for e in errors), default=0)
        rows.append(
            f"{label:<12} {1000 * cold:9.2f} {1000 * wall:9.2f} {1000 * cpu:9.2f}"
            f" {times['jax-cpu'] / wall:10.2f}x {cuda:>12} {count:10} {masks:8}"
        )
        if grid:
            complete = min(d["factor_pixels"] for d in group)
            changed = [
                d["errors"]["factor"]["pixel_mask_changes"]
                for d in group
                if "errors" in d
            ]
            coverage = f"{complete}/{group[0]['pixels']}"
            rows[-1] += f" {coverage:>15} {max(changed, default=0):8}"
    rows.append(
        "CPU ms sums host threads per warm call. Differences are maxima across"
        " rounds against JAX CPU."
    )
    if grid:
        rows.append(
            "Factors/total gives the minimum coverage across rounds, requiring"
            " every date and block to be finite. Changed gives the number of"
            " pixels where this mask differs."
        )
    return "\n".join(rows)


def main() -> None:
    """Run one block benchmark with the requested backends."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--report", type=Path, help="Write all timings and errors to a new JSON file."
    )
    parser.add_argument(
        "--jax-source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src",
        help="Use a different Dolphin src directory for the JAX baseline.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpu-only", action="store_true", help="Skip GPU devices.")
    group.add_argument("--jax-cuda", action="store_true", help="Also time JAX on CUDA.")
    parser.add_argument(
        "block",
        nargs=argparse.REMAINDER,
        help="Options for phase_link_core.py after --",
    )
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if not (args.jax_source / "dolphin" / "__init__.py").is_file():
        parser.error("--jax-source must contain the Dolphin package")
    if args.report and args.report.exists():
        parser.error("--report already exists")
    block = args.block[1:] if args.block[:1] == ["--"] else args.block
    reserved = {"--save", "--compare", "--diagnose", "--expect-source"}
    if any(
        name.startswith(arg.partition("=")[0])
        for arg in block
        if arg.startswith("--")
        for name in reserved
    ):
        parser.error("The comparison manages its own reference arrays")
    labels = ["jax-cpu", "rust"]
    if not args.cpu_only:
        labels.append("cubecl")
    if args.jax_cuda:
        labels.append("jax-cuda")
    results = trials(labels, args.rounds, args.jax_source.resolve(), block)
    if args.report:
        with args.report.open("x") as file:
            json.dump(results, file, allow_nan=False, indent=2)
            file.write("\n")
    print(summarize(results))


if __name__ == "__main__":
    main()
