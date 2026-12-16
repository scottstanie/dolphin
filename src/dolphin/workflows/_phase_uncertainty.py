"""Write local phase covariance products on each native phase-linking grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dolphin import io
from dolphin.phase_link import PhaseUncertainty
from dolphin.stack import MiniStackInfo
from dolphin.timeseries import datetime_to_float


@dataclass
class PhaseUncertaintyFiles:
    """Group the rasters and the fixed phase-rate contrast for one ministack."""

    std: list[Path]
    factor: list[Path]
    count: Path
    rate: Path | None
    slope: np.ndarray | None

    @classmethod
    def create(
        cls,
        ministack: MiniStackInfo,
        directory: Path,
        like_filename: Path,
        strides: dict,
        block_grid: tuple[int, int],
    ) -> PhaseUncertaintyFiles:
        """Create unstitched outputs with explicit reference and scope metadata."""
        directory.mkdir(exist_ok=True)
        first = ministack.first_real_slc_idx
        names = ministack.get_date_str_list()[first:]
        span = ministack.real_slc_date_range_str
        metadata = {
            "method": "spatial block sandwich",
            "scope": "local linked phase before spatial reference and unwrapping",
            "temporal_reference": ministack.output_reference_date.isoformat(),
            "compressed_inputs": first,
            "real_acquisitions": len(names),
            "block_grid": f"{block_grid[0]} {block_grid[1]}",
            "block_order": "row major",
            "ministack": span,
        }

        def create_file(
            name: str, units: str, bands: int = 1, index: int | None = None
        ) -> Path:
            path = directory / f"{name}.tif"
            io.write_arr(
                arr=None,
                output_name=path,
                like_filename=like_filename,
                strides=strides,
                nbands=bands,
                dtype="float32",
                nodata=np.nan,
                units=units,
            )
            tags = metadata.copy()
            if index is not None:
                tags["acquisition"] = ministack.dates[first + index][0].isoformat()
            io.set_raster_metadata(path, tags)
            return path

        std = [
            create_file(f"phase_std_{d}", "radians", index=i)
            for i, d in enumerate(names)
        ]
        groups = block_grid[0] * block_grid[1]
        factor = [
            create_file(f"phase_factor_{d}", "radians", groups, i)
            for i, d in enumerate(names)
        ]
        count = create_file(f"block_count_{span}", "blocks")
        rate = slope = None
        # Match Dolphin's unweighted intercept+slope fit to the secondary
        # dates. Only a single uncompressed stack spans the full local fit.
        if first == 0 and len(names) >= 3:
            days = datetime_to_float([d[0] for d in ministack.dates[1:]])
            t = (days - days.mean()) / 365.25
            if t @ t > 0:
                slope = np.r_[0.0, t / (t @ t)]
                rate = create_file(f"phase_rate_std_{span}", "radians / year")
        return cls(std, factor, count, rate, slope)

    def queue(
        self,
        writer: io.BackgroundBlockWriter,
        result: PhaseUncertainty,
        trim: tuple[slice, slice],
        start: tuple[int, int],
        first: int,
    ) -> None:
        """Store the temporal factor with spatial blocks in row-major band order."""
        factor = result.factor[trim][..., first:, :]
        for i, (std, path) in enumerate(zip(self.std, self.factor, strict=True)):
            row = factor[..., i, :]
            writer.queue_write(np.linalg.norm(row, axis=-1), std, *start)
            writer.queue_write(np.moveaxis(row, -1, 0), path, *start)
        writer.queue_write(
            result.block_count[trim].astype(np.float32), self.count, *start
        )
        if self.rate is not None and self.slope is not None:
            writer.queue_write(
                result.contrast_std(self.slope)[trim].astype(np.float32),
                self.rate,
                *start,
            )


def get_phase_uncertainty_files(
    linked_dir: Path, block_grid: tuple[int, int] | None
) -> list[Path]:
    """Discover native products and reject missing or incompatible cached factors."""
    if block_grid is None:
        return []
    files = sorted(linked_dir.glob("*/phase_uncertainty/*.tif"))
    factors = [p for p in files if p.name.startswith("phase_factor_")]
    dates = {p.name.removesuffix(".slc.tif") for p in linked_dir.glob("*.slc.tif")}
    expected = f"{block_grid[0]} {block_grid[1]}"

    def valid_folder(folder: Path) -> bool:
        group = list(folder.glob("phase_factor_*.tif"))
        tags = io.get_raster_metadata(group[0])
        span = tags.get("ministack")
        return (
            tags.get("real_acquisitions") == str(len(group))
            and (folder / f"block_count_{span}.tif").is_file()
            and (
                tags.get("compressed_inputs") != "0"
                or len(group) < 3
                or (folder / f"phase_rate_std_{span}.tif").is_file()
            )
        )

    if (
        not factors
        or len(factors) != len(dates)
        or not all(valid_folder(f) for f in {p.parent for p in factors})
        or {p.stem.removeprefix("phase_factor_") for p in factors} != dates
        or any(
            not p.with_name(p.name.replace("factor", "std")).exists() for p in factors
        )
        or any(io.get_raster_metadata(p).get("block_grid") != expected for p in factors)
    ):
        raise ValueError(
            f"Cached phase products in {linked_dir} lack the requested uncertainty "
            "factors. Use a fresh work directory."
        )
    return files
