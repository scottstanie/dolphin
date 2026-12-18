"""Write the phase covariance factor of each ministack on the phase-linking grid."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dolphin import io
from dolphin._types import Filename
from dolphin.phase_link import PhaseUncertainty
from dolphin.stack import MiniStackInfo
from dolphin.timeseries import datetime_to_float

PHASE_UNCERTAINTY_DIRNAME = "phase_uncertainty"


@dataclass
class PhaseUncertaintyFiles:
    """Output rasters of the phase covariance estimate for one ministack."""

    std: list[Path]
    """Standard deviation of the phase, one file for each real acquisition."""

    factor: list[Path]
    """Covariance factor, one file for each real acquisition."""

    count: Path
    """Number of blocks with data."""

    rate: Path | None
    """Standard deviation of the phase rate. None if the file is not written."""

    rate_coefficients: np.ndarray | None
    """Coefficient of each date of the ministack in the phase rate."""

    first_real_slc_idx: int
    """Index of the first real acquisition in the ministack."""

    block_grid: tuple[int, int]
    """Number of blocks along the rows and the columns of each window."""

    @classmethod
    def create(
        cls,
        ministack: MiniStackInfo,
        directory: Path,
        like_filename: Filename,
        strides: dict[str, int],
        block_grid: tuple[int, int],
    ) -> PhaseUncertaintyFiles:
        """Create the empty rasters for one ministack in `directory`.

        Parameters
        ----------
        ministack : MiniStackInfo
            The ministack of the phase linking step.
        directory : Path
            Folder for the rasters.
        like_filename : Filename
            Raster with the grid of the input SLCs.
        strides : dict[str, int]
            The "x" and "y" strides of the phase linking step.
        block_grid : tuple[int, int]
            Number of blocks along the rows and the columns of each window.

        Returns
        -------
        PhaseUncertaintyFiles
            The paths of the new rasters.

        """
        directory.mkdir(exist_ok=True)
        first = ministack.first_real_slc_idx
        date_strs = ministack.get_date_str_list()[first:]
        span = ministack.real_slc_date_range_str
        metadata = {
            "method": "phase_link_sandwich",
            "scope": "linked phase before spatial reference and unwrapping",
            "temporal_reference": ministack.output_reference_date.isoformat(),
            "compressed_inputs": first,
            "real_acquisitions": len(date_strs),
            "block_grid": f"{block_grid[0]} {block_grid[1]}",
            "block_order": "row major",
            "ministack": span,
        }

        def create_file(
            name: str,
            units: str,
            *,
            nbands: int = 1,
            date_idx: int | None = None,
            dtype: str = "float32",
            nodata: float = np.nan,
        ) -> Path:
            path = directory / f"{name}.tif"
            io.write_arr(
                arr=None,
                output_name=path,
                like_filename=like_filename,
                strides=strides,
                nbands=nbands,
                dtype=dtype,
                nodata=nodata,
                units=units,
            )
            tags = dict(metadata)
            if date_idx is not None:
                tags["acquisition"] = ministack.dates[first + date_idx][0].isoformat()
            io.set_raster_metadata(path, tags)
            return path

        std = [
            create_file(f"phase_std_{d}", "radians", date_idx=i)
            for i, d in enumerate(date_strs)
        ]
        factor = [
            create_file(
                f"phase_factor_{d}",
                "radians",
                nbands=block_grid[0] * block_grid[1],
                date_idx=i,
            )
            for i, d in enumerate(date_strs)
        ]
        # Zero is nodata, as for the SHP counts: a pixel with no estimate has
        # no blocks with data
        count = create_file(f"block_count_{span}", "blocks", dtype="uint16", nodata=0)

        rate = rate_coefficients = None
        # The rate is the slope of an unweighted line fit, with an intercept,
        # to the dates after the first date. `timeseries.create_velocity` makes
        # the same fit for a time series which is relative to the first date.
        # A ministack with compressed SLCs contains only a part of the time
        # series, so it gets no rate.
        if first == 0 and len(date_strs) >= 3:
            days = datetime_to_float([d[0] for d in ministack.dates[1:]])
            years = (days - days.mean()) / 365.25
            rate_coefficients = np.r_[0.0, years / (years @ years)]
            rate = create_file(f"phase_rate_std_{span}", "radians / year")
        return cls(std, factor, count, rate, rate_coefficients, first, block_grid)

    def queue_write(
        self,
        writer: io.BackgroundBlockWriter,
        result: PhaseUncertainty,
        trim: tuple[slice, slice],
        row_start: int,
        col_start: int,
    ) -> None:
        """Queue the results of one block for writing.

        Parameters
        ----------
        writer : io.BackgroundBlockWriter
            The writer of the phase linking step.
        result : PhaseUncertainty
            Output of `estimate_phase_uncertainty` for the block.
        trim : tuple[slice, slice]
            Rows and columns of `result` to write.
        row_start : int
            First output row of the trimmed block.
        col_start : int
            First output column of the trimmed block.

        """
        factor = result.factor[trim][..., self.first_real_slc_idx :, :]
        for i, (std_file, factor_file) in enumerate(
            zip(self.std, self.factor, strict=True)
        ):
            row = factor[..., i, :]
            writer.queue_write(
                np.linalg.norm(row, axis=-1), std_file, row_start, col_start
            )
            # One band for each block
            writer.queue_write(
                np.moveaxis(row, -1, 0), factor_file, row_start, col_start
            )
        writer.queue_write(
            result.block_count[trim].astype(np.uint16), self.count, row_start, col_start
        )
        if self.rate is not None and self.rate_coefficients is not None:
            writer.queue_write(
                result.contrast_std(self.rate_coefficients)[trim].astype(np.float32),
                self.rate,
                row_start,
                col_start,
            )


def get_phase_uncertainty_files(
    linked_phase_dir: Path, block_grid: tuple[int, int] | None
) -> list[Path]:
    """Find the phase uncertainty rasters of all ministacks.

    Parameters
    ----------
    linked_phase_dir : Path
        Output folder of the phase linking step.
    block_grid : tuple[int, int], optional
        The `uncertainty_block_grid` option of the run.

    Returns
    -------
    list[Path]
        All rasters in the `phase_uncertainty` folder of each ministack.
        Empty if `block_grid` is None.

    Raises
    ------
    ValueError
        If a linked phase raster in `linked_phase_dir` has no covariance
        factor with this `block_grid`. This occurs when the folder contains
        the results of a run with a different `uncertainty_block_grid`.

    """
    if block_grid is None:
        return []
    files = sorted(linked_phase_dir.glob(f"*/{PHASE_UNCERTAINTY_DIRNAME}/*.tif"))
    factor_files = {
        p.stem.removeprefix("phase_factor_"): p
        for p in files
        if p.name.startswith("phase_factor_")
    }
    linked_dates = {
        p.name.removesuffix(".slc.tif") for p in linked_phase_dir.glob("*.slc.tif")
    }
    grid = f"{block_grid[0]} {block_grid[1]}"
    if set(factor_files) != linked_dates or any(
        io.get_raster_metadata(p).get("block_grid") != grid
        for p in factor_files.values()
    ):
        msg = (
            f"The linked phase rasters in {linked_phase_dir} have no covariance"
            f" factors for uncertainty_block_grid={block_grid}. Use a fresh work"
            " directory."
        )
        raise ValueError(msg)
    return files
