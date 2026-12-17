from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import rasterio as rio
from rasterio.enums import MaskFlags

from dolphin import io
from dolphin._types import Filename

logger = logging.getLogger("dolphin")


def _valid_pixels(
    src: rio.DatasetReader,
    band: int,
    keep_pure_imaginary: bool,
    samples: np.ndarray | None = None,
) -> np.ndarray:
    """Respect explicit masks and optionally check both phasor components."""
    if (
        keep_pure_imaginary
        and src.nodatavals[band - 1] == 0
        and src.dtypes[band - 1] in ("complex64", "complex128")
        and src.mask_flag_enums[band - 1] == [MaskFlags.nodata]
    ):
        # GDAL's implicit mask compares just the real part to zero. Both
        # +i and -i are valid interferograms with nonzero magnitude.
        if samples is None or samples.dtype != src.dtypes[band - 1]:
            samples = src.read(band)
        return samples != 0
    return src.read_masks(band).astype(bool)


def create_combined_mask(
    mask_filename: Filename,
    image_filename: Filename,
    output_filename: Filename | None = None,
    band: int = 1,
    *,
    keep_pure_imaginary: bool = False,
) -> Path:
    """Combine the nodata mask from `image_filename` with `mask_filename`.

    This function reads the nodata values from `image_filename` and the existing
    mask from `mask_filename`. It combines these two masks such that a pixel is
    considered valid only if it is valid in both masks.

    Parameters
    ----------
    mask_filename : PathOrStr
        The file path of the existing mask file. This mask specifies pixels that
        are valid (1) or invalid (0).
    image_filename : PathOrStr
        The file path of the image file. This file's nodata values are used to
        generate a mask of valid and invalid pixels.
    output_filename : PathOrStr, optional, default=None
        The file path where the combined mask will be saved.
        If None, creates "combined_mask.tif" in the same directory as `mask_filename`
    band : int, default=1
        The band of the image from which to read the nodata values.
    keep_pure_imaginary : bool
        Treat a complex sample as zero only if both components are zero.

    Returns
    -------
    Path
        The path to the created combined mask file.

    Raises
    ------
    ValueError
        If `image_filename` does not have any nodata values defined

    """
    with rio.open(image_filename) as src:
        if not src.nodatavals:
            msg = f"{image_filename} does not have any `nodata` values."
            raise ValueError(msg)
        nd_mask = _valid_pixels(src, band, keep_pure_imaginary)

    # In the existing mask, 1 should be valid, 0 invalid
    mask = io.load_gdal(mask_filename).astype(bool)
    # A valid output has to be valid in the mask, AND not be a `nodata`
    combined = mask & nd_mask

    if output_filename is None:
        output_filename = Path(mask_filename).parent / "combined_mask.tif"
    io.write_arr(like_filename=mask_filename, arr=combined, output_name=output_filename)
    return Path(output_filename)


def set_nodata_values(
    *,
    filename: Filename,
    output_nodata: float | None = None,
    like_filename: Filename,
    keep_pure_imaginary: bool = False,
) -> None:
    """Set pixels values for `filename` to be nodata where `like_filename` is nodata.

    Updates pixels where `like_filename` is nodata, but keeps the nodata pixels
    currently in `filename`. The new pixel value will be `output_nodata`.

    Parameters
    ----------
    filename : Filename
        Raster to update in place.
    output_nodata : float, optional
        Value to use as nodata in the newly saved `filename`.
        If none, will keep the same nodata value currently in `filename`.
    like_filename : Filename
        Raster whose nodata values will be used to mask out `filename.`
        Must have a `nodata` value set.
    keep_pure_imaginary : bool
        Treat a complex sample as zero only if both components are zero.

    Raises
    ------
    ValueError
        If `like_filename` doesn't have `nodata`.

    """
    with rio.open(like_filename) as src:
        if not src.nodatavals:
            msg = f"{like_filename} does not have any `nodata` values."
            raise ValueError(msg)
        bad_like = ~_valid_pixels(src, 1, keep_pure_imaginary)

    with rio.open(filename, "r+") as dst:
        # We also want to keep the currently-nodata-pixels as nodata,
        # so we combine the `like_filename`'s nodata and this mask
        arr = dst.read(1)
        bad_cur_nodata = ~(dst.read_masks(1).astype(bool))
        if output_nodata is None:
            if dst.nodata is None:
                raise ValueError(
                    f"output_nodata not given, but {filename} has no `nodata` set."
                )
            output_nodata = dst.nodata

        # set the raster's nodata metadata
        dst.nodata = output_nodata

        combined_mask = bad_cur_nodata | bad_like
        arr[combined_mask] = output_nodata
        dst.write(arr, 1)


def _zero_from_mask(
    ifg_filename: Filename, corr_filename: Filename, mask_filename: Filename
) -> tuple[Path, Path]:
    zeroed_ifg_file = Path(ifg_filename).with_suffix(".zeroed.tif")
    zeroed_corr_file = Path(corr_filename).with_suffix(".zeroed.tif")

    if io.get_raster_xysize(ifg_filename) != io.get_raster_xysize(mask_filename):
        msg = f"Mask {mask_filename} and {ifg_filename} shapes don't match"
        raise ValueError(msg)

    mask = io.load_gdal(mask_filename)
    for in_f, out_f in zip(
        [ifg_filename, corr_filename], [zeroed_ifg_file, zeroed_corr_file], strict=False
    ):
        arr = io.load_gdal(in_f)
        arr[mask == 0] = 0
        logger.debug(f"Size: {arr.size}, {(arr != 0).sum()} non-zero pixels")
        io.write_arr(
            arr=arr,
            output_name=out_f,
            like_filename=corr_filename,
        )
    return zeroed_ifg_file, zeroed_corr_file


def transfer_ambiguities(wrapped: np.ndarray, unw_est: np.ndarray) -> np.ndarray:
    """Compute unwrapped phase by transferring ambiguities from an unwrapped estimate.

    Transfer the ambiguities from an unwrapped phase estimate to the original wrapped
    phase in order to form a new unwrapped phase array that is congruent (i.e. differs
    from the wrapped phase only by multiples of 2pi).

    Parameters
    ----------
    wrapped : numpy.ndarray
        The initial wrapped phase array, in radians. A 2-D, real-valued array.
    unw_est : numpy.ndarray
        An estimate of the unwrapped phase, in radians. A 2-D, real-valued array with
        the same shape as `wrapped`. May differ from the wrapped phase by non-integer
        cycles.

    Returns
    -------
    numpy.ndarray
        The unwrapped phase data, rounded pixel-wise to the nearest value that differs
        from the wrapped phase by a multiple of 2pi.

    """
    # Measure the difference between the unwrapped & wrapped phase, rounded to the
    # nearest phase cycle.
    ambiguity = np.round((unw_est - wrapped) / (2 * np.pi))

    # Convert ambiguities back to radians and add them to the wrapped phase.
    return wrapped + 2 * np.pi * ambiguity
