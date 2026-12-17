"""Persistent scatterer selection methods.

Includes amplitude dispersion and signal-to-clutter ratio (SCR) estimation.
"""

from typing import TYPE_CHECKING

from dolphin.ps._amp_dispersion import (
    NODATA_VALUES,
    calc_ps_block,
    combine_amplitude_dispersions,
    combine_means,
    create_ps,
    multilook_ps_files,
)

if TYPE_CHECKING:
    from dolphin.ps._scr import calc_scr_block, create_ps_scr, create_scr


def __getattr__(name: str):
    """Import the JAX-based SCR implementation only when requested."""
    if name in ("calc_scr_block", "create_ps_scr", "create_scr"):
        from . import _scr

        return getattr(_scr, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "NODATA_VALUES",
    "calc_ps_block",
    "calc_scr_block",
    "combine_amplitude_dispersions",
    "combine_means",
    "create_ps",
    "create_ps_scr",
    "create_scr",
    "multilook_ps_files",
]
