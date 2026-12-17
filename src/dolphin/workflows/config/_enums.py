from enum import Enum

from dolphin._types import ShpMethod

__all__ = [
    "PsMethod",
    "ShpMethod",
    "UnwrapMethod",
]


class PsMethod(str, Enum):
    """Method for selecting persistent scatterers."""

    AMPLITUDE_DISPERSION = "amplitude_dispersion"
    SCR = "scr"


class UnwrapMethod(str, Enum):
    """Phase unwrapping method."""

    SNAPHU = "snaphu"
    ICU = "icu"
    PHASS = "phass"
    SPURT = "spurt"
    WHIRLWIND = "whirlwind"
