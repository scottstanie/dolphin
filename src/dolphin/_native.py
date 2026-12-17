"""Load the optional Rust implementation only when explicitly requested."""

import logging
import os
from types import ModuleType


def dolphin_core() -> ModuleType:
    """Import Dolphin Core with an actionable error for source checkouts."""
    try:
        import dolphin_core
    except ModuleNotFoundError as exc:
        if exc.name != "dolphin_core":
            raise
        raise ImportError(
            "Native phase linking requires dolphin-core. Install with "
            "'python -m pip install ./core' from the Dolphin checkout."
        ) from exc
    return dolphin_core


def configure_native_threads(requested: int) -> ModuleType:
    """Set the Rayon budget before the first compute call in this process."""
    core = dolphin_core()
    if "RAYON_NUM_THREADS" not in os.environ:
        active = core.set_num_threads(requested)
        if active != requested:
            logging.getLogger("dolphin").warning(
                "Dolphin Core already has %s threads. Set RAYON_NUM_THREADS "
                "before starting Python to change the pool size.",
                active,
            )
    return core
