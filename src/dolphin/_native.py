"""Load the optional Rust implementation only when explicitly requested."""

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
