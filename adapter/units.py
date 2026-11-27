"""Length units. Inside the adapter everything is in metres; only sources and targets convert."""

METRES_PER_UNIT = {"m": 1.0, "cm": 1e-2, "mm": 1e-3}


def to_metres(unit: str) -> float:
    """Factor that converts a length in `unit` to metres."""
    try:
        return METRES_PER_UNIT[unit]
    except KeyError:
        raise ValueError(f"unknown unit {unit!r}; use one of {sorted(METRES_PER_UNIT)}") from None
