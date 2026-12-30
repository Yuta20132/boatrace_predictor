"""One independent model archive and forecast ledger per stadium."""

from pathlib import Path

OMURA = 24


def venue_root(base: Path, stadium: int) -> Path:
    if stadium not in range(1, 25):
        raise ValueError("stadium must be 1–24")
    return base if stadium == OMURA else base / "venues" / f"{stadium:02}"
