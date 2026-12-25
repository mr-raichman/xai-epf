"""The file of each fitted model of a family, by its seed and its configuration."""

from pathlib import Path

from xai_epf.door import Door
from xai_epf.shared.family_folders.family_files import MODEL


def fitted_file(folder: Path, seed: int, rank: int) -> Path:
    """Return the file of the fitted model of a seed and a configuration, by its rank.

    `folder` is the family's, and the file may not be there yet.
    """
    return folder / MODEL.format(seed=seed, rank=rank)


def fitted_files(door: Door, folder: Path) -> dict[tuple[int, int], Path]:
    """Return the file of each fitted model of a family, by `(seed, configuration)`.

    In order of seed and of configuration, from the first of the first seed, its best.
    """
    found = {
        _key(path): path for path in door.glob(folder, MODEL.format(seed="*", rank="*"))
    }
    return dict(sorted(found.items()))


def _key(path: Path) -> tuple[int, int]:
    """Return the seed and the configuration that the name of a file says."""
    _, seed, rank = path.stem.split("_")
    return int(seed), int(rank)
