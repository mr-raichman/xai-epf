"""The models of a family that explain anything, seed by seed, and what each seed says.

Each seed counts once, by the mean of its configurations, all alike.
"""

from typing import Any


def by_seed(
    fits: dict[tuple[int, int], dict[str, Any] | None],
) -> dict[int, list[dict[str, Any]]]:
    """Return the models of each seed that has any with some contribution.

    `fits` gives, by `(seed, configuration)`, what `summarised` returns of each fitted
    model of a family, or `None`.
    """
    seeds = dict.fromkeys(seed for (seed, _), found in fits.items() if found)
    return {
        seed: [found for (one, _), found in fits.items() if one == seed and found]
        for seed in seeds
    }


def seed_means(
    models: dict[int, list[dict[str, Any]]], kind: str
) -> dict[str, dict[int, float]]:
    """Return what a family's seeds say of each group, or of each series, by its name.

    `models` is what `by_seed` returns, and `kind` what is read of each one, `shares` or
    `slopes`. Of each name, the mean of each seed's models.
    """
    import numpy as np

    first = next(iter(models.values()))[0]
    return {
        name: {
            seed: float(np.mean([one[kind][name] for one in found]))
            for seed, found in models.items()
        }
        for name in first[kind]
    }
