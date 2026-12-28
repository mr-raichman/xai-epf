"""What each seed of a family says, by the mean of its models with some contribution.

Each seed counts once, its configurations all alike.
"""

from xai_epf.passes.measures.part_ii.model import Summary

# The mean of a family's models at each seed, by group or by series.
type Means = dict[str, dict[int, float]]


def by_seed(
    summaries: dict[tuple[int, int], Summary | None],
) -> dict[int, list[Summary]]:
    """Return the models of each seed that has any with some contribution."""
    seeds = dict.fromkeys(seed for (seed, _), found in summaries.items() if found)
    return {
        seed: [found for (one, _), found in summaries.items() if one == seed and found]
        for seed in seeds
    }


def means(models: dict[int, list[Summary]]) -> tuple[Means, Means]:
    """Return the share of each group and the slope of each series, by the models."""
    return (
        _means({seed: [one.shares for one in found] for seed, found in models.items()}),
        _means({seed: [one.slopes for one in found] for seed, found in models.items()}),
    )


def _means(told: dict[int, list[dict[str, float]]]) -> Means:
    """Return the mean of each seed's models, by name, of what each says of each."""
    import numpy as np

    names = next(iter(told.values()))[0]
    return {
        name: {
            seed: float(np.mean([one[name] for one in found]))
            for seed, found in told.items()
        }
        for name in names
    }
