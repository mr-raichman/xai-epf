"""How much the models of a seed differ in what each group contributes."""

import numpy as np

from xai_epf.passes.measures.part_ii.model import Summary
from xai_epf.passes.measures.table import Row


def stability(models: list[Summary]) -> dict[str, tuple[float, float]]:
    """Return, of each group, the deviation among a seed's models and its magnitude.

    `models` have some contribution, and explain the same rows. The deviation is the
    mean over the rows of the sample standard deviation among the models of the group's
    contribution to the row, NaN with a single model, that of the stability index of
    Caraker et al. (2026b); the magnitude, the mean absolute contribution of all.
    """
    stacked = np.stack([one.rows for one in models if one.rows is not None])
    names = list(models[0].magnitudes)
    deviation = (
        stacked.std(axis=0, ddof=1).mean(axis=0)
        if len(models) > 1
        else np.full(len(names), np.nan)
    )
    magnitude = np.abs(stacked).mean(axis=(0, 1))
    return {
        name: (float(one), float(other))
        for name, one, other in zip(names, deviation, magnitude, strict=True)
    }


def rows(
    family: str, stabilities: dict[int, dict[str, tuple[float, float]]], unit: str
) -> list[Row]:
    """Return the stability index and the consensus importance of each group.

    `stabilities` gives, of each seed, the deviation and the magnitude of each, which is
    in `unit`. The index averages the seeds with two models or more.
    """
    names = next(iter(stabilities.values()))
    return [
        one
        for name in names
        for one in _of_group(
            family, name, [found[name] for found in stabilities.values()], unit
        )
    ]


def _of_group(
    family: str, name: str, found: list[tuple[float, float]], unit: str
) -> list[Row]:
    import math

    from xai_epf.passes.measures.table import row
    from xai_epf.units import UNITLESS

    consensus = float(np.mean([magnitude for _, magnitude in found]))
    present = [deviation for deviation, _ in found if not np.isnan(deviation)]
    # A group that no model reads, like one the elastic net leaves at zero everywhere,
    # has no importance to divide by.
    index = float(np.mean(present)) / consensus if present and consensus else math.nan
    return [
        row("stability_index", family, index, UNITLESS, subject=name),
        row("consensus_importance", family, consensus, unit, subject=name),
    ]
