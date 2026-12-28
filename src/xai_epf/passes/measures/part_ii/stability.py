"""How much the models of a seed differ in what each group contributes."""

import numpy as np

from xai_epf.passes.measures.part_ii.model import Summary
from xai_epf.passes.measures.table import Row


def stability(models: list[Summary]) -> dict[str, tuple[float, float]]:
    """How each group deviates among a seed's models, and its magnitude.

    The deviation is that of the stability index of Caraker et al. (2026b): the sample
    one among the models of the group's contribution to a row, its mean over the rows.
    The magnitude is the mean absolute contribution of all. `models` explain the same
    rows.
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
    # A group the elastic net leaves at zero everywhere has no importance to divide by.
    index = float(np.mean(present)) / consensus if present and consensus else math.nan
    return [
        row("stability_index", family, index, UNITLESS, subject=name),
        row("consensus_importance", family, consensus, unit, subject=name),
    ]
