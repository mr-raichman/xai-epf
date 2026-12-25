"""The interactions a fitted model saved, of each series with each group."""

from collections.abc import Mapping

import numpy as np


def interactions(
    model: Mapping[str, np.ndarray],
) -> dict[str, dict[str, np.ndarray]]:
    """Return the interactions of each series with a panel, by its name and by group.

    Each one is that of each row of the model's interactions, in `float64`: under the
    series' own name, its effect without interactions, and under that of each other
    group, in the order of `ordered`, the sum of those of the group's columns, doubled,
    because SHAP splits that of a pair in equal parts between its two columns.
    """
    from xai_epf.shared.shared.dependence_groups import present
    from xai_epf.shared.shared.saved_explanations.group_members import members
    from xai_epf.shared.shared.saved_explanations.group_order import ordered

    groups = model["groups"]
    values = np.asarray(model["interactions"], dtype=np.float64)
    columns = {name: members(model, name).item() for name in present(model)}
    return {
        name: {
            other: values[:, j, j]
            if other == name
            else 2 * values[:, j, groups == other].sum(axis=1)
            for other in ordered(dict.fromkeys(groups))
        }
        for name, j in columns.items()
    }
