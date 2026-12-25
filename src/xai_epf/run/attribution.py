"""The tree's fit of a configuration with its attribution, TreeSHAP and interactions.

What its file holds of them, and the sums that must hold on it.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from xai_epf.run.shared.fitted_model import Fitted
from xai_epf.run.shared.split import Partition


def _sums(
    found: Mapping[str, np.ndarray], *, with_interactions: bool
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return the tree's sums that are made again on its file, `found`.

    The base plus the contributions of each row against its prediction and, with
    `with_interactions`, each row of interactions against the contribution of its
    column.
    """
    from xai_epf.run.shared.additivity.explained_prediction import explained_prediction
    from xai_epf.run.shared.additivity.explanation_sum import summed
    from xai_epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    found_sums = [
        (
            *summed(found["base"], found["values"], 1),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
    if with_interactions:
        found_sums.append(
            (
                *summed(0.0, found["interactions"], 2),
                found["values"][found["interaction_rows"]],
            )
        )
    return found_sums


def _stopped(trees: int) -> tuple[str, int]:
    """Return why a fit that keeps `trees` trees stops, and how many it makes.

    By `"ceiling"`, `MOST_TREES`, if with `PATIENCE_TREES` more trees it would pass it,
    and if not by `"patience"`.
    """
    from xai_epf.run.hyperparameters import MOST_TREES, PATIENCE_TREES

    if trees + PATIENCE_TREES > MOST_TREES:
        return "ceiling", MOST_TREES
    return "patience", trees + PATIENCE_TREES


def _said(trees: int) -> str:
    """Return how a fit that keeps `trees` trees stopped, in a line."""
    from xai_epf.run.shared.stop_reasons import STOPPED

    why, grown = _stopped(trees)
    return f"{grown} trees, the best at {trees}; {STOPPED[why]}"


def _sample(count: int, seed: int) -> np.ndarray:
    """Return which of `count` explained rows the interactions are explained of.

    They are `INTERACTION_ROWS` of them, or all if they are fewer, in order.
    """
    from xai_epf.parameters import INTERACTION_ROWS
    from xai_epf.shared.seeded import seeded

    return np.sort(
        np.random.default_rng(seeded("interactions", seed)).choice(
            count, min(INTERACTION_ROWS, count), replace=False
        )
    )


def fitted(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    parts: Partition,
    explained: pd.DatetimeIndex,
    seed: int,
    numbers: dict[str, Any],
    *,
    with_interactions: bool,
) -> tuple[Fitted, str]:
    """Fit the tree of a configuration and explain the rows of the explained days.

    Early stopping stops it when the validation stops improving. With
    `with_interactions`, it also explains the interactions of a sample of
    `INTERACTION_ROWS` of those rows. `groups` is the group of each column of `X`, and
    `numbers` the point of the configuration. It also returns how the fit stopped, in a
    line.
    """
    from xai_epf.run.shared.additivity.additivity_tolerance import TOLERANCE
    from xai_epf.run.shared.additivity.explanation_sum import strayed
    from xai_epf.run.tree import fit_rows
    from xai_epf.shared.units import PRICE_UNITS

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    samples = [_sample(int(shown.sum()), seed)] if with_interactions else []
    fit = fit_rows(
        X[training],
        y[training],
        numbers,
        seed,
        validation=(X[validation], y[validation]),
        predicting=(X[shown], X[test]),
        explaining=(X[shown],),
        interacting=[X[shown].iloc[sample] for sample in samples],
    )
    ((values, base),) = fit.attributions
    shown_predicted, test_predicted = fit.predictions
    # The base plus the contributions returns the prediction.
    gap = strayed(base, values, 1, shown_predicted)
    arrays = {
        "columns": np.array(X.columns, dtype=str),
        "groups": groups,
        "inputs": X[shown].to_numpy(),
        "unit": PRICE_UNITS,
        "values": values,
        "base": base,
        "trees": fit.trees,
    }
    for sample, interactions in zip(samples, fit.interactions, strict=True):
        # Each row of interactions returns the contribution of its column.
        gap = max(gap, strayed(0.0, interactions, 2, values[sample]))
        arrays["interaction_rows"], arrays["interactions"] = sample, interactions
    model = Fitted(
        test_predicted,
        y[test].to_numpy(),
        arrays,
        gap,
        TOLERANCE,
        stored=lambda found: _sums(found, with_interactions=with_interactions),
    )
    return model, _said(int(fit.trees))
