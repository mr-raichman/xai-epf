"""A configuration of the tree fitted, with its attribution and its interactions."""

from typing import Any

import numpy as np
import pandas as pd

from xai_epf.passes.models.family import Fitted, Rows, Stop


def fitted(
    training: Rows,
    validation: Rows,
    test: pd.DataFrame,
    explained: pd.DataFrame,
    _price: pd.DataFrame,
    seed: int,
    numbers: dict[str, Any],
    rank: int,
) -> Fitted:
    return fitted_and_explained(
        training,
        validation,
        test,
        explained,
        seed,
        numbers,
        with_interactions=rank == 0,
    )


def fitted_and_explained(
    training: Rows,
    validation: Rows,
    test: pd.DataFrame,
    explained: pd.DataFrame,
    seed: int,
    numbers: dict[str, Any],
    *,
    with_interactions: bool,
) -> Fitted:
    from xai_epf.passes.models.family import Attribution, Interactions
    from xai_epf.passes.models.lightgbm.tree import fit_rows
    from xai_epf.units import PRICE_UNITS

    samples = [_sample(len(explained), seed)] if with_interactions else []
    fit = fit_rows(
        training,
        validation,
        numbers,
        seed,
        predicting=(explained, test),
        explaining=(explained,),
        interacting=[explained.iloc[sample] for sample in samples],
    )
    ((values, base),) = fit.attributions
    shown, predicted = fit.predictions
    interactions = list(map(Interactions, samples, fit.interactions))
    return Fitted(
        predicted,
        {"trees": fit.trees},
        _stopped(fit.trees),
        Attribution(
            np.array(explained.columns, dtype=str),
            explained.to_numpy(),
            PRICE_UNITS,
            values,
            base,
            shown,
            interactions=interactions[0] if interactions else None,
        ),
    )


def _sample(count: int, seed: int) -> np.ndarray:
    """Return which of `count` explained rows the interactions are explained of.

    All, if they are fewer than the sample, and always in order.
    """
    from xai_epf.parameters import INTERACTION_ROWS
    from xai_epf.seeds import seeded

    return np.sort(
        np.random.default_rng(seeded("interactions", seed)).choice(
            count, min(INTERACTION_ROWS, count), replace=False
        )
    )


def _stopped(trees: int) -> Stop:
    """Return why a fit that keeps `trees` trees stopped, which LightGBM does not say.

    The patience's trees come after the one it keeps, unless they pass the ceiling.
    """
    from xai_epf.passes.models.lightgbm.hyperparameters import MOST_TREES, PATIENCE

    made = trees + PATIENCE
    if made > MOST_TREES:
        return Stop("ceiling", MOST_TREES, "tree", trees)
    return Stop("patience", made, "tree", trees)
