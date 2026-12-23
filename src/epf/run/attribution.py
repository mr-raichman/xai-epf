"""The tree's fit of a configuration with its attribution, TreeSHAP and interactions.

What its file holds of them, and the sums that must hold on it.
"""


def _sums(found, with_interactions):
    """Return the tree's sums that are made again on its file, `found`.

    The base plus the contributions of each row against its prediction and, with
    `with_interactions`, each row of interactions against the contribution of its
    column.
    """
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY
    from epf.run.shared.additivity.explained_prediction import explained_prediction
    from epf.run.shared.additivity.explanation_sum import summed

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


def fitted(X, y, groups, parts, explained, seed, numbers, with_interactions):
    """Fit the tree of a configuration and explain the rows of the explained days.

    Early stopping stops it when the validation stops improving. With
    `with_interactions`, it also explains the interactions of a sample of
    `INTERACTION_ROWS` of those rows. `groups` is the group of each column of `X`, and
    `numbers` the point of the configuration.
    """
    import numpy as np

    from epf.shared.units import PRICE_UNITS
    from epf.run.shared.additivity.additivity_tolerance import TOLERANCE
    from epf.run.shared.fitted_model import Fitted
    from epf.run.hyperparameters import MOST_TREES
    from epf.run.tree import fit_rows
    from epf.parameters import INTERACTION_ROWS
    from epf.shared.seeded import seeded

    training, validation, test, shown = (
        X.index.isin(days) for days in (*parts, explained)
    )
    if with_interactions:
        count = int(shown.sum())
        sample = np.sort(
            np.random.default_rng(seeded("interactions", seed)).choice(
                count, min(INTERACTION_ROWS, count), replace=False
            )
        )
    fit = fit_rows(
        X[training],
        y[training],
        numbers,
        MOST_TREES,
        seed,
        validation=(X[validation], y[validation]),
        predicting=(X[shown], X[test]),
        explaining=X[shown],
        interacting=X[shown].iloc[sample] if with_interactions else None,
    )
    values, base = fit.attribution
    shown_predicted, test_predicted = fit.predictions
    # The base plus the contributions returns the prediction.
    gap = np.abs(base + values.sum(axis=1) - shown_predicted).max()
    arrays = {
        "columns": np.array(X.columns, dtype=str),
        "groups": groups,
        "inputs": X[shown].to_numpy(),
        "unit": PRICE_UNITS,
        "values": values,
        "base": base,
        "trees": fit.trees,
    }
    if with_interactions:
        # Each row of interactions returns the contribution of its column.
        gap = max(gap, np.abs(fit.interactions.sum(axis=2) - values[sample]).max())
        arrays |= {"interaction_rows": sample, "interactions": fit.interactions}
    return Fitted(
        test_predicted,
        y[test].to_numpy(),
        arrays,
        gap,
        TOLERANCE,
        stored=lambda found: _sums(found, with_interactions),
    )
