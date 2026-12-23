"""The tree's fit of a configuration with its attribution, TreeSHAP and interactions.

What its file holds of them, and the sums that must hold on it.
"""


def _sums(found, with_interactions):
    """Return the tree's sums that are made again on its file, `found`.

    The base plus the contributions of each row against its prediction and, with
    `with_interactions`, each row of interactions against the contribution of its
    column.
    """
    from epf.run.shared.additivity.explained_prediction import explained_prediction
    from epf.run.shared.additivity.explanation_sum import summed
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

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


def _stopped(trees):
    """Return why a fit that keeps `trees` trees stops, and how many it makes.

    By `"ceiling"`, `MOST_TREES`, if with `PATIENCE_TREES` more trees it would pass it,
    and if not by `"patience"`.
    """
    from epf.run.hyperparameters import MOST_TREES, PATIENCE_TREES

    if trees + PATIENCE_TREES > MOST_TREES:
        return "ceiling", MOST_TREES
    return "patience", trees + PATIENCE_TREES


def _said(trees) -> str:
    """Return how a fit that keeps `trees` trees stopped, in a line."""
    from epf.run.shared.stop_reasons import STOPPED

    why, grown = _stopped(trees)
    return f"{grown} trees, the best at {trees}; {STOPPED[why]}"


def fitted(X, y, groups, parts, explained, seed, numbers, with_interactions):
    """Fit the tree of a configuration and explain the rows of the explained days.

    Early stopping stops it when the validation stops improving. With
    `with_interactions`, it also explains the interactions of a sample of
    `INTERACTION_ROWS` of those rows. `groups` is the group of each column of `X`, and
    `numbers` the point of the configuration.
    """
    import numpy as np

    from epf.parameters import INTERACTION_ROWS
    from epf.run.shared.additivity.additivity_tolerance import TOLERANCE
    from epf.run.shared.additivity.explanation_sum import strayed
    from epf.run.shared.fitted_model import Fitted
    from epf.run.tree import fit_rows
    from epf.shared.seeded import seeded
    from epf.shared.units import PRICE_UNITS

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
        seed,
        validation=(X[validation], y[validation]),
        predicting=(X[shown], X[test]),
        explaining=(X[shown],),
        interacting=(X[shown].iloc[sample],) if with_interactions else (),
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
    if with_interactions:
        # Each row of interactions returns the contribution of its column.
        (interactions,) = fit.interactions
        gap = max(gap, strayed(0.0, interactions, 2, values[sample]))
        arrays |= {"interaction_rows": sample, "interactions": interactions}
    return Fitted(
        test_predicted,
        y[test].to_numpy(),
        arrays,
        gap,
        TOLERANCE,
        stored=lambda found: _sums(found, with_interactions),
        said=_said(int(fit.trees)),
    )
