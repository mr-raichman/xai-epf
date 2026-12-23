"""The tree's fit of a configuration with its attribution, TreeSHAP and interactions.

What its file holds of them, and the sums that must hold on it.
"""


def _sums(found, with_interactions):
    """Torna les sumes de l'arbre que es tornen a fer sobre el seu fitxer, `found`.

    La base més les contribucions de cada fila contra la seva predicció i, amb
    `with_interactions`, cada fila d'interaccions contra la contribució de la seva
    columna.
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
    """Ajusta l'arbre d'una configuració i n'explica les files dels dies explicats.

    L'early stopping l'atura quan la validació deixa de millorar. Amb
    `with_interactions`, explica també les interaccions d'una mostra de
    `INTERACTION_ROWS` d'aquelles files. `groups` és el grup de cada columna de `X`, i
    `numbers` el punt de la configuració.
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
    # La base més les contribucions torna la predicció.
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
        # Cada fila d'interaccions torna la contribució de la seva columna.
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
