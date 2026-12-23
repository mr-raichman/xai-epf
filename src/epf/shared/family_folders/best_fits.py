"""The best configuration of each seed of a pass, read from the files of its models."""


def best_fits(where, complete):
    """Torna la millor configuració de cada seed de les famílies completes, `complete`.

    De cada una, els dies de prova, `days`, i la predicció i el preu de cada un,
    `predicted` i `actual`, `(dies, 24)`, i el que el fitxer porti de `training_mae` i
    `training_mse`. Falla si les files d'un fitxer no són les dels dies que diu.
    """
    import numpy as np

    from epf.shared import paths
    from epf.shared.family_folders.fitted_files import fitted_files
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    found = {}
    for family in complete:
        found[family] = {}
        for (seed, rank), path in fitted_files(where / family).items():
            if rank:
                continue
            with np.load(path) as model:
                days = model["days_test"]
                if model["predicted"].size != len(days) * HOURS_PER_DAY:
                    raise ValueError(
                        f"{paths.relative(path)}: {model['predicted'].size} files per "
                        f"a {len(days)} dies de prova"
                    )
                found[family][seed] = {
                    "days": days,
                    "days_training": model["days_training"],
                    "days_validation": model["days_validation"],
                    "predicted": model["predicted"].reshape(len(days), -1),
                    "actual": model["actual"].reshape(len(days), -1),
                } | {
                    name: model[name].item()
                    for name in ("training_mae", "training_mse")
                    if name in model.files
                }
    return found
