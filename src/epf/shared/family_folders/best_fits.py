"""The best configuration of each seed of a pass, read from the files of its models."""


def best_fits(where, complete):
    """Return the best configuration of each seed of the complete families, `complete`.

    Of each one, the test days, `days`, and the prediction and the price of each one,
    `predicted` and `actual`, `(days, 24)`, and what the file carries of `training_mae`
    and `training_mse`. It fails if a file's rows are not those of the days it says.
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
                        f"{paths.relative(path)}: {model['predicted'].size} rows for "
                        f"{len(days)} test days"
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
