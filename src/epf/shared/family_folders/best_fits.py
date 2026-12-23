"""The best configuration of each seed of a pass, read from the files of its models."""


def best_fits(where, complete):
    """Return the best configuration of each seed of the complete families, `complete`.

    By family and by seed, what `_read` returns of it.
    """
    from epf.shared.family_folders.fitted_files import fitted_files

    return {
        family: {
            seed: _read(path)
            for (seed, rank), path in fitted_files(where / family).items()
            if not rank
        }
        for family in complete
    }


def _read(path):
    """Return what is read of a fitted model, by its file.

    Its test days, `days`, and the prediction and the price of each one, `predicted` and
    `actual`, `(days, 24)`; its training and validation days, `days_training` and
    `days_validation`; and what the file carries of `training_mae` and `training_mse`.
    It fails if the file's rows are not those of the days it says.
    """
    import numpy as np

    from epf.shared import paths
    from epf.shared.calendar.hours_per_day import HOURS_PER_DAY

    with np.load(path) as model:
        days = model["days_test"]
        if model["predicted"].size != len(days) * HOURS_PER_DAY:
            raise ValueError(
                f"{paths.relative(path)}: {model['predicted'].size} rows for "
                f"{len(days)} test days"
            )
        return {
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
