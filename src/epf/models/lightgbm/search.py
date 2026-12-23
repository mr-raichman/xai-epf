"""La cerca de l'arbre, sobre la graella del grup de Trebbien et al. (2023).

L'article no publica la seva cerca, i el seu codi, que la porta, no és enlloc. La
graella és la del codi de dos dels seus autors per a un altre problema, amb LightGBM.
"""

from epf.contract.searches import Searcher
from epf.models.lightgbm.hyperparameters import NAME
from epf.models.lightgbm.train import FAMILIES

# La matriu de la cerca, la per hora, com la de la passada.
_MATRIX = "hourly"

# La graella del codi de Kruse, Schäfer i Witthaut (2022) per a l'activació de la
# reserva secundària, `scripts/6_model_fit.py` de `johkruse/XAI-for-aFRR-activation`; la
# mostra de files 0.75 en lloc del seu 0.9, que deixa fora les files de quart en quart
# fins a la meitat.
_GRID = {
    "num_leaves": (10, 30, 200, 900),
    "max_depth": (10, 5),
    "subsample": (1.0, 0.75, 0.5),
    "learning_rate": (0.001, 0.05, 0.01, 0.1),
    "min_child_samples": (50, 100, 500),
}

# Com es cerca, que el study desa i compara amb el d'ara: la graella, i els números
# fixos de la família.
_SPACE = _GRID
_FIXED = FAMILIES[NAME]["fixed"]


def _drawn(family, trial):
    """Torna el punt de la graella que proposa un trial."""
    return {name: trial.categorical(name, values) for name, values in _GRID.items()}


def _trial(family, drawn, train, validate, seed):
    """Ajusta el punt d'un trial, `drawn`, i el puntua pel MAE de la validació.

    S'ajusta amb les files d'entrenament, `train`, i l'early stopping l'atura quan la
    validació, `validate`, deixa de millorar, com a la passada. Torna el punt, la
    puntuació i els arbres amb què es queda.
    """
    from epf.contract.metrics import mae
    from epf.models.lightgbm.hyperparameters import MOST_TREES
    from epf.models.lightgbm.train import fit_rows

    (X, y), (X_validate, y_validate) = train, validate
    fit = fit_rows(
        X, y, drawn, MOST_TREES, seed, validation=validate, predicting=(X_validate,)
    )
    return drawn, mae(fit.predictions[0], y_validate), {"trees": fit.trees}


# What the runner reads of this search.
SEARCH = Searcher(
    matrix=_MATRIX, grid=_GRID, space=_SPACE, fixed=_FIXED, drawn=_drawn, trial=_trial
)
