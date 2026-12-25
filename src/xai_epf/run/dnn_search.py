"""The network's search, on the space of the code of Marcjasz et al. (2023)."""

from typing import TYPE_CHECKING, Any

import pandas as pd

from xai_epf.run import fixed
from xai_epf.run.searcher import Searcher

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial

# The search's matrix, the daily one, as the pass's.
_MATRIX = "daily"

# No grid: TPE samples the space.
_GRID = None

# Trials of the search at each seed, 100 for the computation, where Marcjasz et al.
# (2023) make 2048, requested in waves of 5, half of the 10 TPE chooses at random before
# using its model, so that the model is updated often. A wave is requested whole when
# the previous one has returned whole, and TPE chooses from the returned trials, so that
# a search makes the same trials however many processes there are.
_TRIALS = 100
_TRIALS_PER_WAVE = 5

# The space of `Python/nn.py`, the file of the search of the code of Marcjasz et al.
# (2023), without its selectors of input blocks, because the network reads all the
# columns, nor the dropout nor the four L1, switched off in the best trial of each of
# its point studies, and the L1 moreover inside the loss that stops and scores a fit.
_LAYERS = 2
# From 64 neurons: no layer of the best 5% of the trials of those studies has fewer, and
# Lago et al. (2021) take out a layer of fewer than 50.
_NEURONS = (64, 1024)
# Without sigmoid or tanh, never in that best 5%, nor softmax, through which
# DeepExplainer's explanation does not return the prediction.
_ACTIVATIONS = ("relu", "elu", "softplus")
# Up to 1e-2, a decade above that best 5%, as 1e-5 is one below it.
_LEARNING_RATE = (1e-5, 1e-2)
# The batch in days, which that code fixes at 32, searched: each seed chooses its own.
_BATCHES = (32, 64, 128, 256)

# How it is searched, which the study saves and compares with the current one: the
# space, the sampler and the waves, which decide which configurations a study has, and
# the network's fixed numbers.
_FIXED = fixed.FIXED
_SPACE = {
    "layers": _LAYERS,
    "neurons": _NEURONS,
    "activations": _ACTIVATIONS,
    "learning_rate": _LEARNING_RATE,
    "batches": _BATCHES,
    "sampler": {"name": "TPE", "multivariate": False, "constant_liar": False},
    "trials_per_wave": _TRIALS_PER_WAVE,
}


def _drawn(trial: "Trial") -> dict[str, Any]:
    """Return the numbers of a trial, as `network.fit_rows` reads them."""
    layers = range(1, _LAYERS + 1)
    # The sampler draws them all from a single stream, and in another order it would
    # draw others.
    return {
        "hidden": [trial.integer(f"neurons_{layer}", *_NEURONS) for layer in layers],
        "activation": [
            trial.categorical(f"activation_{layer}", _ACTIVATIONS) for layer in layers
        ],
        "learning_rate": trial.real("learning_rate", *_LEARNING_RATE, log=True),
        "batch": trial.categorical("batch", _BATCHES),
    }


def tried(
    drawn: dict[str, Any],
    train: tuple[pd.DataFrame, pd.DataFrame],
    validate: tuple[pd.DataFrame, pd.DataFrame],
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Fit the numbers of a trial, `drawn`, and score them by the validation loss.

    It is fitted with the training rows, `train`, with early stopping on the whole
    validation, `validate`. The loss is Keras's validation loss, as the one the
    article's code scores by, and without any penalty it is the MAE. It returns the
    numbers, the score and the epoch it keeps.
    """
    from xai_epf.run.shared.dnn import network

    fit = network.fit_rows(
        train, validate, drawn, seed, scoring=(validate,), predicting=(), explaining=()
    )
    (loss,) = fit.losses
    return drawn, loss, {"epochs": fit.epoch}


# What the runner reads of this search.
SEARCH = Searcher(
    matrix=_MATRIX,
    grid=_GRID,
    space=_SPACE,
    fixed=_FIXED,
    drawn=_drawn,
    trials=_TRIALS,
    per_wave=_TRIALS_PER_WAVE,
)
