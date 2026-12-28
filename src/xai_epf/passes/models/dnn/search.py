"""How the network is searched: what a trial draws, and its score."""

from typing import TYPE_CHECKING, Any

from xai_epf.passes.models.dnn.hyperparameters import (
    ACTIVATIONS,
    BATCHES,
    LAYERS,
    LEARNING_RATE,
    NEURONS,
    TRIALS,
    TRIALS_PER_WAVE,
)
from xai_epf.passes.models.family import Rows, Searcher, Tried

if TYPE_CHECKING:
    from xai_epf.outside.optuna import Trial


def _drawn(trial: "Trial") -> dict[str, Any]:
    layers = range(1, LAYERS + 1)
    # The sampler draws them all from a single stream, and in another order it would
    # draw others.
    return {
        "hidden": [trial.integer(f"neurons_{layer}", *NEURONS) for layer in layers],
        "activation": [
            trial.categorical(f"activation_{layer}", ACTIVATIONS) for layer in layers
        ],
        "learning_rate": trial.real("learning_rate", *LEARNING_RATE, log=True),
        "batch": trial.categorical("batch", BATCHES),
    }


def _tried(training: Rows, validation: Rows, drawn: dict[str, Any], seed: int) -> Tried:
    """Fit the numbers of a trial, and score them by the loss of the validation rows.

    That loss is what the article's code scores by, and without any penalty it is the
    MAE.
    """
    from xai_epf.passes.models.dnn import network

    fit = network.fit_rows(
        training,
        validation,
        drawn,
        seed,
        scoring=(validation,),
        predicting=(),
        explaining=(),
    )
    (loss,) = fit.losses
    return Tried(drawn, loss, {"epochs": fit.epoch})


SEARCHER = Searcher(
    grid=None,
    # The sampler and the waves too, which decide which configurations a study has.
    space={
        "layers": LAYERS,
        "neurons": NEURONS,
        "activations": ACTIVATIONS,
        "learning_rate": LEARNING_RATE,
        "batches": BATCHES,
        "sampler": {"name": "TPE", "multivariate": False, "constant_liar": False},
        "trials_per_wave": TRIALS_PER_WAVE,
    },
    drawn=_drawn,
    tried=_tried,
    trials=TRIALS,
    per_wave=TRIALS_PER_WAVE,
)
