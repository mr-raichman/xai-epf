"""The fixed numbers every trial and fit of the network reads, by their names."""

from xai_epf.parameters import THREADS
from xai_epf.run.hyperparameters import EPOCHS, PATIENCE_BATCH, PATIENCE_EPOCHS

FIXED = {
    "epochs": EPOCHS,
    "patience": PATIENCE_EPOCHS,
    "patience_batch": PATIENCE_BATCH,
    "threads": THREADS,
}
