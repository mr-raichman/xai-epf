"""The fixed numbers every trial and fit of the network reads, by their names."""

from epf.models.hyperparameters import EPOCHS, PATIENCE_BATCH, PATIENCE_EPOCHS
from epf.parameters import THREADS

FIXED = {
    "epochs": EPOCHS,
    "patience": PATIENCE_EPOCHS,
    "patience_batch": PATIENCE_BATCH,
    "threads": THREADS,
}
