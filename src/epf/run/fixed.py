"""The fixed numbers every trial and fit of the network reads, by their names."""

from epf.parameters import THREADS
from epf.run.hyperparameters import EPOCHS, PATIENCE_BATCH, PATIENCE_EPOCHS

FIXED = {
    "epochs": EPOCHS,
    "patience": PATIENCE_EPOCHS,
    "patience_batch": PATIENCE_BATCH,
    "threads": THREADS,
}
