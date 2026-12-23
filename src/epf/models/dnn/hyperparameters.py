"""Els números de la xarxa neuronal."""

from epf.models.hyperparameters import EPOCHS, PATIENCE_BATCH, PATIENCE_EPOCHS
from epf.parameters import THREADS

# Tots els números fixos que llegeixen els trials i els ajustos.
FIXED = {
    "epochs": EPOCHS,
    "patience": PATIENCE_EPOCHS,
    "patience_batch": PATIENCE_BATCH,
    "threads": THREADS,
}
