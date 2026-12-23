"""What an explanation sums to: its base plus its contributions."""


def summed(base, values, axis):
    """Torna la base més les contribucions sumades sobre `axis`, en `float64`.

    Torna també la suma dels seus valors absoluts, que fita el que l'arrodoniment a
    `float32` hi pot haver mogut.
    """
    import numpy as np

    base = np.asarray(base, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    return base + values.sum(axis=axis), np.abs(base) + np.abs(values).sum(axis=axis)
