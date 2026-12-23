"""Whether a saved model's explanation still gives back its prediction, read from its file.

The base plus the contributions are summed again on what was written, against the margin
of their space plus what rounding to `float32` may have moved.
"""

import numpy as np

# El que es pot moure un nombre, en relatiu, en desar-lo a `float32`, que és com es
# desen les taules de més d'una dimensió: la meitat de l'èpsilon del format.
_ROUNDING = np.finfo(np.float32).eps / 2


def read_back(path, stored, tolerance):
    """Torna la distància i el marge de la suma que més se'n passa en un fitxer desat.

    El marge és `tolerance` més el que l'arrodoniment a `float32` pot haver mogut els
    termes de la suma, i una distància dins del marge vol dir que el fitxer torna el que
    explica. `stored` és la funció de la família que dona les sumes del fitxer.
    """
    worst = []
    with np.load(path) as found:
        for total, magnitude, target in stored(found):
            target = np.asarray(target, dtype=np.float64)
            distance = np.abs(total - target).ravel()
            margin = (tolerance + _ROUNDING * (magnitude + np.abs(target))).ravel()
            # `argmax` i no `nanargmax`: una suma que no és un número ha de guanyar.
            index = int(np.argmax(distance - margin))
            worst.append((float(distance[index]), float(margin[index])))
    return max(worst, key=lambda pair: np.nan_to_num(pair[0] - pair[1], nan=np.inf))
