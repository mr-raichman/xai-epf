"""What fitting any family at a seed and a configuration gives."""

import collections

# La predicció i el preu de les files de prova en el mateix ordre, el que es desa de
# l'explicació, el pitjor residu de l'explicació contra la predicció que explica, amb
# el marge que li toca, i, de les explicades, les sumes que es tornen a fer sobre el
# fitxer desat. Un banc de comparació no explica res i deixa el residu a zero, que el
# seu fitxer també desa.
Fitted = collections.namedtuple(
    "Fitted",
    "predicted actual arrays gap tolerance stored",
    defaults=(0.0, None, None),
)
