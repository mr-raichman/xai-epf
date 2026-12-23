"""Les figures de l'elastic net, del que la passada va desar.

Són a l'espai transformat, i no en EUR/MWh.
"""


def draw(folder, main, secondary, colour):
    """Dibuixa la dependència d'una família a `folder`, de `colour`, el seu color.

    `main` i `secondary` són els números de la Part II de la passada.
    """
    import numpy as np

    from epf.contract import first_explained
    from epf.models import dependence

    found = first_explained.first_explained(folder)
    if found is None:
        return
    seed, path = found
    with np.load(path) as model:
        dependence.dependence(folder, seed, model, main, secondary, colour)
