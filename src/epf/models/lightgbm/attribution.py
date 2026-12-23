"""L'atribució de l'arbre, TreeSHAP i les seves interaccions, sobre el seu fitxer."""


def sums(found, with_interactions):
    """Torna les sumes de l'arbre que es tornen a fer sobre el seu fitxer, `found`.

    La base més les contribucions de cada fila contra la seva predicció i, amb
    `with_interactions`, cada fila d'interaccions contra la contribució de la seva
    columna.
    """
    from epf.contract.explanation import explained_prediction, summed
    from epf.parameters import HOURS_PER_DAY

    found_sums = [
        (
            *summed(found["base"], found["values"], 1),
            explained_prediction(found, HOURS_PER_DAY),
        )
    ]
    if with_interactions:
        found_sums.append(
            (
                *summed(0.0, found["interactions"], 2),
                found["values"][found["interaction_rows"]],
            )
        )
    return found_sums
