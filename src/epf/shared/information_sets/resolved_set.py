"""An information set resolved, by the name `--set` takes, an unknown name refused."""


def resolved(name):
    """Torna l'information set `name` resolt, i el refusa com `every`.

    Refusa també un nom que no és de cap information set.
    """
    from epf import Refusal
    from epf.shared.information_sets.information import every

    found = every()
    if name not in found:
        raise Refusal(
            f'"{name}" no és cap information set; els information sets: '
            f"{', '.join(found)}"
        )
    return found[name]
