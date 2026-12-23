"""An information set resolved, by the name `--set` takes, an unknown name refused."""


def resolved(name):
    """Return the information set `name` resolved, and refuse it as `every` does.

    It also refuses a name that is of no information set.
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
