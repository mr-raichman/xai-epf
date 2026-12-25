"""An information set resolved, by the name `--set` takes, an unknown name refused."""

from xai_epf.shared.information_sets.information import Resolved


def resolved(name: str) -> Resolved:
    """Return the information set `name` resolved, and refuse it as `every` does.

    It also refuses a name that is of no information set.
    """
    from xai_epf import Refusal
    from xai_epf.shared.information_sets.information import every

    found = every()
    if name not in found:
        raise Refusal(
            f'"{name}" is no information set; the information sets: {", ".join(found)}'
        )
    return found[name]
