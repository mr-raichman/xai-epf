"""The results of a pass: its measures written, and its figures drawn from them.

They are told from what the pass saved, fitting nothing again.
"""

from pathlib import Path

from xai_epf import Refusal, information_sets
from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.passes.held import Held


def redraw(door: Door, set_name: str, lean: Lean) -> None:
    """Tell again the last pass of a kind and an information set."""
    from xai_epf import paths, terminal
    from xai_epf.passes import folder, held

    # Refused where it is none, before its passes are looked for.
    set_name = information_sets.resolved(set_name).name
    found = folder.passes(door, lean, set_name)
    if not found:
        kind = "lean" if lean else "measurement"
        passes = paths.relative(paths.passes(lean, set_name))
        raise Refusal(f"no {kind} pass in {passes}/")
    where = found[-1]
    terminal.tell(f"Pass {where.name}\n")
    write(door, where, held.read(door, where))


def write(door: Door, where: Path, held: Held) -> None:
    from xai_epf.passes.figures.draw import draw
    from xai_epf.passes.measures import write as measures

    if not held.complete:
        raise Refusal(f"the pass {where.name} has no complete family")
    groups = information_sets.groups()
    at_the_hour = information_sets.at_the_hour(groups)
    results = measures.write(door, where, held, at_the_hour)
    draw(door, where, held.records, results, groups, at_the_hour)
