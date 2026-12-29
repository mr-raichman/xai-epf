"""The results of a pass: its measures written, and its figures drawn from them.

They are told from what the pass saved, fitting nothing again.
"""

from pathlib import Path

from xai_epf import Refusal
from xai_epf.door import Door
from xai_epf.inputs import information_sets
from xai_epf.lean import Lean
from xai_epf.passes.held import Held


def redraw(door: Door, set_name: str, lean: Lean) -> None:
    from xai_epf.files import paths
    from xai_epf.passes import folder, held
    from xai_epf.terminal import stderr

    # Refused where it is none, before its passes are looked for.
    set_name = information_sets.resolved(set_name).name
    found = folder.passes(door, lean, set_name)
    if not found:
        kind = "lean" if lean else "measurement"
        passes = paths.relative(paths.passes(lean, set_name))
        raise Refusal(f"no {kind} pass in {passes}/")
    where = found[-1]
    stderr.tell(f"Pass {where.name}\n")
    write(door, where, held.read(door, where))


def write(door: Door, where: Path, held: Held) -> None:
    from xai_epf.figures.draw import draw
    from xai_epf.measures import write as measures

    if not held.complete:
        raise Refusal(f"the pass {where.name} has no complete family")
    groups = information_sets.groups()
    at_the_hour = information_sets.at_the_hour(groups)
    results = measures.write(door, where, held, at_the_hour)
    draw(door, where, held.records, results, groups, at_the_hour)
