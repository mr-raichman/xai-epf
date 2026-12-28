"""What stands on disk where a pass would be made, and whether the last can go on.

A pass goes on over other code: whether that changed the method or a comment is for the
person who goes on with it to know. Over other matrices or other libraries its families
could not be compared, and over another lean variant it would mix the values of two.
"""

from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from xai_epf import paths, wording
from xai_epf.door import Door
from xai_epf.lean import Lean
from xai_epf.passes.family_record import FamilyRecord
from xai_epf.passes.held import Held
from xai_epf.passes.protocol.progress import Count
from xai_epf.passes.protocol.search.study import Making


class Standing(NamedTuple):
    """`paths` are a folder with all it holds, where `whole`, or files.

    `line` may be of several: a pass that can go on has one a family. `made` says how a
    study was made otherwise, and is `None` of all that is no study.
    """

    paths: list[Path]
    whole: bool
    line: str
    made: str | None = None


def read(door: Door, lean: Lean, set_name: str) -> dict[Path, Held]:
    from xai_epf.passes import folder, held

    return {path: held.read(door, path) for path in folder.passes(door, lean, set_name)}


def standing(
    door: Door,
    lean: Lean,
    set_name: str,
    passes: Mapping[Path, Held],
    seeds: Sequence[int],
    most: Mapping[str, int],
    fingerprints: Mapping[str, str],
    makings: Mapping[tuple[str, int], Making],
) -> list[Standing]:
    where = paths.passes(lean, set_name)
    found = []
    for path in door.iterdir(where) if door.exists(where) else ():
        whole = door.is_dir(path)
        line = (
            _told_pass(
                path,
                passes[path].records,
                passes[path].files,
                lean,
                seeds,
                most,
                fingerprints,
            )
            if path in passes
            else _told_other(door, path, whole=whole)
        )
        found.append(Standing([path], whole, line))
    studies = [
        _outdated(door, lean, set_name, family, seed, making)
        for (family, seed), making in makings.items()
    ]
    return found + [study for study in studies if study is not None]


def _told_other(door: Door, path: Path, *, whole: bool) -> str:
    if not whole:
        return f"{paths.relative(path)}: is not a pass"
    files = sum(door.is_file(one) for one in door.glob(path, "**/*"))
    count = wording.counted(files, "file", "files")
    return f"{paths.relative(path)}/: {count}, is not a pass"


def _told_pass(
    path: Path,
    records: Mapping[str, FamilyRecord],
    files: Mapping[str, Collection[tuple[int, int]]],
    lean: Lean,
    seeds: Sequence[int],
    most: Mapping[str, int],
    fingerprints: Mapping[str, str],
) -> str:
    otherwise = _otherwise(records.values(), lean, fingerprints)
    if otherwise is not None:
        return f"The pass {path.name} {otherwise}"
    other = _of_other_code(records.values(), fingerprints)
    code = ", begun with different code" if other else ""
    return "\n".join(
        [
            f"{paths.relative(path)}/{code}",
            *_progress(records, files, seeds, most),
        ]
    )


def _otherwise(
    records: Collection[FamilyRecord], lean: Lean, fingerprints: Mapping[str, str]
) -> str | None:
    """Return `None` of a pass that can go on."""
    import xai_epf.lean
    from xai_epf.passes.protocol.fingerprints import told_apart

    then = told_apart(
        [record.fingerprints for record in records], fingerprints, but=("code",)
    )
    if then is not None:
        return then
    variants = sorted({str(record.lean) for record in records} - {str(lean)})
    if variants:
        return f'was begun with "{xai_epf.lean.flag(variants[0])}"'
    return None


def _of_other_code(
    records: Collection[FamilyRecord], fingerprints: Mapping[str, str]
) -> bool:
    return any(
        record.fingerprints["code"] != fingerprints["code"] for record in records
    )


def _progress(
    records: Mapping[str, FamilyRecord],
    files: Mapping[str, Collection[tuple[int, int]]],
    seeds: Sequence[int],
    most: Mapping[str, int],
) -> list[str]:
    from xai_epf.passes.protocol.progress import aligned

    counts = {
        family: _counts(records.get(family), files.get(family, ()), seeds, at_most)
        for family, at_most in most.items()
    }
    return list(aligned(counts).values())


def _counts(
    record: FamilyRecord | None,
    files: Collection[tuple[int, int]],
    seeds: Sequence[int],
    at_most: int,
) -> list[Count | None]:
    planned = {} if record is None else record.planned()
    missing = {} if record is None else record.missing(files)
    fits = {seed: len(planned[seed]) if seed in planned else at_most for seed in seeds}
    left = {
        seed: len(missing.get(seed, ())) if seed in planned else at_most
        for seed in seeds
    }
    whole = sum(seed in planned and seed not in missing for seed in seeds)
    total = sum(fits.values())
    return [
        (whole, len(seeds), "seed"),
        # No trials: they are of its searches, which outlive it and stand elsewhere.
        None,
        (total - sum(left.values()), total, "fit"),
    ]


def _outdated(
    door: Door, lean: Lean, set_name: str, family: str, seed: int, making: Making
) -> Standing | None:
    from xai_epf.outside import optuna
    from xai_epf.passes.protocol.search import files
    from xai_epf.passes.protocol.search.study import made_otherwise

    store = files.study(lean, set_name, family, seed)
    record = files.record(lean, set_name, family, seed)
    if not door.exists(store):
        return None
    study = optuna.loaded(door, store, family, seed)
    why = made_otherwise(study, making)
    if why is None:
        return None
    trials = wording.counted(study.count(), "trial", "trials")
    return Standing(
        [store, *([record] if door.exists(record) else [])],
        whole=False,
        line=f"{paths.relative(store)}: {trials}, made {why}",
        made=why,
    )


def delete(door: Door, found: list[Standing], lean: Lean, set_name: str) -> None:
    """Delete nothing where any of it is in no folder of the kind.

    What a person deleted while being asked is left as it is, gone.
    """
    roots = (paths.passes(lean, set_name), paths.searches(lean, set_name))
    every = {path: one.whole for one in found for path in one.paths}
    strays = [path for path in every if not any(map(path.is_relative_to, roots))]
    if strays:
        raise ValueError(
            f"{paths.relative(strays[0])} is not in the folder of the passes or of the "
            "searches of the kind"
        )
    for path, whole in every.items():
        if not whole:
            door.unlink(path)
        elif door.exists(path):
            door.rmtree(path)


def refuse_studies(door: Door, found: list[Standing], *, waited: bool) -> None:
    """Refuse to go on over studies made otherwise.

    `waited` is whether a person was waited for, who may have deleted some meanwhile.
    """
    from xai_epf.passes.protocol.search.study import refuse

    refuse(
        {
            one.paths[0]: one.made
            for one in found
            if one.made is not None and (not waited or door.exists(one.paths[0]))
        }
    )


def continuable(
    passes: Mapping[Path, Held],
    lean: Lean,
    chosen: Collection[str],
    fingerprints: Mapping[str, str],
) -> tuple[Path | None, bool]:
    if not passes:
        return None, False
    last, holds = list(passes.items())[-1]
    records = holds.records.values()
    if set(chosen) <= set(holds.complete) or _otherwise(records, lean, fingerprints):
        return None, False
    return last, _of_other_code(records, fingerprints)
