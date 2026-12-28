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
    """One thing a new pass would replace: its paths, and what a person is told of it.

    They are a folder with all it holds, `whole`, or files. `line` may be of several:
    that of a pass that can go on has one a family.
    """

    paths: list[Path]
    whole: bool
    line: str


def read(door: Door, lean: Lean, set_name: str) -> dict[Path, Held]:
    """Return what each pass of a kind and an information set holds, in their order."""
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
    """Return what a new pass of a kind and an information set would replace.

    That is all that stands among the `passes`, one or not, and each study of a family
    and a seed of `makings` made otherwise than as it says. `most` is how many fits of
    a seed each family the matrices let be fitted can have, and `seeds` those of the
    pass.
    """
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
    """Return the line of what stands among the passes and is none."""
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
    """Return why a pass cannot go on, or how far each family of one that can is."""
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
    """Return how a pass that cannot go on was begun, or `None` of one that can."""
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
    """Return the line of each family of `most`, as a pass being made shows it."""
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
    """Return the seeds a family has whole, and its fits, each of how many.

    A seed with no plan yet, all of them where the family has no record, has `at_most`
    fits to do.
    """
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
    """Return a study made otherwise than as `making`, with its record, or `None`."""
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
    )


def delete(
    door: Door, found: list[Standing], lean: Lean, set_name: str, *, waited: bool
) -> None:
    """Delete all of `found`, or nothing where any of it is not there to be replaced.

    That is one outside the folders of the passes and of the searches of the kind and
    the information set, or gone since it was found, where a person's answer was
    `waited` for.
    """
    roots = (paths.passes(lean, set_name), paths.searches(lean, set_name))
    every = {path: one.whole for one in found for path in one.paths}
    strays = [
        path
        for path in every
        if not any(map(path.is_relative_to, roots))
        or (waited and not door.exists(path))
    ]
    if strays:
        raise ValueError(
            f"{paths.relative(strays[0])} is no longer there, or is not in the folder "
            "of the passes or of the searches of the kind"
        )
    for path, whole in every.items():
        if whole:
            door.rmtree(path)
        else:
            door.unlink(path)


def continuable(
    passes: Mapping[Path, Held],
    lean: Lean,
    chosen: Collection[str],
    fingerprints: Mapping[str, str],
) -> tuple[Path | None, bool]:
    """Return the last of the `passes` if it can go on, and whether other code began it.

    `None` and false where there is none, where it has whole all the families `chosen`,
    or where it was begun otherwise than a pass can go on over.
    """
    if not passes:
        return None, False
    last, holds = list(passes.items())[-1]
    records = holds.records.values()
    if set(chosen) <= set(holds.complete) or _otherwise(records, lean, fingerprints):
        return None, False
    return last, _of_other_code(records, fingerprints)
