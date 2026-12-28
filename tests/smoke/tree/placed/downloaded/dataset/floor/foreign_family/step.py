"""The act."""

from pathlib import Path


def step(state: Path) -> None:
    import shutil

    from tests.smoke import held

    floor = held.lean_pass(state) / "floor"
    ridge = floor.with_name("ridge")
    shutil.copytree(floor, ridge)
    for name in ("dependence", "notes"):
        (ridge / f"{name}.svg").write_text("<svg/>\n", encoding="utf-8")
