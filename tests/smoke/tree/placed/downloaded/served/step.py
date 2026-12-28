"""The act, whose service `service.py` is."""

from pathlib import Path


def step(state: Path) -> None:
    import os
    import shutil

    from tests.smoke import held

    held.downloaded(state, "gas_sched_11/2025").unlink()
    (state / "api-keys").write_text("ESIOS_KEY=a-key-of-the-smoke\n", encoding="utf-8")
    served = state / "served"
    served.mkdir()
    here = Path(__file__).parent
    shutil.copy(here / "service.py", served / "requests.py")
    shutil.copy(here.with_name("esios.py"), served / "esios.py")
    os.environ["PYTHONPATH"] += f"{os.pathsep}{served}"
