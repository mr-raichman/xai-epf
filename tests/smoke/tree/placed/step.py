"""The act, whose package `package.py` is."""

from pathlib import Path


def step(state: Path) -> None:
    import os
    import shutil
    import subprocess
    import sys

    package = state / "src" / "xai_epf"
    package.mkdir(parents=True)
    shutil.copy(Path(__file__).with_name("package.py"), package / "__init__.py")
    # What a pass is fingerprinted by, and nothing reads otherwise: a text of its own,
    # so that no answer moves with a library's version.
    (state / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    drawing = state / "matplotlib"
    drawing.mkdir()
    # With these two a figure drawn again of the same is the same file.
    (drawing / "matplotlibrc").write_text("svg.hashsalt: smoke\n", encoding="utf-8")
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    os.environ["MPLCONFIGDIR"] = str(drawing)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    # The list of the machine's fonts, kept there: made once, and by no command. It is
    # written in the order of a set, which the seed makes the same at each run.
    subprocess.run(
        [sys.executable, "-c", "import matplotlib.font_manager"],
        check=True,
        capture_output=True,
        env=os.environ | {"PYTHONHASHSEED": "0"},
    )
    os.environ["PYTHONPATH"] = str(package.parent)
