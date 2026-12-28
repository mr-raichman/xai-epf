"""The words typed at a terminal, and what a person does before answering there."""

from pathlib import Path


def step(state: Path) -> str:
    import shutil

    from tests.smoke import held, terminal

    return terminal.typed(
        "xai-epf pass --set WITH_PRICE --lean --family naive_previous_day",
        "y",
        meanwhile=lambda: shutil.rmtree(held.lean_pass(state)),
    )
