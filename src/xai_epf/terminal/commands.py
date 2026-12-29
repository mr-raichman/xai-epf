"""How a command is written where a person is told which to type."""

DATASET = "dataset"
DOWNLOAD = "--download"
CONTINUE = "--continue"


def typed(*names: str) -> str:
    return f"uv run xai-epf {' '.join(names)}"
