"""How a command is written where a person is told which to type."""

DATASET = "dataset"
DOWNLOAD = "--download"


def typed(*names: str) -> str:
    """Return the whole line a person types to give a command."""
    return f"uv run xai-epf {' '.join(names)}"
