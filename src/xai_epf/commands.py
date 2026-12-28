"""The names the project's commands are typed by."""

DOWNLOAD = "download"
DATASET = "dataset"
RUN = "run"
FIGURES = "figures"
START = "start"


def typed(name: str) -> str:
    """Return the whole line a person types to give a command."""
    return f"uv run xai-epf {name}"
