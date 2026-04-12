"""Shared PyBoy helpers for save-state paths."""

from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAVE_STATES_DIR = _PROJECT_ROOT / "save_states"


def resolve_state_path(state_arg: str) -> Path:
    """Relative paths resolve under project ``save_states/``; absolute paths are unchanged."""
    p = Path(state_arg).expanduser()
    if p.is_absolute():
        return p.resolve()
    return (SAVE_STATES_DIR / p).resolve()


def load_state_from_path(pyboy, state_path: Path) -> None:
    with open(state_path, "rb") as f:
        pyboy.load_state(f)
