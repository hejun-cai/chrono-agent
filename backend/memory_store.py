"""Read and append user habit memory stored as Markdown."""

from __future__ import annotations

from pathlib import Path

_BACKEND_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _BACKEND_DIR.parent
DEFAULT_PATH = _REPO_ROOT / "memory" / "user_habits.md"


def read_memory(path: Path | str | None = None) -> str:
    target = Path(path) if path is not None else DEFAULT_PATH
    return target.read_text(encoding="utf-8")


def append_memory(path: Path | str, text: str) -> None:
    target = Path(path)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(text)