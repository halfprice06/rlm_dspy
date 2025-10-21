"""Helpers for loading opinion source material for PDF reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence


def _dataset_root() -> Path:
    current = Path(__file__).resolve().parent
    package_path = current / "opinions"
    if package_path.exists():
        return package_path

    project_root = current.parents[1]
    legacy_path = project_root / "tests" / "supreme_court_24_opinions"
    if legacy_path.exists():
        return legacy_path

    raise FileNotFoundError("Could not locate supreme_court_24_opinions dataset")


def load_opinion_collection() -> Sequence[tuple[str, str]]:
    """Return (filename, contents) tuples for the Supreme Court opinion corpus."""

    opinions_dir = _dataset_root()
    opinions: list[tuple[str, str]] = []

    for md_path in sorted(opinions_dir.glob("*.md")):
        opinions.append((md_path.name, md_path.read_text(encoding="utf-8")))

    return opinions

