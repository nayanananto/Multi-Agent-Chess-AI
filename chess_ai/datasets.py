from __future__ import annotations
from pathlib import Path
from .schemas import DatasetPosition


def load_jsonl(path: str | Path) -> list[DatasetPosition]:
    return [
        DatasetPosition.model_validate_json(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
