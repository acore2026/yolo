# core/config/load.py
from __future__ import annotations

from pathlib import Path
from typing import Type, TypeVar, Any

import yaml
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


def load_yaml(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML must be a mapping/dict, got: {type(data)}")
    return data


def load_config(path: str, schema: Type[T]) -> T:
    """
    Load YAML and validate by Pydantic schema. Fail-fast with readable error.
    """
    data = load_yaml(path)
    try:
        return schema.model_validate(data)
    except ValidationError as e:
        # Make error message CI-friendly and readable
        msg = f"\nCONFIG VALIDATION FAILED: {path}\n{e}\n"
        raise SystemExit(msg)  # fail-fast
