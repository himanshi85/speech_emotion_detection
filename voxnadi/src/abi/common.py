from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LABELS = ("neutral", "happy", "sad", "angry")


def root() -> Path:
    default=Path.cwd() if (Path.cwd()/'configs/research.json').exists() else Path(__file__).resolve().parents[2]
    return Path(os.environ.get("ABI_ROOT",default)).resolve()


def location(*parts: str) -> Path:
    return root().joinpath(*parts)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, suffix=".tmp") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        name = f.name
    os.replace(name, path)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def config() -> dict:
    return read_json(location("configs", "research.json"))


def write_csv(path: Path, records: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(records[0]) if records else [])
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def csv_safe(value: str) -> str:
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")) else value


def relative(path: Path) -> str:
    return path.resolve().relative_to(root()).as_posix()


def asset_path(value: str) -> Path:
    path = (root() / value).resolve()
    if not path.is_relative_to(root()):
        raise ValueError("Asset is outside the project")
    return path
