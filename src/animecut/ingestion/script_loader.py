"""Script ingestion supporting TXT, Markdown, and structured screenplay formats with SHA-256 versioning."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

SUPPORTED_EXTENSIONS = {".txt", ".md", ".fountain", ".screenplay"}


def ingest_script(script_path: str | Path, dest_dir: Path) -> dict[str, Any]:
    src = Path(script_path)
    if not src.exists():
        raise FileNotFoundError(f"Script file not found: {src}")
    if src.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported script format '{src.suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")

    text = src.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise ValueError(f"Script file is empty: {src}")

    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    dest_dir.mkdir(parents=True, exist_ok=True)
    stored_path = dest_dir / f"script_{sha[:12]}{src.suffix.lower()}"
    stored_path.write_text(text, encoding="utf-8")

    return {
        "original_name": src.name,
        "stored_path": str(stored_path),
        "sha256": sha,
        "format": src.suffix.lower().lstrip("."),
        "char_count": len(text),
        "word_count": len(text.split()),
        "text": text,
    }
