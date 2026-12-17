"""Verify tracked distribution files against the release manifest."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from p3da.runtime.paths import canonical_digest
from p3da.runtime.jsonio import read_object as read

def integrity(home: Path) -> str:
    """Verify SHA-256 checksums for all tracked repository artifacts in integrity.json."""

    manifest = home / "integrity.json"
    records = read(manifest)
    resolved_home = home.resolve()
    for rel, expected in records.items():
        file_path = (resolved_home / rel).resolve()
        if Path(rel).anchor or ".." in Path(rel).parts or not file_path.is_relative_to(resolved_home) or not file_path.is_file():
            raise ValueError(f"Tracked integrity file missing or outside root: {rel}")
        if canonical_digest(file_path) != expected:
            raise ValueError(f"Input integrity check failed: {rel}")
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


verify_integrity_manifest=integrity
