"""Resolve immutable task references without rewriting serialized tasks."""

import hashlib
import json
from pathlib import Path


def canonical_digest(path: Path) -> str:
    """Hash text with LF endings and frozen data as stored."""
    data = path.read_bytes()
    if path.suffix in {".py", ".md", ".txt", ".sh", ".toml", ".cff", ".cmd", ".bat"} or path.name in {
        "LICENSE",
        ".gitignore",
        ".gitattributes",
    }:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


class PathResolver:
    """Map logical snapshot keys and physical names to verified package files."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = (root or Path(__file__).parents[3]).resolve()
        registry = self._inside("data/path_registry.json")
        self.registry: dict[str, dict[str, str]] = json.loads(registry.read_bytes())
        self._entries = dict(self.registry)
        for key, entry in self.registry.items():
            if Path(key).anchor or ".." in Path(key).parts:
                raise ValueError(f"Invalid snapshot key: {key}")
            if not entry["path"].startswith("data/"):
                raise ValueError(f"Invalid data path: {entry['path']}")
            self._entries[entry["path"]] = entry
            if key.startswith("study/") and entry["path"].startswith("data/experiment_design/"):
                self._entries[f"data/{key}"] = entry

    def _inside(self, name: str | Path) -> Path:
        path = (self.root / name).resolve()
        if ".." in Path(name).parts or not path.is_relative_to(self.root):
            raise ValueError(f"Path outside repository: {name}")
        return path

    def portable_relpath(self, path: str | Path) -> str:
        """Return a repository-relative POSIX string."""
        return self._inside(path).relative_to(self.root).as_posix()

    def resolve(self, name: str | Path, *, verify: bool = True) -> Path:
        """Resolve a registered path and optionally verify its raw digest."""
        key = self.portable_relpath(name)
        entry = self._entries.get(key)
        if entry is None:
            raise FileNotFoundError(f"Unregistered input: {key}")
        path = self._inside(entry["path"])
        if verify and hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Input digest mismatch: {key}")
        return path

    logical_or_physical = resolve

    def task_manifest(self, batch: str) -> Path:
        """Locate the frozen tasks for one execution batch."""
        if batch not in {"base", "cbs", "diagonal", "deposit", "ira"}:
            raise ValueError(f"Unknown benchmark batch: {batch}")
        return self.resolve(f"study/{batch}.json")

    def experiment_protocol(self, batch: str) -> Path:
        """Locate the analysis protocol for a supplementary experiment."""
        keys = {"cbs": "comparison", "deposit": "deposit_plan", "ira": "ira_plan"}
        if batch not in keys:
            raise ValueError(f"No experiment protocol for batch: {batch}")
        return self.resolve(f"study/{keys[batch]}.json")

    def primary_holm_comparisons(self) -> Path:
        """Locate the 204 prespecified comparisons in the primary Holm family."""
        return self.resolve("study/family.json")

    def study_file(self, name: str) -> Path:
        """Resolve a v1 study filename for scripts written before the layout change."""
        return self.resolve(f"data/study/{name.removesuffix('.json')}.json")

    def certificate_path(self) -> Path:
        """Locate the numerical validation certificate."""
        return self.resolve("data/validation/numerical_error_certificate.json")

    def fingerprints_path(self) -> Path:
        """Locate the manuscript task fingerprints."""
        return self.resolve("data/fingerprints/historical_fingerprints.csv")
