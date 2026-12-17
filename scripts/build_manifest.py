"""Build the distribution integrity manifest."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
import runpy

canonical_digest = runpy.run_path(str(ROOT / "src/p3da/runtime/paths.py"))["canonical_digest"]


def main() -> None:
    """Collect packaged sources, metadata and frozen data in stable order."""
    files = list(ROOT.iterdir())
    for directory in ("src", "scripts", "data", "docs", "configs", "tests", "verification", "LICENSES"):
        files.extend((ROOT / directory).rglob("*"))
    records = {
        path.relative_to(ROOT).as_posix(): canonical_digest(path)
        for path in files
        if path.is_file() and path != ROOT / "integrity.json"
        and path.suffix not in {".pyc", ".pyo"}
        and not any(part.endswith(("_cache", ".egg-info")) or part == "__pycache__"
                    for part in path.relative_to(ROOT).parts)
    }
    sources = {path.relative_to(ROOT).as_posix() for path in (ROOT / "src/p3da").rglob("*.py")}
    sources.add("src/p3da/py.typed")
    if missing := sources.difference(records):
        raise RuntimeError(f"Missing package files: {sorted(missing)}")
    content = json.dumps(records, indent=2, sort_keys=True) + "\n"
    (ROOT / "integrity.json").write_bytes(content.encode())
    print(f"Tracked {len(records)} files.")


if __name__ == "__main__":
    main()
