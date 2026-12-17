"""Backward-compatible command-line entry point for P3DA*."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from p3da.cli.main import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
