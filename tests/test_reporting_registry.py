"""Verify manuscript exports and cleanup across report reruns."""

import json
from pathlib import Path

from p3da.reporting.manuscript_tables import _clear_stale_reports
from p3da.reporting.table_registry import TABLE_MAP, write_table_map


def test_table_aliases_are_optional_and_stale_buffers_are_removed(tmp_path: Path) -> None:
    for name in TABLE_MAP.values():
        (tmp_path / name).write_text("header")
    write_table_map(tmp_path)
    assert json.loads((tmp_path / "manuscript_table_map.json").read_bytes()) == TABLE_MAP
    assert not (tmp_path / "table20_buffers.csv").exists()
    write_table_map(tmp_path, legacy_table_names=True)
    assert (tmp_path / "table20_buffers.csv").read_text() == "header"
    (tmp_path / "buffer_pairs.csv").touch()
    (tmp_path / "unrelated.csv").touch()
    _clear_stale_reports(tmp_path)
    assert [path.name for path in tmp_path.iterdir()] == ["unrelated.csv"]
