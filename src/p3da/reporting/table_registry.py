"""Map semantic report files to the printed manuscript."""
import json
from pathlib import Path
import shutil

LEGACY_NAMES = {
    "by_case.csv": "case_execution_counts.csv",
    "outcomes.csv": "scene_outcomes.csv",
    "timing.csv": "solver_timing.csv",
    "counts.csv": "setting_outcome_counts.csv",
    "accepted_paths.csv": "full_p3da_accepted_paths.csv",
    "table19.csv": "deadline_sensitivity_counts.csv",
    "paired_tests.csv": "preregistered_holm_tests.csv",
    "table27.csv": "risk_aware_baseline_counts.csv",
    "table27_counts_partial_tests.csv": "risk_aware_baseline_counts.partial.csv",
    "table20_buffers.csv": "diagonal_buffer_counts.csv",
    "partial_buffers.csv": "diagonal_buffer_counts.partial.csv"
}
TABLE_MAP = {
    "Table 19": LEGACY_NAMES["table19.csv"],
    "Table 20": LEGACY_NAMES["table20_buffers.csv"],
    "Table 27": LEGACY_NAMES["table27.csv"],
}


def write_table_map(directory: Path, legacy_table_names: bool = False) -> None:
    """Publish the table index and optional compatibility copies."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "manuscript_table_map.json").write_text(
        json.dumps(TABLE_MAP, indent=2) + "\n",
        encoding="utf-8",
    )
    if legacy_table_names:
        for old, new in LEGACY_NAMES.items():
            if (directory / new).is_file():
                shutil.copyfile(directory / new, directory / old)
