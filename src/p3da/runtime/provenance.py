"""Record host identity and snapshot verified distribution files."""

from __future__ import annotations
from datetime import datetime
from datetime import timezone
import json
from pathlib import Path
import platform
import shutil
import sys
import psutil
from p3da.runtime.resources import HEAVY_SUPPORT_MAX_ACTIVE
from p3da.runtime.resources import LARGE_SUPPORT_MAX_ACTIVE
from p3da.runtime.resources import resource_manifest
from p3da.runtime.paths import PathResolver


from p3da.runtime.jsonio import read_object
from p3da.runtime.jsonio import write_object


LARGE_SUPPORT_MEMORY_LIMIT_BYTES = 8 * 1024**3


LARGE_SUPPORT_STDDEV_THRESHOLD_M = 10.0


SOLVER_CLOCK_TRANSPORT = "multiprocessing_shared_double"


def snapshot_sources(output: Path, repository_root: Path) -> None:
    """Snapshot the verified distribution before a run."""
    from p3da.verification.integrity import integrity
    integrity(repository_root)
    destination = output / "source_snapshot"
    for rel in [*read_object(repository_root / "integrity.json"), "integrity.json"]:
        source = (repository_root / rel).resolve()
        if not source.is_relative_to(repository_root.resolve()):
            raise ValueError(rel)
        target = destination / source.relative_to(repository_root.resolve())
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)

def _cpu_brand() -> str:
    """Return a non-identifying processor brand string across OS platforms."""

    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                cpu_brand, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                return str(cpu_brand)
        except OSError:
            pass
    return platform.processor() or platform.machine() or "unknown"


def host_manifest(workers: int) -> dict[str, object]:
    """Capture host capability metadata without storing local directory paths."""

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "executable": Path(sys.executable).name,
        "platform": sys.platform,
        "cpu_brand": _cpu_brand(),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "memory_bytes": psutil.virtual_memory().total,
        "available_memory_at_start_bytes": psutil.virtual_memory().available,
        "workers": workers,
        "delta_fleet": 0.02,
        "step_duration_s": 2.0,
        "large_support_max_active": LARGE_SUPPORT_MAX_ACTIVE,
        "large_support_memory_limit_bytes": LARGE_SUPPORT_MEMORY_LIMIT_BYTES,
        "large_support_stddev_threshold_m": LARGE_SUPPORT_STDDEV_THRESHOLD_M,
        "heavy_support_max_active": HEAVY_SUPPORT_MAX_ACTIVE,
        "large_support_scope": (
            "At most 2 concurrent >=10 m tasks and 2 concurrent >10 m tasks; "
            "admission checks reserve 4 GiB above startup estimates (2 GiB / 8 GiB)."
        ),
        "memory_error_recovery": (
            "Drain active workers on MemoryError and retry the failed task once serially."
        ),
        "resource_policy": resource_manifest(),
        "maximum_low_level_expansions": 500000,
        "maximum_high_level_expansions": 20000,
        "numerical_certificate": "data/validation/numerical_error_certificate.json",
    }




HOST_IDENTITY_FIELDS = (
            "python",
            "executable",
            "platform",
            "cpu_brand",
            "logical_cpus",
            "physical_cpus",
            "memory_bytes",
            "workers",
            "resource_policy",
        )

hardware_manifest = host_manifest
