"""Tests for P-core CPU set discovery, process-tree affinity pinning, and POSIX fallback."""

from __future__ import annotations

import os
import struct
import sys
import unittest
from unittest.mock import patch

import p3da.runtime.cpu_affinity as aff


def _pack_cpu_set_record(
    *,
    cpu_id: int,
    logical_index: int,
    efficiency_class: int,
    group: int = 0,
    extra_bytes: int = 0,
) -> bytes:
    header = struct.Struct("<II")
    prefix = struct.Struct("<IIIH6BIQ")
    record_size = prefix.size + extra_bytes
    header_bytes = header.pack(record_size, 0)
    body = struct.pack(
        "<IH6BIQ",
        cpu_id,
        group,
        logical_index,
        logical_index,
        0,
        0,
        efficiency_class,
        0,
        0,
        0,
    )
    return header_bytes + body + (b"\x00" * extra_bytes)


class _FakeProcess:
    def __init__(
        self,
        pid: int,
        exe: str,
        cmdline: list[str],
        affinity: list[int],
        *,
        readback_override: list[int] | None = None,
        children: list[_FakeProcess] | None = None,
    ) -> None:
        self.pid = pid
        self._exe = exe
        self._cmdline = cmdline
        self._affinity = list(affinity)
        self._readback_override = readback_override
        self._children = children or []

    def exe(self) -> str:
        return self._exe

    def cmdline(self) -> list[str]:
        return list(self._cmdline)

    def cpu_affinity(self, cpus: list[int] | None = None) -> list[int]:
        if cpus is None:
            return list(self._affinity)
        self._affinity = list(cpus) if self._readback_override is None else list(self._readback_override)
        return []

    def children(self, recursive: bool = True) -> list[_FakeProcess]:
        return list(self._children)


class PCoreAffinityTests(unittest.TestCase):
    """Tests verifying binary CPU set parsing, class selection, and process-tree pinning."""

    def test_parse_cpu_sets_decodes_variable_length_records_and_rejects_truncation(self) -> None:
        buffer = _pack_cpu_set_record(cpu_id=256, logical_index=0, efficiency_class=1, extra_bytes=8)
        buffer += _pack_cpu_set_record(cpu_id=272, logical_index=16, efficiency_class=0, extra_bytes=0)

        decoded = aff.parse_cpu_sets(buffer)
        self.assertEqual(len(decoded), 2)
        self.assertEqual(decoded[0].logical_processor_index, 0)
        self.assertEqual(decoded[0].efficiency_class, 1)
        self.assertEqual(decoded[1].logical_processor_index, 16)
        self.assertEqual(decoded[1].efficiency_class, 0)

        with self.assertRaises(ValueError):
            aff.parse_cpu_sets(buffer[:-5])
        with self.assertRaises(ValueError):
            aff.parse_cpu_sets(struct.pack("<II", 4, 0))

    def test_discover_compute_cpus_selects_p_cores_and_supports_homogeneous_fallback(self) -> None:
        hybrid = tuple(
            aff.parse_cpu_sets(
                _pack_cpu_set_record(cpu_id=1, logical_index=0, efficiency_class=1)
                + _pack_cpu_set_record(cpu_id=2, logical_index=1, efficiency_class=1)
                + _pack_cpu_set_record(cpu_id=3, logical_index=2, efficiency_class=0)
            )
        )
        homogeneous = tuple(
            aff.parse_cpu_sets(
                _pack_cpu_set_record(cpu_id=1, logical_index=0, efficiency_class=0)
                + _pack_cpu_set_record(cpu_id=2, logical_index=1, efficiency_class=0)
            )
        )
        proc = _FakeProcess(100, sys.executable, ["python"], [0, 1, 2])

        with (
            patch("p3da.runtime.cpu_affinity.os.name", "nt"),
            patch("p3da.runtime.cpu_affinity.psutil.Process", return_value=proc),
            patch("p3da.runtime.cpu_affinity.enumerate_cpu_sets", return_value=hybrid),
        ):
            self.assertEqual(aff.performance_cpus(), (0, 1))
            self.assertEqual(aff.discover_compute_cpus(allow_single_class=False), (0, 1))

        proc_homo = _FakeProcess(101, sys.executable, ["python"], [0, 1])
        with (
            patch("p3da.runtime.cpu_affinity.os.name", "nt"),
            patch("p3da.runtime.cpu_affinity.psutil.Process", return_value=proc_homo),
            patch("p3da.runtime.cpu_affinity.enumerate_cpu_sets", return_value=homogeneous),
        ):
            self.assertEqual(aff.discover_compute_cpus(allow_single_class=True), (0, 1))
            with self.assertRaises(RuntimeError):
                aff.discover_compute_cpus(allow_single_class=False)

    def test_discover_compute_cpus_posix_branch(self) -> None:
        with (
            patch("p3da.runtime.cpu_affinity.os.name", "posix"),
            patch.object(os, "sched_getaffinity", create=True, return_value={2, 0, 1}),
            patch("p3da.runtime.cpu_affinity.psutil.Process"),
        ):
            self.assertEqual(aff.discover_compute_cpus(), (0, 1, 2))

    def test_pin_current_process_and_readback_mismatch(self) -> None:
        good_proc = _FakeProcess(200, sys.executable, ["python", "reproduce.py"], [0, 1, 2])
        with patch("p3da.runtime.cpu_affinity.psutil.Process", return_value=good_proc):
            rec = aff.pin_current_process(cpus=(0, 1))
        self.assertEqual(rec.status, "applied")
        self.assertEqual(rec.requested, (0, 1))
        self.assertEqual(rec.observed, (0, 1))

        bad_proc = _FakeProcess(
            201,
            sys.executable,
            ["python", "reproduce.py"],
            [0, 1, 2],
            readback_override=[0, 2],
        )
        with (
            patch("p3da.runtime.cpu_affinity.psutil.Process", return_value=bad_proc),
            self.assertRaisesRegex(RuntimeError, "CPU affinity readback mismatch"),
        ):
            aff.pin_current_process(cpus=(0, 1))

    def test_apply_to_tree_pins_python_children_and_skips_non_python(self) -> None:
        py_child = _FakeProcess(301, "/usr/bin/python3.12", ["python3.12", "-c", "work"], [0, 1, 2])
        non_py_child = _FakeProcess(302, "/bin/sh", ["sh", "-c", "echo"], [0, 1, 2])
        root_proc = _FakeProcess(
            300,
            "C:\\Python312\\python.exe",
            ["python.exe", "src/p3da/__main__.py"],
            [0, 1, 2],
            children=[py_child, non_py_child],
        )

        with (
            patch("p3da.runtime.cpu_affinity.performance_cpus", return_value=(0, 1)),
            patch("p3da.runtime.cpu_affinity.psutil.Process", return_value=root_proc),
        ):
            tree = aff.apply_to_tree(300, "src/p3da/__main__.py")

        self.assertEqual(tree.requested, (0, 1))
        statuses = {rec.pid: rec.status for rec in tree.processes}
        self.assertEqual(statuses, {300: "applied", 301: "applied", 302: "skipped_non_python"})


if __name__ == "__main__":
    unittest.main()
