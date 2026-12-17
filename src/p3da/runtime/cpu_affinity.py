"""Bind Python experiment worker trees to selected CPU cores."""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
from dataclasses import replace
import os
from pathlib import Path
from pathlib import PurePosixPath
from pathlib import PureWindowsPath
import re
from typing import Literal
import psutil
import struct




if os.name == "nt":
    from ctypes import wintypes


_ERROR_INSUFFICIENT_BUFFER = 122


_HEADER_STRUCT = struct.Struct("<II")


_CPU_SET_PREFIX = struct.Struct("<IIIH6BIQ")


@dataclass(frozen=True)
class CpuSetEntry:
    """Logical processor topology entry decoded from Windows CPU Sets."""

    id: int
    group: int
    logical_processor_index: int
    core_index: int
    last_level_cache_index: int
    numa_node_index: int
    efficiency_class: int
    all_flags: int
    reserved: int
    allocation_tag: int


@dataclass(frozen=True)
class AffinityRecord:
    """Recorded CPU affinity transition and exit state for one process."""

    pid: int
    command: tuple[str, ...]
    requested: tuple[int, ...]
    previous: tuple[int, ...] | None
    observed: tuple[int, ...] | None
    status: Literal["unsupported","applied", "exited", "skipped_non_python"]


@dataclass(frozen=True)
class TreeAffinityRecord:
    """Affinity records across a parent Python process and its descendants."""

    root_pid: int
    requested: tuple[int, ...]
    processes: tuple[AffinityRecord, ...]


def parse_cpu_sets(buffer: bytes) -> tuple[CpuSetEntry, ...]:
    """Decode SystemCpuSetInformation records using each entry's declared size."""

    result: list[CpuSetEntry] = []
    offset = 0
    while offset < len(buffer):
        if len(buffer) - offset < _HEADER_STRUCT.size:
            raise ValueError("Truncated CPU Set record header.")
        size, record_type = _HEADER_STRUCT.unpack_from(buffer, offset)
        if size < _HEADER_STRUCT.size or offset + size > len(buffer):
            raise ValueError("CPU Set record size exceeds buffer bounds.")
        if record_type == 0:
            if size < _CPU_SET_PREFIX.size:
                raise ValueError("Truncated fixed fields in CPU Set record.")
            values = _CPU_SET_PREFIX.unpack_from(buffer, offset)
            result.append(CpuSetEntry(*values[2:]))
        offset += size
    return tuple(result)


def enumerate_cpu_sets() -> tuple[CpuSetEntry, ...]:
    """Read Windows CPU Set topology without modifying process or thread state."""

    if os.name != "nt":
        raise RuntimeError("Windows CPU Set enumeration is only supported on Windows.")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    query = kernel32.GetSystemCpuSetInformation
    query.argtypes = [
        ctypes.c_void_p,
        wintypes.ULONG,
        ctypes.POINTER(wintypes.ULONG),
        wintypes.HANDLE,
        wintypes.ULONG,
    ]
    query.restype = wintypes.BOOL
    required = wintypes.ULONG()
    if not query(None, 0, ctypes.byref(required), None, 0):
        error = ctypes.get_last_error()
        if error != _ERROR_INSUFFICIENT_BUFFER:
            raise ctypes.WinError(error)
    if not required.value:
        raise RuntimeError("Windows returned an empty CPU Set topology.")
    buffer = ctypes.create_string_buffer(required.value)
    if not query(buffer, len(buffer), ctypes.byref(required), None, 0):
        raise ctypes.WinError(ctypes.get_last_error())
    return parse_cpu_sets(buffer.raw[:required.value])


def performance_cpus() -> tuple[int, ...]:
    """Return logical indices of the highest efficiency class in processor group 0."""

    cpu_sets = enumerate_cpu_sets()
    if {cpu.group for cpu in cpu_sets} != {0}:
        raise RuntimeError("All CPU Sets must belong to processor group 0.")
    classes = {cpu.efficiency_class for cpu in cpu_sets}
    if len(classes) < 2:
        raise RuntimeError("At least two efficiency classes are required to identify P-cores.")
    highest = max(classes)
    return tuple(sorted(
        cpu.logical_processor_index
        for cpu in cpu_sets
        if cpu.efficiency_class == highest
    ))


def discover_compute_cpus(
    *,
    prefer_performance_cores: bool = True,
    allow_single_class: bool = True,
) -> tuple[int, ...]:
    """Select eligible logical CPU indices across Windows and POSIX hosts."""

    proc = psutil.Process()
    if os.name == "nt":
        allowed = tuple(sorted(proc.cpu_affinity()))
        try:
            cpu_sets = enumerate_cpu_sets()
        except RuntimeError:
            if not allow_single_class or not allowed:
                raise
            return allowed
        groups = {cpu.group for cpu in cpu_sets}
        classes = {cpu.efficiency_class for cpu in cpu_sets}
        if groups == {0} and len(classes) >= 2 and prefer_performance_cores:
            highest = max(classes)
            perf = {
                cpu.logical_processor_index
                for cpu in cpu_sets
                if cpu.efficiency_class == highest
            }
            selected = tuple(sorted(set(allowed).intersection(perf)))
            if selected:
                return selected
        if len(classes) == 1 and not allow_single_class:
            raise RuntimeError(
                "No distinct performance core class found. Pass --single-class on homogeneous CPUs."
            )
        if not allowed:
            raise RuntimeError("No eligible logical CPUs in current process affinity mask.")
        return allowed

    if hasattr(os, "sched_getaffinity"):
        return tuple(sorted(os.sched_getaffinity(0)))
    try:
        allowed = tuple(sorted(proc.cpu_affinity()))
        if allowed:
            return allowed
    except (AttributeError, psutil.Error, NotImplementedError):
        pass
    count = os.cpu_count() or 1
    return tuple(range(count))


def _is_python(executable: str) -> bool:
    """Return True if the executable path refers to a Python interpreter binary."""

    if "\\" in executable or executable.lower().endswith(".exe"):
        name = PureWindowsPath(executable).name.lower()
    else:
        name = PurePosixPath(Path(executable).as_posix()).name.lower()
    return re.fullmatch(r"python(?:\d+(?:\.\d+)*)?w?(?:\.exe)?", name) is not None


def _pin_process(
    process: psutil.Process,
    cpus: tuple[int, ...],
    command: tuple[str, ...],
) -> AffinityRecord:
    """Apply CPU affinity to a process and read it back to confirm assignment."""

    if os.name != "nt" and not hasattr(process, "cpu_affinity"):
        return AffinityRecord(process.pid, command, cpus, None, None, "unsupported")
    previous: tuple[int, ...] | None = None
    observed: tuple[int, ...] | None = None
    try:
        previous = tuple(sorted(process.cpu_affinity()))
        process.cpu_affinity(list(cpus))
        observed = tuple(sorted(process.cpu_affinity()))
    except psutil.NoSuchProcess:
        return AffinityRecord(process.pid, command, cpus, previous, observed, "exited")
    if observed != cpus:
        raise RuntimeError(
            f"CPU affinity readback mismatch for PID {process.pid}: "
            f"requested {cpus}, observed {observed}."
        )
    return AffinityRecord(process.pid, command, cpus, previous, observed, "applied")


def pin_current_process(cpus: tuple[int, ...] | None = None) -> AffinityRecord:
    """Pin the current process to target CPUs so child processes inherit the mask."""

    process = psutil.Process()
    target = discover_compute_cpus() if cpus is None else tuple(sorted(cpus))
    if os.name != "nt" and not hasattr(process, "cpu_affinity"):
        return AffinityRecord(
            process.pid, tuple(process.cmdline()), target, None, None, "unsupported"
        )
    return _pin_process(process, target, tuple(process.cmdline()))


def pin_process_tree(root_pid: int, expected_command_fragment: str) -> TreeAffinityRecord:
    """Pin a verified Python process tree after confirming its executable and command line."""

    fragment = expected_command_fragment.replace("\\", "/").casefold().strip()
    if not fragment or "/" not in fragment:
        raise ValueError("Expected command fragment must include a directory separator.")
    cpus = performance_cpus() if os.name == "nt" else discover_compute_cpus()
    command: tuple[str, ...] = ()
    try:
        root = psutil.Process(root_pid)
        command = tuple(root.cmdline())
        if not _is_python(root.exe()):
            raise ValueError(f"Process {root_pid} executable is not Python.")
        if fragment not in " ".join(command).replace("\\", "/").casefold():
            raise ValueError(f"Process {root_pid} command line omits expected fragment.")
    except psutil.NoSuchProcess:
        record = AffinityRecord(root_pid, command, cpus, None, None, "exited")
        return TreeAffinityRecord(root_pid, cpus, (record,))
    records = [_pin_process(root, cpus, command)]
    if records[0].status == "exited":
        return TreeAffinityRecord(root_pid, cpus, tuple(records))
    try:
        children = root.children(recursive=True)
    except psutil.NoSuchProcess:
        records[0] = replace(records[0], status="exited")
        return TreeAffinityRecord(root_pid, cpus, tuple(records))
    for child in children:
        child_command: tuple[str, ...] = ()
        try:
            if not _is_python(child.exe()):
                records.append(AffinityRecord(
                    child.pid, (), cpus, None, None, "skipped_non_python"
                ))
                continue
            child_command = tuple(child.cmdline())
        except psutil.NoSuchProcess:
            records.append(AffinityRecord(
                child.pid, child_command, cpus, None, None, "exited"
            ))
            continue
        records.append(_pin_process(child, cpus, child_command))
    return TreeAffinityRecord(root_pid, cpus, tuple(records))



CpuSet = CpuSetEntry


apply_to_tree = pin_process_tree
