"""Cross-platform worker resource limits, headroom checks, and thread pinning."""

from __future__ import annotations
import ctypes
from dataclasses import dataclass
import math
import os
from types import TracebackType
from typing import ClassVar
import psutil




if os.name == "nt":
    from ctypes import wintypes


GIB = 1024**3


MAX_WORKERS = max(1, os.cpu_count() or 1)
from p3da.runtime.cpu_affinity import discover_compute_cpus
DEFAULT_WORKERS = max(1, min(len(discover_compute_cpus()), MAX_WORKERS))


LIGHT_PROCESS_MEMORY_BYTES = 2 * GIB


MEDIUM_SUPPORT_ADMISSION_BYTES = 6 * GIB


HETEROGENEOUS_SUPPORT_ADMISSION_BYTES = 21 * GIB


HEAVY_SUPPORT_ADMISSION_BYTES = 37 * GIB


ADMISSION_RESERVE_BYTES = 4 * GIB


LARGE_SUPPORT_MAX_ACTIVE = 2


HEAVY_SUPPORT_MAX_ACTIVE = 2


POLICY_VERSION = "job-live-headroom-pair-v1"


EXTERNAL_TIMEOUT_GRACE_S = 900.0


MUTEX_NAME = r"Local\P3DA_ResourceGuard"


THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100


JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200


JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000


JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1


JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4


JOB_OBJECT_EXTENDED_LIMIT_INFORMATION = 9


JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION = 15


PROCESS_ACCESS = 0x0001 | 0x0100 | 0x0200


BELOW_NORMAL_PRIORITY_CLASS = 0x00004000


WAIT_OBJECT_0 = 0x00000000


WAIT_ABANDONED = 0x00000080


WAIT_TIMEOUT = 0x00000102


class ResourceLimitError(RuntimeError):
    """Raised when host resource constraints or OS limit objects fail."""


@dataclass(frozen=True)
class ResourcePolicy:
    """Memory admission estimates, optional OS limits, and host headroom reserves."""

    process_memory_bytes: int = 8 * GIB
    job_memory_bytes: int = 32 * GIB
    reserve_physical_bytes: int = 8 * GIB
    reserve_commit_bytes: int = 8 * GIB
    cpu_rate_percent: int | None = None
    numerical_threads: int = 1
    enforce_memory_limits: bool = False
    enforce_host_reserve: bool = False
    cpu_dispatch_target_percent: float = 85.0
    dispatch_interval_s: float = 1.0

    def __post_init__(self) -> None:
        if not 0 < self.process_memory_bytes <= self.job_memory_bytes:
            raise ValueError("process_memory_bytes must be positive and within job_memory_bytes.")
        if self.reserve_physical_bytes <= 0 or self.reserve_commit_bytes <= 0:
            raise ValueError("reserve_physical_bytes and reserve_commit_bytes must be positive.")
        if self.cpu_rate_percent is not None and not 1 <= self.cpu_rate_percent <= 100:
            raise ValueError("cpu_rate_percent must lie in [1, 100].")
        if self.numerical_threads != 1:
            raise ValueError("numerical_threads must be 1 for deterministic single-thread BLAS.")
        if (
            not math.isfinite(self.cpu_dispatch_target_percent)
            or not 0.0 < self.cpu_dispatch_target_percent <= 100.0
        ):
            raise ValueError("cpu_dispatch_target_percent must lie in (0, 100].")
        if not math.isfinite(self.dispatch_interval_s) or self.dispatch_interval_s <= 0.0:
            raise ValueError("dispatch_interval_s must be finite and positive.")


    def to_manifest(self) -> dict[str, int | float | str | bool | None]:
        """Return the v1 resource record stored in run manifests."""
        return resource_manifest(self)


DEFAULT_POLICY = ResourcePolicy()


def validate_worker_count(workers: int) -> None:
    """Validate that worker concurrency is an integer within the logical CPU count."""

    if isinstance(workers, bool) or not isinstance(workers, int) or not 1 <= workers <= MAX_WORKERS:
        raise ResourceLimitError(f"Expected integer workers in 1..{MAX_WORKERS}.")


def pin_numeric_threads() -> None:
    """Pin BLAS and OpenMP library thread counts to 1 for the current process tree."""

    for variable in THREAD_VARIABLES:
        os.environ[variable] = str(DEFAULT_POLICY.numerical_threads)


def resource_manifest(
    policy: ResourcePolicy = DEFAULT_POLICY,
) -> dict[str, int | float | str | bool | None]:
    """Serialize active resource-admission settings for the run manifest."""

    return {
        "policy_version": POLICY_VERSION,
        "external_timeout_grace_s": EXTERNAL_TIMEOUT_GRACE_S,
        "max_workers": MAX_WORKERS,
        "enforce_memory_limits": policy.enforce_memory_limits,
        "host_memory_guard_enabled": policy.enforce_host_reserve,
        "memory_error_recovery": "drain_active_then_retry_once_serially",
        "solver_clock_transport": "multiprocessing_shared_double",
        "cpu_affinity_policy": "performance_core_only",
        "cpu_dispatch_scope": "allowed_cpu_affinity",
        "result_commit_protocol": "immutable_worker_attempt_then_parent_publish",
        "process_memory_bytes": policy.process_memory_bytes if policy.enforce_memory_limits else None,
        "light_process_memory_bytes": (
            LIGHT_PROCESS_MEMORY_BYTES if policy.enforce_memory_limits else None
        ),
        "job_memory_bytes": policy.job_memory_bytes if policy.enforce_memory_limits else None,
        "planning_reservation_bytes": policy.process_memory_bytes,
        "light_planning_reservation_bytes": LIGHT_PROCESS_MEMORY_BYTES,
        "planning_batch_reservation_bytes": (
            policy.job_memory_bytes if policy.enforce_memory_limits else None
        ),
        "soft_memory_admission_enabled": True,
        "admission_reserve_bytes": ADMISSION_RESERVE_BYTES,
        "medium_support_admission_bytes": MEDIUM_SUPPORT_ADMISSION_BYTES,
        "heterogeneous_support_admission_bytes": HETEROGENEOUS_SUPPORT_ADMISSION_BYTES,
        "heavy_support_admission_bytes": HEAVY_SUPPORT_ADMISSION_BYTES,
        "large_support_max_active": LARGE_SUPPORT_MAX_ACTIVE,
        "heavy_support_max_active": HEAVY_SUPPORT_MAX_ACTIVE,
        "memory_admission_basis": (
            "hard_task_limits_and_reserved_growth"
            if policy.enforce_memory_limits
            else "live_host_headroom_minus_new_task_startup_estimate"
            if policy.enforce_host_reserve
            else "live_host_headroom_minus_new_task_startup_estimate_without_active_peak_predebit"
        ),
        "reserve_physical_bytes": (
            policy.reserve_physical_bytes
            if policy.enforce_host_reserve or policy.enforce_memory_limits
            else 0
        ),
        "reserve_commit_bytes": (
            policy.reserve_commit_bytes
            if policy.enforce_host_reserve or policy.enforce_memory_limits
            else 0
        ),
        "configured_reserve_physical_bytes": policy.reserve_physical_bytes,
        "configured_reserve_commit_bytes": policy.reserve_commit_bytes,
        "cpu_rate_percent": policy.cpu_rate_percent,
        "cpu_dispatch_target_percent": policy.cpu_dispatch_target_percent,
        "dispatch_interval_s": policy.dispatch_interval_s,
        "numerical_threads": policy.numerical_threads,
        "memory_measure": "committed_virtual_memory",
        "worker_priority": "BELOW_NORMAL_PRIORITY_CLASS" if os.name == "nt" else "normal",
        "batch_mutex": MUTEX_NAME if os.name == "nt" else "file_lock",
    }


if os.name == "nt":

    class _MemoryStatusEx(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, type[object]]]] = [
            ("dwLength", wintypes.DWORD),
            ("dwMemoryLoad", wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    class _BasicLimitInformation(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, type[object]]]] = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IoCounters(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, type[object]]]] = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _ExtendedLimitInformation(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, type[object]]]] = [
            ("BasicLimitInformation", _BasicLimitInformation),
            ("IoInfo", _IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _CpuRateInformation(ctypes.Structure):
        _fields_: ClassVar[list[tuple[str, type[object]]]] = [
            ("ControlFlags", wintypes.DWORD),
            ("CpuRate", wintypes.DWORD),
        ]


def _kernel32() -> ctypes.WinDLL:
    """Load kernel32 with explicit 64-bit handle signatures on Windows."""

    if os.name != "nt":
        raise ResourceLimitError("kernel32 Job Objects are only available on Windows.")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    kernel.CreateJobObjectW.restype = wintypes.HANDLE
    kernel.SetInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel.SetInformationJobObject.restype = wintypes.BOOL
    kernel.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    kernel.QueryInformationJobObject.restype = wintypes.BOOL
    kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel.AssignProcessToJobObject.restype = wintypes.BOOL
    kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.SetPriorityClass.restype = wintypes.BOOL
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    kernel.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MemoryStatusEx)]
    kernel.GlobalMemoryStatusEx.restype = wintypes.BOOL
    kernel.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    kernel.ReleaseMutex.restype = wintypes.BOOL
    return kernel


def _windows_error(operation: str) -> ResourceLimitError:
    """Format a descriptive Win32 failure message including the error code."""

    code = ctypes.get_last_error()
    return ResourceLimitError(f"{operation} failed (Win32 error {code}): {ctypes.FormatError(code).strip()}")


def _available_commit_memory_bytes() -> int:
    """Query available commit headroom (pagefile on Windows, VM + swap on POSIX)."""

    if os.name == "nt":
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        if not _kernel32().GlobalMemoryStatusEx(ctypes.byref(status)):
            raise _windows_error("GlobalMemoryStatusEx")
        return int(status.ullAvailPageFile)
    return int(psutil.virtual_memory().available) + int(psutil.swap_memory().free)


from typing import TypedDict

class HostHeadroom(TypedDict):
    available_physical_bytes: int
    available_commit_bytes: int


def check_host_headroom(policy: ResourcePolicy = DEFAULT_POLICY) -> HostHeadroom:
    """Return available physical and commit headroom; enforce reserves if requested."""

    available_physical = int(psutil.virtual_memory().available)
    available_commit = _available_commit_memory_bytes()
    if policy.enforce_host_reserve and available_physical < policy.reserve_physical_bytes:
        raise ResourceLimitError(
            f"Available physical memory ({available_physical / GIB:.2f} GiB) is below "
            f"reserved threshold ({policy.reserve_physical_bytes / GIB:.0f} GiB)."
        )
    if policy.enforce_host_reserve and available_commit < policy.reserve_commit_bytes:
        raise ResourceLimitError(
            f"Available commit memory ({available_commit / GIB:.2f} GiB) is below "
            f"reserved threshold ({policy.reserve_commit_bytes / GIB:.0f} GiB)."
        )
    return {
        "available_physical_bytes": available_physical,
        "available_commit_bytes": available_commit,
    }


def can_admit_worker(
    headroom: dict[str, int],
    active_memory: list[tuple[int, int, int]],
    policy: ResourcePolicy = DEFAULT_POLICY,
    requested_memory_bytes: int | None = None,
) -> bool:
    """Decide whether a new worker fits within active and reserved memory limits."""

    worker_budget = (
        policy.process_memory_bytes
        if requested_memory_bytes is None
        else requested_memory_bytes
    )
    if not 0 < worker_budget <= policy.process_memory_bytes:
        return False
    if not policy.enforce_memory_limits:
        if not policy.enforce_host_reserve:
            return True
        return (
            headroom["available_physical_bytes"] - worker_budget >= policy.reserve_physical_bytes
            and headroom["available_commit_bytes"] - worker_budget >= policy.reserve_commit_bytes
        )
    if sum(limit for _, _, limit in active_memory) + worker_budget > policy.job_memory_bytes:
        return False
    remaining_physical_growth = sum(max(0, limit - rss) for rss, _, limit in active_memory)
    remaining_commit_growth = sum(
        max(0, limit - private_commit) for _, private_commit, limit in active_memory
    )
    return (
        headroom["available_physical_bytes"] - remaining_physical_growth - worker_budget
        >= policy.reserve_physical_bytes
        and headroom["available_commit_bytes"] - remaining_commit_growth - worker_budget
        >= policy.reserve_commit_bytes
    )


def planning_admission(
    headroom: dict[str, int],
    active_memory: list[tuple[int, int, int]],
    requested_memory_bytes: int,
) -> bool:
    """Check whether live host headroom minus new-worker startup estimate leaves 4 GiB free."""

    del active_memory
    return (
        headroom["available_physical_bytes"] - requested_memory_bytes >= ADMISSION_RESERVE_BYTES
        and headroom["available_commit_bytes"] - requested_memory_bytes >= ADMISSION_RESERVE_BYTES
    )


class ProcessSupervisor:
    """Cross-platform worker supervision handle (Job Object on Windows, no-op on POSIX)."""

    _kernel: ctypes.WinDLL | None
    _handle: int | None
    _mutex_handle: int | None
    _mutex_owned: bool
    _inner_handles: dict[int, int]
    _assigned_limits: dict[int, int]
    policy: ResourcePolicy

    def __init__(self, policy: ResourcePolicy = DEFAULT_POLICY) -> None:
        self.policy = policy
        self._kernel = None
        self._handle = None
        self._mutex_handle = None
        self._mutex_owned = False
        self._inner_handles = {}
        self._assigned_limits = {}
        if os.name != "nt":
            return
        self._kernel = _kernel32()
        try:
            self._acquire_mutex()
            handle = self._kernel.CreateJobObjectW(None, None)
            if not handle:
                raise _windows_error("CreateJobObjectW")
            self._handle = int(handle)
            self._configure_limits()
        except ResourceLimitError:
            self.close()
            raise

    def _acquire_mutex(self) -> None:
        assert self._kernel is not None
        handle = self._kernel.CreateMutexW(None, False, MUTEX_NAME)
        if not handle:
            raise _windows_error("CreateMutexW")
        self._mutex_handle = int(handle)
        result = int(self._kernel.WaitForSingleObject(self._mutex_handle, 0))
        if result in (WAIT_OBJECT_0, WAIT_ABANDONED):
            self._mutex_owned = True
        elif result == WAIT_TIMEOUT:
            raise ResourceLimitError("Another guarded experiment batch is already running.")
        else:
            raise _windows_error("WaitForSingleObject")

    def _configure_limits(self) -> None:
        assert self._kernel is not None
        limits = _ExtendedLimitInformation()
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if self.policy.enforce_memory_limits:
            limits.BasicLimitInformation.LimitFlags |= (
                JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY
            )
            limits.ProcessMemoryLimit = self.policy.process_memory_bytes
            limits.JobMemoryLimit = self.policy.job_memory_bytes
        if not self._kernel.SetInformationJobObject(
            self._handle,
            JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
            ctypes.byref(limits),
            ctypes.sizeof(limits),
        ):
            raise _windows_error("SetInformationJobObject (extended)")
        if self.policy.cpu_rate_percent is not None:
            cpu = _CpuRateInformation()
            cpu.ControlFlags = (
                JOB_OBJECT_CPU_RATE_CONTROL_ENABLE | JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
            )
            cpu.CpuRate = self.policy.cpu_rate_percent * 100
            if not self._kernel.SetInformationJobObject(
                self._handle,
                JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION,
                ctypes.byref(cpu),
                ctypes.sizeof(cpu),
            ):
                raise _windows_error("SetInformationJobObject (cpu rate)")

    def _create_process_job(self, process_handle: int, memory_bytes: int) -> int:
        assert self._kernel is not None
        handle = self._kernel.CreateJobObjectW(None, None)
        if not handle:
            raise _windows_error("CreateJobObjectW (nested)")
        inner_handle = int(handle)
        installed = False
        try:
            limits = _ExtendedLimitInformation()
            limits.BasicLimitInformation.LimitFlags = (
                JOB_OBJECT_LIMIT_PROCESS_MEMORY
                | JOB_OBJECT_LIMIT_JOB_MEMORY
                | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            )
            limits.ProcessMemoryLimit = memory_bytes
            limits.JobMemoryLimit = memory_bytes
            if not self._kernel.SetInformationJobObject(
                inner_handle,
                JOB_OBJECT_EXTENDED_LIMIT_INFORMATION,
                ctypes.byref(limits),
                ctypes.sizeof(limits),
            ):
                raise _windows_error("SetInformationJobObject (nested)")
            if not self._kernel.AssignProcessToJobObject(inner_handle, process_handle):
                raise _windows_error("AssignProcessToJobObject (nested)")
            installed = True
            return inner_handle
        finally:
            if not installed and not self._kernel.CloseHandle(inner_handle):
                raise _windows_error("CloseHandle (failed nested job)")

    def assign(self, pid: int, process_memory_bytes: int | None = None) -> None:
        """Assign a worker PID to the resource job (tracked only on Windows)."""

        memory_bytes = (
            self.policy.process_memory_bytes
            if process_memory_bytes is None
            else process_memory_bytes
        )
        if (
            isinstance(memory_bytes, bool)
            or not isinstance(memory_bytes, int)
            or not 0 < memory_bytes <= self.policy.process_memory_bytes
        ):
            raise ResourceLimitError(
                "process_memory_bytes must be a positive integer within the default budget."
            )
        if os.name != "nt":
            self._assigned_limits[pid] = memory_bytes if self.policy.enforce_memory_limits else 0
            return
        if self._handle is None:
            raise ResourceLimitError("Resource job has been closed.")
        assert self._kernel is not None
        process_handle = self._kernel.OpenProcess(PROCESS_ACCESS, False, pid)
        if not process_handle:
            raise _windows_error(f"OpenProcess({pid})")
        try:
            if not self._kernel.AssignProcessToJobObject(self._handle, process_handle):
                raise _windows_error(f"AssignProcessToJobObject({pid})")
            if not self._kernel.SetPriorityClass(process_handle, BELOW_NORMAL_PRIORITY_CLASS):
                raise _windows_error(f"SetPriorityClass({pid})")
            if self.policy.enforce_memory_limits and memory_bytes < self.policy.process_memory_bytes:
                inner_handle = self._create_process_job(int(process_handle), memory_bytes)
                previous_handle = self._inner_handles.get(pid)
                self._inner_handles[pid] = inner_handle
                if previous_handle is not None and not self._kernel.CloseHandle(previous_handle):
                    raise _windows_error(f"CloseHandle (stale job for PID {pid})")
            self._assigned_limits[pid] = memory_bytes if self.policy.enforce_memory_limits else 0
        finally:
            if not self._kernel.CloseHandle(process_handle):
                raise _windows_error(f"CloseHandle (process {pid})")

    def query_limits(self) -> dict[str, int]:
        """Query kernel-enforced limits for the top-level job object."""

        if os.name != "nt":
            return {
                "limit_flags": 0,
                "process_memory_bytes": self.policy.process_memory_bytes if self.policy.enforce_memory_limits else 0,
                "job_memory_bytes": self.policy.job_memory_bytes if self.policy.enforce_memory_limits else 0,
                "cpu_control_flags": 0,
                "cpu_rate_percent": self.policy.cpu_rate_percent or 0,
            }
        if self._handle is None:
            raise ResourceLimitError("Resource job has been closed.")
        return self._query_handle_limits(self._handle)

    def query_process_limits(self, pid: int) -> dict[str, int]:
        """Query effective limits enforced on a specific assigned worker PID."""

        if os.name != "nt":
            if pid not in self._assigned_limits:
                raise ResourceLimitError(f"Worker PID {pid} is not assigned.")
            return {
                "limit_flags": 0,
                "process_memory_bytes": self._assigned_limits[pid],
                "job_memory_bytes": self._assigned_limits[pid],
                "cpu_control_flags": 0,
                "cpu_rate_percent": 0,
            }
        if self._handle is None:
            raise ResourceLimitError("Resource job has been closed.")
        if pid not in self._assigned_limits:
            raise ResourceLimitError(f"Worker PID {pid} is not assigned to this job.")
        return self._query_handle_limits(self._inner_handles.get(pid, self._handle))

    def release(self, pid: int) -> None:
        """Release nested job handles after a worker process exits."""

        handle = self._inner_handles.get(pid)
        if handle is not None:
            assert self._kernel is not None
            if not self._kernel.CloseHandle(handle):
                raise _windows_error(f"CloseHandle (task job for PID {pid})")
            del self._inner_handles[pid]
        self._assigned_limits.pop(pid, None)

    def _query_handle_limits(self, handle: int) -> dict[str, int]:
        assert self._kernel is not None
        limits = _ExtendedLimitInformation()
        cpu = _CpuRateInformation()
        for information_class, information in (
            (JOB_OBJECT_EXTENDED_LIMIT_INFORMATION, limits),
            (JOB_OBJECT_CPU_RATE_CONTROL_INFORMATION, cpu),
        ):
            if not self._kernel.QueryInformationJobObject(
                handle,
                information_class,
                ctypes.byref(information),
                ctypes.sizeof(information),
                None,
            ):
                raise _windows_error("QueryInformationJobObject")
        return {
            "limit_flags": int(limits.BasicLimitInformation.LimitFlags),
            "process_memory_bytes": int(limits.ProcessMemoryLimit),
            "job_memory_bytes": int(limits.JobMemoryLimit),
            "cpu_control_flags": int(cpu.ControlFlags),
            "cpu_rate_percent": int(cpu.CpuRate) // 100,
        }

    def close(self) -> None:
        """Close owned job handles and release the batch mutex."""

        errors: list[ResourceLimitError] = []
        if os.name != "nt" or self._kernel is None:
            self._assigned_limits.clear()
            return
        if self._handle is not None:
            if not self._kernel.CloseHandle(self._handle):
                errors.append(_windows_error("CloseHandle (root job)"))
            self._handle = None
        for pid, handle in tuple(self._inner_handles.items()):
            if not self._kernel.CloseHandle(handle):
                errors.append(_windows_error(f"CloseHandle (inner job for PID {pid})"))
            del self._inner_handles[pid]
        self._assigned_limits.clear()
        if self._mutex_owned:
            if not self._kernel.ReleaseMutex(self._mutex_handle):
                errors.append(_windows_error("ReleaseMutex"))
            self._mutex_owned = False
        if self._mutex_handle is not None:
            if not self._kernel.CloseHandle(self._mutex_handle):
                errors.append(_windows_error("CloseHandle (mutex)"))
            self._mutex_handle = None

        if errors:
            raise errors[0]

    def __enter__(self) -> ProcessSupervisor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()



WindowsResourceJob = ProcessSupervisor


validate_workers = validate_worker_count


configure_thread_environment = pin_numeric_threads
