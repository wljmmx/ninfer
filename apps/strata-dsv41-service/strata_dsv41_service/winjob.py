"""Windows Job Object helper: kill the engine if the service process dies.

The engine is spawned in its own console process group (so Ctrl+Break reaches
the supervisor instead of killing the engine directly).  A Job Object with
``JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`` covers the harder case: if the service
is killed, crashes, or is terminated by the OS, the last job handle closes and
Windows terminates the engine too.  No-op on non-Windows platforms.
"""

from __future__ import annotations

import ctypes
import logging
import sys

LOGGER = logging.getLogger(__name__)


def _unavailable(_reason: str = ""):
    return None


if sys.platform == "win32":
    from ctypes import wintypes

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

    class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", wintypes.LARGE_INTEGER),
            ("PerJobUserTimeLimit", wintypes.LARGE_INTEGER),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _IO_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("ReadOperationCount", ctypes.c_ulonglong),
            ("WriteOperationCount", ctypes.c_ulonglong),
            ("OtherOperationCount", ctypes.c_ulonglong),
            ("ReadTransferCount", ctypes.c_ulonglong),
            ("WriteTransferCount", ctypes.c_ulonglong),
            ("OtherTransferCount", ctypes.c_ulonglong),
        ]

    class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
            ("IoInfo", _IO_COUNTERS),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    _JobObjectExtendedLimitInformation = 9
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
    ]
    _kernel32.SetInformationJobObject.restype = wintypes.BOOL
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _kernel32.CloseHandle.restype = wintypes.BOOL

    def create_job():
        """Create a kill-on-close job, or return None if the OS refuses."""
        handle = _kernel32.CreateJobObjectW(None, None)
        if not handle:
            LOGGER.debug("CreateJobObjectW failed: %s", ctypes.get_last_error())
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = _JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not _kernel32.SetInformationJobObject(
            handle, _JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info)
        ):
            LOGGER.debug("SetInformationJobObject failed: %s", ctypes.get_last_error())
            _kernel32.CloseHandle(handle)
            return None
        return handle

    def assign_process(job, process_handle) -> bool:
        if not job or not process_handle:
            return False
        ok = bool(_kernel32.AssignProcessToJobObject(job, int(process_handle)))
        if not ok:
            LOGGER.debug("AssignProcessToJobObject failed: %s", ctypes.get_last_error())
        return ok

    def close_job(job) -> None:
        if job:
            try:
                _kernel32.CloseHandle(job)
            except Exception:  # noqa: BLE001
                pass

else:  # pragma: no cover - non-Windows
    def create_job():
        return None

    def assign_process(job, process_handle) -> bool:
        return False

    def close_job(job) -> None:
        return None
