"""Memory budget for the optional HDD file-cache warm-up."""

import ctypes
import os
import re
import sys
from numbers import Integral
from pathlib import Path, PurePosixPath

_PROC = Path("/proc")


def _read(path):
    # A mount namespace may contain a very long list of mounts.
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
    if len(data) > 1024 * 1024:
        raise ValueError(f"oversized system file: {path}")
    return os.fsdecode(data).strip()


def _unescape_mount_path(path):
    return re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m[1], 8)), path)


def _cgroup_directories():
    member = None
    for line in _read(_PROC / "self" / "cgroup").splitlines():
        hierarchy, controllers, name = line.split(":", 2)
        if "memory" in controllers.split(","):
            raise ValueError("cgroup v1 memory limit is unknown")
        if hierarchy == "0" and not controllers:
            member = PurePosixPath(name)
    if member is None:
        return
    if not member.is_absolute() or ".." in member.parts:
        raise ValueError("cgroup is outside the visible namespace")

    found = False
    for line in _read(_PROC / "self" / "mountinfo").splitlines():
        before, _, after = line.partition(" - ")
        if not after.startswith("cgroup2 "):
            continue
        root, mountpoint = map(_unescape_mount_path, before.split()[3:5])
        mount = Path(mountpoint)
        # A bind mount may expose only a job subtree. In a private cgroup
        # namespace, /proc/self/cgroup may already be relative to that subtree.
        relative = member.relative_to(root if member.is_relative_to(root) else "/")
        group = mount.joinpath(*relative.parts)
        if not group.is_dir():
            continue
        found = True
        while True:
            yield group
            if group == mount:
                break
            group = group.parent
    if not found:
        raise ValueError("no visible mount for the process cgroup")


def _linux_memory_bounds():
    try:
        meminfo = _read(_PROC / "meminfo")
        match = re.search(r"^MemAvailable:\s+(\d+)\s+kB$", meminfo, re.M)
        host = int(match[1]) * 1024 if match else None
    except (OSError, ValueError):
        host = None
    yield host

    for group in _cgroup_directories():
        limits = []
        for name in ("memory.max", "memory.high"):
            try:
                value = _read(group / name)
            except FileNotFoundError:
                continue  # Root or a controller that is not enabled here.
            if value != "max":
                limits.append(int(value))
        if limits:
            used = int(_read(group / "memory.current"))
            if used < 0:
                raise ValueError("negative cgroup memory use")
            # Count existing page-cache charges as in use. Evicting them may
            # disrupt another workload in the same job or parent cgroup.
            yield max(0, min(limits) - used)


def _windows_available():
    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("ullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.dwLength = ctypes.sizeof(status)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        return status.ullAvailPhys
    return None


def warm_cache_budget_bytes(max_mib=None):
    """Allow up to half of available RAM, capped by an optional MiB setting.

    When memory detection is unavailable, only an explicit budget permits a scan.
    """
    cap = None
    if max_mib is not None:
        if isinstance(max_mib, bool) or not isinstance(max_mib, Integral) or max_mib < 0:
            raise ValueError("max_mib must be a nonnegative integer or None")
        cap = int(max_mib) * 1024**2
        if cap == 0:
            return 0

    budget = cap
    try:
        if sys.platform.startswith("linux"):
            bounds = _linux_memory_bounds()
        elif sys.platform == "win32":
            bounds = (_windows_available(),)
        else:
            return cap or 0
        for available in bounds:
            if available is None:
                if cap is None:
                    return 0
                continue
            half = available // 2
            budget = half if budget is None else min(budget, half)
    except (OSError, ValueError):
        if cap is None:
            return 0
    return budget or 0
