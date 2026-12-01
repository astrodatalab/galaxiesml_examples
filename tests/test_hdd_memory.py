import sys
from unittest.mock import Mock

import pytest

from redshift_estimation import hdd_memory

MIB = 1024**2


def test_unknown_platform_requires_an_explicit_budget(monkeypatch):
    monkeypatch.setattr(sys, "platform", "unknown")
    assert hdd_memory.warm_cache_budget_bytes() == 0
    assert hdd_memory.warm_cache_budget_bytes(5) == 5 * MIB


@pytest.mark.parametrize("cap", [-1, False, 1.5, "2"])
def test_invalid_max_mib_is_rejected(cap):
    with pytest.raises(ValueError, match="max_mib"):
        hdd_memory.warm_cache_budget_bytes(cap)


@pytest.fixture
def linux(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    (proc / "self").mkdir(parents=True)
    (proc / "meminfo").write_text("MemTotal: 524288 kB\nMemAvailable: 65536 kB\n")
    mount = tmp_path / "cgroup mount"
    mount.mkdir()
    monkeypatch.setattr(hdd_memory, "_PROC", proc, raising=False)
    monkeypatch.setattr(sys, "platform", "linux")

    def set_membership(member="/", mount_root="/"):
        (proc / "self" / "cgroup").write_text(f"0::{member}\n")
        mount_path = mount.as_posix().replace(" ", r"\040")
        (proc / "self" / "mountinfo").write_text(
            f"31 24 0:28 {mount_root} {mount_path} ro - cgroup2 cgroup rw\n"
        )
        return mount

    return set_membership


def test_host_memory_and_caller_setting_both_limit_warmup(linux):
    linux()
    assert hdd_memory.warm_cache_budget_bytes() == 32 * MIB
    assert hdd_memory.warm_cache_budget_bytes(12) == 12 * MIB
    assert hdd_memory.warm_cache_budget_bytes(40) == 32 * MIB
    assert hdd_memory.warm_cache_budget_bytes(0) == 0


@pytest.mark.parametrize(
    ("member", "mount_root"),
    [("/job/worker", "/"), ("/tenant/job/worker", "/tenant"), ("/job/worker", "/tenant")],
)
def test_parent_limit_can_be_tighter_than_worker_limit(linux, member, mount_root):
    mount = linux(member, mount_root)
    worker = mount / "job" / "worker"
    worker.mkdir(parents=True)
    (worker / "memory.max").write_text("max")
    (worker.parent / "memory.max").write_text(str(100 * MIB))
    (worker.parent / "memory.current").write_text(str(94 * MIB))
    assert hdd_memory.warm_cache_budget_bytes() == 3 * MIB


def test_namespaced_root_at_its_limit_cannot_warm(linux):
    mount = linux("/", "/docker/job")
    (mount / "memory.max").write_text(str(40 * MIB))
    (mount / "memory.current").write_text(str(41 * MIB))
    assert hdd_memory.warm_cache_budget_bytes(20) == 0


def test_cgroup_throttle_threshold_also_reserves_headroom(linux):
    mount = linux("/")
    (mount / "memory.high").write_text(str(12 * MIB))
    (mount / "memory.max").write_text(str(90 * MIB))
    (mount / "memory.current").write_text(str(8 * MIB))
    assert hdd_memory.warm_cache_budget_bytes() == 2 * MIB


def test_known_cgroup_limit_with_unknown_usage_skips_warmup(linux):
    mount = linux("/")
    (mount / "memory.max").write_text(str(40 * MIB))
    assert hdd_memory.warm_cache_budget_bytes() == 0


def test_partial_detection_keeps_known_bounds_for_an_explicit_cap(linux, tmp_path):
    mount = linux("/")
    (mount / "memory.max").write_text(str(12 * MIB))
    (mount / "memory.current").write_text(str(8 * MIB))
    proc = tmp_path / "proc"
    (proc / "meminfo").unlink()
    assert hdd_memory.warm_cache_budget_bytes() == 0
    assert hdd_memory.warm_cache_budget_bytes(100) == 2 * MIB

    (proc / "meminfo").write_text("MemAvailable: 65536 kB\n")
    (proc / "self" / "mountinfo").unlink()
    assert hdd_memory.warm_cache_budget_bytes() == 0
    assert hdd_memory.warm_cache_budget_bytes(100) == 32 * MIB


def test_windows_uses_immediately_available_physical_memory(monkeypatch):
    import ctypes

    def memory_status(pointer):
        status = pointer._obj
        assert status.dwLength == 64
        status.ullTotalPhys = 200 * MIB
        status.ullAvailPhys = 36 * MIB
        return 1

    monkeypatch.setattr(sys, "platform", "win32")
    dll = Mock()
    dll.kernel32.GlobalMemoryStatusEx = memory_status
    monkeypatch.setattr(ctypes, "windll", dll, raising=False)
    assert hdd_memory.warm_cache_budget_bytes() == 18 * MIB
