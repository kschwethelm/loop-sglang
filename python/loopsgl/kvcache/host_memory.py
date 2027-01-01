# Adapted from SGLang v1.0.1: python/sglang/srt/mem_cache/host_memory.py.
# Licensed under the Apache License, Version 2.0. See LICENSES/sglang.txt.
# Removed features: huge pages, and the fallback when the cgroup is unreadable.
"""Host-memory headroom bounded by the process's visible cgroup hierarchy."""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from stat import S_ISDIR

import psutil

# As SGLang: host memory that the host cache leaves free, and the share of the rest that it takes
# at most when no size is given.
HICACHE_HOST_MEMORY_RESERVE_BYTES = 10 * 1024**3
HICACHE_HOST_MEMORY_FRACTION = 0.8


def _unescape_mount_path(value: str) -> str:
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), value)


def _memory_stat(directory: Path) -> dict[str, int]:
    lines = (directory / "memory.stat").read_text().splitlines()
    return {key: int(value) for key, value in map(str.split, lines)}


def _protected_children_bytes(directory: Path) -> int | None:
    """Usage that reclaim at ``directory`` must leave to its children's memory.min.

    The kernel caps a child's protection at its usage, and a deeper cgroup's at
    its ancestors', so only direct children count. A child without memory.min
    has no memory controller and no protection. None when a value is unreadable.
    """
    protected = 0
    try:
        for child in directory.iterdir():
            if not S_ISDIR(child.stat().st_mode):
                continue
            try:
                minimum = (child / "memory.min").read_text().strip()
            except FileNotFoundError:
                continue
            usage = int((child / "memory.current").read_text())
            protected += usage if minimum == "max" else min(int(minimum), usage)
    except (OSError, ValueError):
        return None
    return protected


def _cgroup_memory_headroom(proc_root: Path = Path("/proc")) -> int | None:
    controller = "memory"
    memberships = {}
    try:
        cgroups = (proc_root / "self/cgroup").read_text()
        mounts = (proc_root / "self/mountinfo").read_text()
    except FileNotFoundError:
        # Non-Linux systems need not expose procfs.
        return None
    for line in cgroups.splitlines():
        _, controllers, path = line.split(":", 2)
        if not controllers:
            memberships["cgroup2"] = PurePosixPath(path)
        elif controller in controllers.split(","):
            memberships["cgroup"] = PurePosixPath(path)

    headroom = None
    resolved = False
    for line in mounts.splitlines():
        before, after = line.split(" - ", 1)
        filesystem, _, options = after.split()[:3]
        if filesystem not in memberships:
            continue
        if filesystem == "cgroup" and controller not in options.split(","):
            continue
        fields = before.split()
        root = PurePosixPath(_unescape_mount_path(fields[3]))
        mount = Path(_unescape_mount_path(fields[4]))
        membership = memberships[filesystem]
        if membership.is_relative_to(root):
            relative = membership.relative_to(root)
        elif root != PurePosixPath("/"):
            # A cgroup namespace can expose membership relative to its root,
            # while mountinfo still identifies the host-side subtree.
            relative = membership.relative_to("/")
        else:
            continue
        if ".." in relative.parts:
            raise RuntimeError(f"Cannot resolve cgroup {controller} path: {membership}")
        directory = mount / relative
        if not directory.is_dir():
            continue
        resolved = True
        if filesystem == "cgroup2":
            limits, usage_name = ("memory.max", "memory.high"), "memory.current"
        else:
            limits, usage_name = ("memory.limit_in_bytes",), "memory.usage_in_bytes"
        # File LRU pages, as MemAvailable counts; shmem sits on the anon LRU.
        # v1's unprefixed counters omit descendants, unlike its usage.
        page_cache_keys = (
            ("active_file", "inactive_file")
            if filesystem == "cgroup2"
            else ("total_active_file", "total_inactive_file")
        )
        while True:
            usage = None
            for name in limits:
                try:
                    value = (directory / name).read_text().strip()
                except FileNotFoundError:
                    # The hierarchy root may not have controller files.
                    continue
                if value == "max":
                    continue
                limit = int(value)
                # Do not silently ignore an unreadable usage file for a known
                # limit: falling back to host RAM could overrun the container.
                if usage is None:
                    usage = int((directory / usage_name).read_text())
                    stat = _memory_stat(directory)
                    page_cache = sum(stat[key] for key in page_cache_keys)
                    # Protection is relative to the reclaim target: its own
                    # min does not prevent reclaim, but its children's min
                    # can. Unknown protection only disables cache credit.
                    if filesystem == "cgroup2" and page_cache > 0:
                        protected = _protected_children_bytes(directory)
                        page_cache = 0 if protected is None else max(0, page_cache - protected)
                    # Charged page cache is reclaimed under the limit, not used.
                    usage = max(0, usage - page_cache)
                remaining = max(0, limit - usage)
                headroom = remaining if headroom is None else min(headroom, remaining)
            if directory == mount:
                break
            directory = directory.parent
    if memberships and not resolved:
        raise RuntimeError(
            f"Cannot locate the process {controller} cgroup in mounted cgroup filesystems"
        )
    return headroom


def available_host_memory_bytes() -> int:
    """RAM that a host cache may take: bounded by visible cgroup limits, after the reserve."""
    available = psutil.virtual_memory().available
    cgroup_headroom = _cgroup_memory_headroom()
    if cgroup_headroom is not None:
        available = min(available, cgroup_headroom)
    return max(0, available - HICACHE_HOST_MEMORY_RESERVE_BYTES)
