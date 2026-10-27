import os
import re
import shutil
import tomllib
from collections.abc import Callable
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

DEFAULT_CONFIG_PATH = Path("~/.config/reconstruct-anything/config.toml")

_MODEL_CONFIG = ConfigDict(
    frozen=True, extra="forbid", revalidate_instances="always", validate_default=True
)
_UNITS = {
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "tb": 10**12,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
    "tib": 2**40,
}
_SIZE = re.compile(r"\s*(\d+(?:\.\d+)?)\s*([a-z]*)\s*", re.IGNORECASE)

FreeSpace = Callable[[Path], int]
MountCheck = Callable[[Path], bool]


def parse_size(value: int | str) -> int:
    """Bytes from an int, or a string like "30GB" (decimal) or "500MiB" (binary)."""
    if isinstance(value, bool):
        raise ValueError("size must be an integer or a string like '30GB'")
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"size must not be negative: {value}")
        return value
    match = _SIZE.fullmatch(value)
    if match is None:
        raise ValueError(f"not a size: {value!r} (use bytes or e.g. '30GB', '500MiB')")
    unit = (match.group(2) or "b").lower()
    if unit not in _UNITS:
        raise ValueError(f"unknown size unit {match.group(2)!r} in {value!r}")
    return int(float(match.group(1)) * _UNITS[unit])


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if abs(value) < 1000:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000
    return f"{value:.1f} TB"


class StoragePolicy(BaseModel):
    """Where data lives and how much disk the server may use.

    Sizes are in bytes. `free_space_floor` applies to the hot root's filesystem; `job_quota`
    caps one Job's hot-root usage. `archive_mount` must be a real mount point for the archive
    to count as available, because an unmounted one is an empty directory on the root disk.
    """

    model_config = _MODEL_CONFIG

    hot_root: Path = Path("~/.local/share/reconstruct-anything")
    archive_root: Path = Path("/mnt/storage/reconstruct-anything")
    archive_mount: Path = Path("/mnt/storage")
    free_space_floor: int = 30 * 10**9
    job_quota: int | None = None

    @field_validator("hot_root", "archive_root", "archive_mount", mode="after")
    @classmethod
    def _absolute(cls, value: Path) -> Path:
        expanded = value.expanduser()
        if not expanded.is_absolute():
            raise ValueError(f"path must be absolute (or start with ~): {value}")
        return Path(os.path.normpath(expanded))

    @field_validator("free_space_floor", "job_quota", mode="before")
    @classmethod
    def _size(cls, value: object) -> object:
        return parse_size(value) if isinstance(value, int | str) else value

    @model_validator(mode="after")
    def _archive_inside_mount(self) -> Self:
        if not self.archive_root.is_relative_to(self.archive_mount):
            raise ValueError(
                f"archive_root {self.archive_root} is not inside archive_mount {self.archive_mount}"
            )
        return self

    @property
    def jobs_root(self) -> Path:
        return self.hot_root / "jobs"


def load_policy(path: Path | None = None) -> StoragePolicy:
    """Read the `[storage]` table; a missing key falls back to the enzo default.

    A missing file is tolerated only for the default path; an explicit path must exist.
    """
    if path is None:
        try:
            text = DEFAULT_CONFIG_PATH.expanduser().read_text(encoding="utf-8")
        except FileNotFoundError:
            return StoragePolicy()
    else:
        text = path.expanduser().read_text(encoding="utf-8")
    table = tomllib.loads(text).get("storage", {})
    return StoragePolicy.model_validate(table)


class DiskCheck(BaseModel):
    model_config = _MODEL_CONFIG

    allowed: bool
    reason: str
    estimated: int
    free_now: int
    free_after: int
    floor: int
    quota: int | None
    job_bytes: int


def disk_free(path: Path) -> int:
    """Free bytes on the filesystem holding `path`, or its nearest existing parent."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


def check_disk(
    policy: StoragePolicy,
    estimated: int,
    *,
    job_bytes: int = 0,
    free_space: FreeSpace = disk_free,
) -> DiskCheck:
    if estimated < 0:
        raise ValueError(f"estimated size must not be negative: {estimated}")
    free_now = free_space(policy.hot_root)
    free_after = free_now - estimated
    refusals: list[str] = []
    if free_after < policy.free_space_floor:
        refusals.append(
            f"would leave {format_bytes(free_after)} free, below the "
            f"{format_bytes(policy.free_space_floor)} floor"
        )
    if policy.job_quota is not None and job_bytes + estimated > policy.job_quota:
        refusals.append(
            f"job would use {format_bytes(job_bytes + estimated)}, over the "
            f"{format_bytes(policy.job_quota)} per-job quota"
        )
    return DiskCheck(
        allowed=not refusals,
        reason="; ".join(refusals) or f"would leave {format_bytes(free_after)} free",
        estimated=estimated,
        free_now=free_now,
        free_after=free_after,
        floor=policy.free_space_floor,
        quota=policy.job_quota,
        job_bytes=job_bytes,
    )


class ArchiveStatus(BaseModel):
    model_config = _MODEL_CONFIG

    state: Literal["available", "unavailable"]
    reason: str

    @property
    def available(self) -> bool:
        return self.state == "available"


def archive_status(
    policy: StoragePolicy, *, is_mount: MountCheck = os.path.ismount
) -> ArchiveStatus:
    """Never creates anything: writing under an unmounted mount point fills the root disk."""
    mount = policy.archive_mount
    if not mount.exists():
        return ArchiveStatus(state="unavailable", reason=f"mount point {mount} is missing")
    if not is_mount(mount):
        return ArchiveStatus(state="unavailable", reason=f"{mount} is not mounted")
    probe = policy.archive_root
    while not probe.exists() and probe != mount:
        probe = probe.parent
    if not probe.is_dir():
        return ArchiveStatus(state="unavailable", reason=f"{probe} is not a directory")
    if not os.access(probe, os.W_OK | os.X_OK):
        return ArchiveStatus(state="unavailable", reason=f"{probe} is not writable")
    return ArchiveStatus(state="available", reason=f"{mount} is mounted")
