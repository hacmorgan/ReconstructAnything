import os
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reconstruct_anything.job import JobPaths

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_EXPERIMENTS = object()  # bucket marker: the experiments/ directory itself
# The per-object cuts' folder (`deliverables.DELIVERABLES_DIR`, not imported: it imports this).
_DELIVERABLES = "deliverables"


class ExperimentUsage(BaseModel):
    model_config = _MODEL_CONFIG

    id: str
    bytes: int = Field(ge=0)


class JobUsage(BaseModel):
    """Disk used by one job directory.

    `cache` is shared between experiments, so it is its own line rather than attributed.
    `deliverables` are the per-object cuts (`deliverables.py`): copies, never pruned.
    `skipped` counts paths that could not be read; when non-zero the figures are lower bounds.
    """

    model_config = _MODEL_CONFIG

    total: int = Field(ge=0)
    cache: int = Field(ge=0)
    other: int = Field(ge=0)
    deliverables: int = Field(default=0, ge=0)
    experiments: tuple[ExperimentUsage, ...] = ()
    skipped: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _total_is_sum_of_parts(self) -> Self:
        parts = self.cache + self.other + self.deliverables + sum(e.bytes for e in self.experiments)
        if self.total != parts:
            raise ValueError(f"total {self.total} != sum of parts {parts}")
        return self


def job_usage(paths: JobPaths) -> JobUsage:
    """Allocated bytes (`st_blocks * 512`, honest for sparse files) in one walk of the job.

    Symlinks are never followed and count as 0. A hard-linked file is counted once.
    """
    cache = other = deliverables = skipped = 0
    experiments: dict[str, int] = {}
    seen: set[tuple[int, int]] = set()
    # (directory, bucket): None = other, "cache", _EXPERIMENTS, or ("exp", id)
    stack: list[tuple[Path, object]] = [(paths.root, None)]
    while stack:
        directory, bucket = stack.pop()
        try:
            scan = os.scandir(directory)
        except FileNotFoundError:
            continue
        except OSError:
            skipped += 1
            continue
        with scan:
            while True:
                try:
                    entry = next(scan)
                except StopIteration:
                    break
                except OSError:
                    skipped += 1
                    break
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        child = _child_bucket(paths, directory, bucket, entry.name)
                        if isinstance(child, tuple):
                            experiments.setdefault(child[1], 0)
                        stack.append((Path(entry.path), child))
                        continue
                    st = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                except OSError:
                    skipped += 1
                    continue
                if st.st_nlink > 1:
                    key = (st.st_dev, st.st_ino)
                    if key in seen:
                        continue
                    seen.add(key)
                size = st.st_blocks * 512
                if bucket == "cache":
                    cache += size
                elif bucket == _DELIVERABLES:
                    deliverables += size
                elif isinstance(bucket, tuple):
                    experiments[bucket[1]] += size
                else:
                    other += size
    parts = tuple(ExperimentUsage(id=k, bytes=v) for k, v in sorted(experiments.items()))
    total = cache + other + deliverables + sum(experiments.values())
    return JobUsage(
        total=total,
        cache=cache,
        other=other,
        deliverables=deliverables,
        experiments=parts,
        skipped=skipped,
    )


def _child_bucket(paths: JobPaths, directory: Path, bucket: object, name: str) -> object:
    if bucket is None and directory == paths.root:
        if name == paths.cache_dir.name:
            return "cache"
        if name == paths.experiments_dir.name:
            return _EXPERIMENTS
        if name == _DELIVERABLES:
            return _DELIVERABLES
    if bucket is _EXPERIMENTS:
        return ("exp", name)
    return bucket
