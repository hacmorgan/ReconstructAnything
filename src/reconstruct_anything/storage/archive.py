"""Archiving a cold Job's kept outputs to the archive root, and restoring them (spec 3.6).

**What and when.** Once a Job has ended (cold), the cache folders its kept experiments (best and
pinned) use are moved to the archive root; everything else in the job directory stays, so the
Job still opens, reports and shows its evidence. Archiving happens on request (`archive_job`).

**Format.** One uncompressed tar per archiving, `<archive root>/<job id>/outputs-<time>.tar`,
members at their job-relative paths (`cache/<NodeType>/<uid>/...`), with a JSON manifest (every
file's size and sha256) beside it and a copy in the job (`archives/`), hashed in the ledger. The
archive disk is NTFS through ntfs-3g, slow for many small files, and a depth-map folder holds
thousands; one large file suits it, and engine outputs (EXR, PNG) barely compress.

**Safety.** The archive root counts as available only when its mount point is really mounted and
writable (`archive_status`): an unmounted mount point is a directory on the root disk. When it is
unavailable, or too full, the archiving is deferred: ledgered with the reason, nothing written,
nothing deleted, and run again later. Otherwise the tar is written under a temporary name, read
back and every member checked against the manifest (size and sha256), renamed into place, then
ledgered, and only then are the hot folders deleted (through `.trash`, as a prune does). The job
lock and the run lock are held throughout.

**Restore** (`restore_job`) reads the last archive back into the job: members are checked
against the manifest into a staging folder inside the job, then moved into the cache; a folder
already present (the engine made it again) is left as it is.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tarfile
import uuid
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import IO, Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from .._files import write_atomic
from ..experiments._procs import try_run_lock
from ..experiments.experiment import IN_FLIGHT, list_experiments
from ..job import Actor, Job
from .policy import FreeSpace, MountCheck, StoragePolicy, archive_status, disk_free, format_bytes
from .prune import experiment_folders, folder_path, remove_folders
from .retention import ARCHIVE_DEFERRED, ARCHIVED, RESTORED, retention

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_CHUNK = 1 << 20
# Room for tar headers and padding over the files themselves, and slack on the archive disk.
_TAR_OVERHEAD = 1.02
_ARCHIVE_MARGIN = 256 * 2**20


class ArchiveError(RuntimeError):
    """An archive could not be written, verified or restored; the hot copy is untouched."""


class ArchivedFile(BaseModel):
    model_config = _MODEL_CONFIG

    path: str
    kind: Literal["file", "dir", "symlink"]
    bytes: NonNegativeInt = 0
    sha256: str | None = None
    target: str | None = None


class ArchiveManifest(BaseModel):
    model_config = _MODEL_CONFIG

    job: str
    created_at: datetime
    experiments: tuple[PositiveInt, ...]
    folders: tuple[str, ...]
    files: tuple[ArchivedFile, ...]

    @property
    def bytes(self) -> int:
        return sum(f.bytes for f in self.files)


class ArchiveReport(BaseModel):
    model_config = _MODEL_CONFIG

    state: Literal["archived", "deferred", "nothing-to-archive"]
    reason: str
    archive: str | None = None
    folders: tuple[str, ...] = ()
    bytes: NonNegativeInt = 0
    problems: tuple[str, ...] = ()


class RestoreReport(BaseModel):
    model_config = _MODEL_CONFIG

    archive: str
    restored: tuple[str, ...]
    already_present: tuple[str, ...] = ()


# --- what to archive ------------------------------------------------------------------------


def kept_folders(job: Job) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """The kept experiments and the cache folders they use that are in the hot cache."""
    state = retention(job)
    experiments = {e.id: e for e in list_experiments(job)}
    folders: set[str] = set()
    for experiment_id in sorted(state.kept):
        found = experiment_folders(job, experiments[experiment_id])
        if found is None:
            raise ArchiveError(
                f"experiment {experiment_id}'s run plan is missing or unreadable, so its cache "
                "folders are unknown; nothing is archived"
            )
        folders |= found
    present = tuple(f for f in sorted(folders) if folder_path(job, f).is_dir())
    return tuple(sorted(state.kept)), present


def _sha256(stream: IO[bytes]) -> str:
    digest = hashlib.sha256()
    while chunk := stream.read(_CHUNK):
        digest.update(chunk)
    return digest.hexdigest()


def _manifest_files(job: Job, folders: tuple[str, ...]) -> tuple[ArchivedFile, ...]:
    files = []
    for folder in folders:
        root = job.paths.root / folder
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            here = Path(dirpath)
            files.append(ArchivedFile(path=here.relative_to(job.paths.root).as_posix(), kind="dir"))
            for name in sorted(filenames) + [d for d in dirnames if (here / d).is_symlink()]:
                path = here / name
                rel = path.relative_to(job.paths.root).as_posix()
                info = path.lstat()
                if stat.S_ISLNK(info.st_mode):
                    files.append(ArchivedFile(path=rel, kind="symlink", target=os.readlink(path)))
                elif stat.S_ISREG(info.st_mode):
                    with path.open("rb") as f:
                        sha = _sha256(f)
                    files.append(
                        ArchivedFile(path=rel, kind="file", bytes=info.st_size, sha256=sha)
                    )
                else:
                    raise ArchiveError(f"{rel} is neither a file, a folder nor a link")
            dirnames[:] = [d for d in dirnames if not (here / d).is_symlink()]
    return tuple(files)


# --- archiving ------------------------------------------------------------------------------


def archive_job(
    job: Job,
    policy: StoragePolicy,
    *,
    actor: Actor = "user",
    reason: str,
    is_mount: MountCheck = os.path.ismount,
    free_space: FreeSpace = disk_free,
) -> ArchiveReport:
    """Move an ended Job's kept outputs into one verified tar on the archive root.

    Deferred (ledgered, nothing changed) when the archive root is unavailable or too full.
    """
    with job.locked():
        job.check_current()
        state = retention(job)
        if state.ended is None:
            raise ValueError(f"job {job.id} has not ended; only a cold (ended) job is archived")
        in_flight = [e.id for e in list_experiments(job) if e.state in IN_FLIGHT]
        if in_flight:
            raise ValueError(f"experiments {in_flight} are queued or running; nothing archived")
        run_lock = try_run_lock(job.paths.run_lock_file)
        if run_lock is None:
            raise ArchiveError("an engine run holds the job's run lock; nothing archived")
        try:
            return _archive(job, policy, actor, reason, is_mount, free_space)
        finally:
            os.close(run_lock)


def _defer(job: Job, actor: Actor, reason: str, why: str) -> ArchiveReport:
    job.log_event(actor, ARCHIVE_DEFERRED, reason, {"why": why})
    return ArchiveReport(state="deferred", reason=why)


def _archive(
    job: Job,
    policy: StoragePolicy,
    actor: Actor,
    reason: str,
    is_mount: MountCheck,
    free_space: FreeSpace,
) -> ArchiveReport:
    status = archive_status(policy, is_mount=is_mount)
    if not status.available:
        return _defer(job, actor, reason, f"archive root unavailable: {status.reason}")
    experiments, folders = kept_folders(job)
    if not folders:
        return ArchiveReport(state="nothing-to-archive", reason="no kept outputs in the hot cache")
    created = job.clock()
    manifest = ArchiveManifest(
        job=job.id,
        created_at=created,
        experiments=experiments,
        folders=folders,
        files=_manifest_files(job, folders),
    )
    needed = int(manifest.bytes * _TAR_OVERHEAD) + _ARCHIVE_MARGIN
    free = free_space(policy.archive_root)
    if free < needed:
        return _defer(
            job,
            actor,
            reason,
            f"archive root has {format_bytes(free)} free, {format_bytes(needed)} needed",
        )

    directory = policy.archive_root / job.id
    directory.mkdir(parents=True, exist_ok=True)
    name = f"outputs-{created:%Y%m%dT%H%M%S}"
    archive = directory / f"{name}.tar"
    if archive.exists():
        raise ArchiveError(f"{archive} already exists")
    partial = directory / f".{name}.{uuid.uuid4().hex[:8]}.partial"
    try:
        _write_tar(job, partial, folders)
        _verify_tar(partial, manifest)
        os.replace(partial, archive)
    finally:
        partial.unlink(missing_ok=True)
    data = manifest.model_dump_json(indent=2).encode()
    write_atomic(directory / f"{name}.json", data)
    kept_copy = job.paths.archives_dir / f"{name}.json"
    write_atomic(kept_copy, data)
    job.log_event(
        actor,
        ARCHIVED,
        reason,
        {
            "archive": str(archive),
            "manifest": kept_copy.relative_to(job.paths.root).as_posix(),
            "manifest_sha256": hashlib.sha256(data).hexdigest(),
            "experiments": list(experiments),
            "folders": list(folders),
            "files": len(manifest.files),
            "bytes": manifest.bytes,
        },
    )
    problems = remove_folders(job, folders)
    return ArchiveReport(
        state="archived",
        reason=status.reason,
        archive=str(archive),
        folders=folders,
        bytes=manifest.bytes,
        problems=tuple(problems),
    )


def _write_tar(job: Job, path: Path, folders: tuple[str, ...]) -> None:
    with path.open("xb") as raw:
        with tarfile.open(fileobj=raw, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for folder in folders:
                tar.add(job.paths.root / folder, arcname=folder, recursive=True)
        raw.flush()
        os.fsync(raw.fileno())


def _verify_tar(path: Path, manifest: ArchiveManifest) -> None:
    expected = {f.path: f for f in manifest.files}
    seen: set[str] = set()
    try:
        with tarfile.open(path, mode="r:") as tar:
            for member in tar:
                entry = expected.get(member.name)
                if entry is None or member.name in seen:
                    raise ArchiveError(f"{path}: unexpected member {member.name}")
                seen.add(member.name)
                _check_member(tar, member, entry, path)
    except (OSError, tarfile.TarError) as err:
        raise ArchiveError(f"{path} does not read back as written: {err}") from err
    missing = sorted(set(expected) - seen)
    if missing:
        raise ArchiveError(f"{path}: {len(missing)} files missing, first {missing[0]}")


def _check_member(
    tar: tarfile.TarFile, member: tarfile.TarInfo, entry: ArchivedFile, path: Path
) -> None:
    kind = "file" if member.isreg() else "dir" if member.isdir() else "symlink"
    if not (member.isreg() or member.isdir() or member.issym()) or kind != entry.kind:
        raise ArchiveError(f"{path}: {member.name} is not the {entry.kind} it was")
    if member.issym() and member.linkname != entry.target:
        raise ArchiveError(f"{path}: link {member.name} points elsewhere")
    if member.isreg():
        stream = tar.extractfile(member)
        assert stream is not None
        if member.size != entry.bytes or _sha256(stream) != entry.sha256:
            raise ArchiveError(f"{path}: {member.name} does not match the file it was made from")


# --- restoring ------------------------------------------------------------------------------


def last_archive(job: Job) -> dict | None:
    """The details of the job's last archiving, if it has not been restored since."""
    found = None
    for entry in job.ledger.entries():
        if entry.action == ARCHIVED:
            found = entry.details
        elif entry.action == RESTORED:
            found = None
    return found


def restore_job(
    job: Job,
    policy: StoragePolicy,
    *,
    actor: Actor = "user",
    reason: str,
    is_mount: MountCheck = os.path.ismount,
) -> RestoreReport:
    with job.locked():
        job.check_current()
        details = last_archive(job)
        if details is None:
            raise ValueError(f"job {job.id} has no archive to restore")
        status = archive_status(policy, is_mount=is_mount)
        if not status.available:
            raise ArchiveError(f"cannot restore: archive root unavailable: {status.reason}")
        manifest = _load_manifest(job, details)
        archive = Path(details["archive"])
        run_lock = try_run_lock(job.paths.run_lock_file)
        if run_lock is None:
            raise ArchiveError("an engine run holds the job's run lock; nothing restored")
        try:
            staging = job.paths.root / f".restore-{uuid.uuid4().hex[:8]}"
            try:
                _extract(archive, manifest, staging)
                restored, present = _move_into_cache(job, manifest, staging)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
            job.log_event(
                actor,
                RESTORED,
                reason,
                {"archive": str(archive), "folders": list(manifest.folders)},
            )
        finally:
            os.close(run_lock)
    return RestoreReport(archive=str(archive), restored=restored, already_present=present)


def _load_manifest(job: Job, details: dict) -> ArchiveManifest:
    path = job.paths.root / details["manifest"]
    try:
        data = path.read_bytes()
    except OSError as err:
        raise ArchiveError(f"the archive manifest {path} is unreadable: {err}") from err
    if hashlib.sha256(data).hexdigest() != details["manifest_sha256"]:
        raise ArchiveError(f"the archive manifest {path} changed since it was recorded")
    return ArchiveManifest.model_validate_json(data)


def _safe_member_path(name: str, folders: tuple[str, ...]) -> PurePosixPath:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts:
        raise ArchiveError(f"archive member {name} escapes the job")
    if not any(name == f or name.startswith(f + "/") for f in folders):
        raise ArchiveError(f"archive member {name} is not in an archived folder")
    return path


def _extract(archive: Path, manifest: ArchiveManifest, staging: Path) -> None:
    expected = {f.path: f for f in manifest.files}
    seen: set[str] = set()
    staging.mkdir()
    try:
        with tarfile.open(archive, mode="r:") as tar:
            _extract_members(tar, archive, manifest, staging, expected, seen)
    except (OSError, tarfile.TarError) as err:
        raise ArchiveError(f"{archive} cannot be read: {err}") from err
    missing = sorted(set(expected) - seen)
    if missing:
        raise ArchiveError(f"{archive}: {len(missing)} files missing, first {missing[0]}")


def _extract_members(
    tar: tarfile.TarFile,
    archive: Path,
    manifest: ArchiveManifest,
    staging: Path,
    expected: dict[str, ArchivedFile],
    seen: set[str],
) -> None:
    for member in tar:
        entry = expected.get(member.name)
        if entry is None or member.name in seen:
            raise ArchiveError(f"{archive}: unexpected member {member.name}")
        seen.add(member.name)
        target = staging / _safe_member_path(member.name, manifest.folders)
        if member.isdir():
            target.mkdir(parents=True, exist_ok=True)
        elif member.issym() and entry.kind == "symlink":
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(member.linkname, target)
        elif member.isreg() and entry.kind == "file":
            target.parent.mkdir(parents=True, exist_ok=True)
            _copy_checked(tar, member, entry, target, archive)
        else:
            raise ArchiveError(f"{archive}: {member.name} is not the {entry.kind} it was")


def _copy_checked(
    tar: tarfile.TarFile,
    member: tarfile.TarInfo,
    entry: ArchivedFile,
    target: Path,
    archive: Path,
) -> None:
    stream = tar.extractfile(member)
    assert stream is not None
    digest = hashlib.sha256()
    with target.open("xb") as out:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
            out.write(chunk)
    if member.size != entry.bytes or digest.hexdigest() != entry.sha256:
        raise ArchiveError(f"{archive}: {member.name} does not match its manifest")


def _move_into_cache(
    job: Job, manifest: ArchiveManifest, staging: Path
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    restored, present = [], []
    for folder in manifest.folders:
        destination = folder_path(job, folder)
        if destination.exists() or destination.is_symlink():
            present.append(folder)
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        (staging / folder).rename(destination)
        restored.append(folder)
    return tuple(restored), tuple(present)
