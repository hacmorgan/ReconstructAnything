"""Curation: normalised working copies of the source photos, and named Image Selections.

Every source image gets exactly one working copy, at `JobPaths.images_dir / <image id>`, shared
by all selections. The engine folds image paths into every node's cache uid, so a selection is
only a list of ids over those fixed paths, never a folder of its own.

Sources are only ever read. Working copies are real files (never links to a source, so editing
a source cannot reach them), written under a temporary name and moved into place.

Crash ordering:
- Working copies: files, then the `working_copies.prepared` ledger entry, then the manifest. A
  crash before the manifest save only means the next run makes those copies and ledgers again.
- Selections: the file is published first, the `selection.created` entry second. Only a ledger
  entry makes a selection real: an unledgered file is never listed or loaded, is reported by
  `unrecorded_selections`, and is replaced by the next create with that name.
"""

import hashlib
import os
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..job import Job
from ._files import sweep_temp_files, write_atomic, write_tmp
from .image_set import ImageFacts, ImageSet, jpeg_end

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_SELECTION_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")
_NOT_STRIPPED = "trailing data not stripped: the primary JPEG's end could not be found"

CopyMethod = Literal["stripped-trailer", "copy"]


class SourceChangedError(Exception):
    """A source image no longer matches the bytes its working copy was made from."""


class WorkingCopyChangedError(Exception):
    """A working copy is missing or differs from what the manifest recorded."""


class WorkingCopy(BaseModel):
    model_config = _MODEL_CONFIG

    image: str
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    working_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    method: CopyMethod
    bytes_removed: int = Field(default=0, ge=0)
    # The file as written, for a cheap check that nothing has touched it since.
    size_bytes: int = Field(ge=0)
    mtime_ns: int
    note: str | None = None


class WorkingCopies(BaseModel):
    """The manifest at `JobPaths.working_copies_file`, keyed by image id."""

    model_config = _MODEL_CONFIG

    copies: dict[str, WorkingCopy] = {}


class Exclusion(BaseModel):
    model_config = _MODEL_CONFIG

    image: str
    reason: str

    @field_validator("reason")
    @classmethod
    def _reason_given(cls, reason: str) -> str:
        if not reason.strip():
            raise ValueError("an exclusion needs a non-blank reason")
        return reason


class ImageSelection(BaseModel):
    """A named, immutable choice of images; create a new selection rather than editing one."""

    model_config = _MODEL_CONFIG

    name: str
    included: tuple[str, ...]
    exclusions: tuple[Exclusion, ...] = ()
    description: str = ""
    created_at: datetime
    # Inspection or finding ids that motivated this selection; opaque to the server.
    motivated_by: tuple[str, ...] = ()

    @field_validator("name")
    @classmethod
    def _safe_name(cls, name: str) -> str:
        if not _SELECTION_NAME.fullmatch(name):
            raise ValueError(
                f"selection name {name!r} must be 1-64 lowercase letters, digits or inner '-'"
            )
        return name

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if not self.included:
            raise ValueError("a selection must include at least one image")
        excluded = [e.image for e in self.exclusions]
        for label, ids in (("included", self.included), ("excluded", excluded)):
            repeated = sorted(i for i, n in Counter(ids).items() if n > 1)
            if repeated:
                raise ValueError(f"images {label} more than once: {repeated}")
        both = sorted(set(self.included) & set(excluded))
        if both:
            raise ValueError(f"images both included and excluded: {both}")
        return self


def working_copy_path(job: Job, image_id: str) -> Path:
    parts = PurePosixPath(image_id).parts
    if not parts or PurePosixPath(image_id).is_absolute() or ".." in parts:
        raise ValueError(f"not a relative image id: {image_id!r}")
    return job.paths.images_dir.joinpath(*parts)


def load_working_copies(job: Job) -> WorkingCopies:
    path = job.paths.working_copies_file
    if not path.exists():
        return WorkingCopies()
    return WorkingCopies.model_validate_json(path.read_text(encoding="utf-8"))


def working_copy_changed(job: Job, copy: WorkingCopy, *, rehash: bool = False) -> bool:
    """Whether the file at the working-copy path is missing or not the one recorded."""
    path = working_copy_path(job, copy.image)
    try:
        stat = path.stat()
    except FileNotFoundError:
        return True
    if (stat.st_size, stat.st_mtime_ns) != (copy.size_bytes, copy.mtime_ns):
        return True
    return rehash and hashlib.sha256(path.read_bytes()).hexdigest() != copy.working_sha256


def verify_working_copies(job: Job, *, rehash: bool = False) -> tuple[str, ...]:
    """Ids whose working copy is missing or changed since it was made, sorted.

    The default check compares only size and mtime, which a same-size edit that restores the
    mtime would pass. Use `rehash=True`, which also compares content hashes, before handing the
    working copies to the engine.
    """
    copies = load_working_copies(job).copies.values()
    return tuple(sorted(c.image for c in copies if working_copy_changed(job, c, rehash=rehash)))


def prepare_working_copies(job: Job, image_set: ImageSet) -> WorkingCopies:
    """Make a working copy of every image in the set that lacks a sound one; idempotent.

    JPEGs with data after the primary image (motion-photo video, HDR gain map) keep only the
    primary image, whose APP segments hold the EXIF and XMP. Everything else is copied as is.
    A working copy that is missing or was changed is made again from its unchanged source.

    Raises SourceChangedError, before writing anything, if a source differs from the bytes its
    existing working copy was made from.
    """
    _check_capture(job, image_set)
    _check_case_collisions(image_set)
    with job.locked():
        job.check_current()
        sweep_temp_files(
            (job.paths.images_dir, job.paths.selections_dir, job.paths.evidence_dir / "samples")
        )
        manifest = load_working_copies(job)
        changed = [
            f.id
            for f in image_set.images
            if f.id in manifest.copies and manifest.copies[f.id].source_sha256 != f.sha256
        ]
        if changed:
            raise SourceChangedError(
                f"sources changed since their working copies were made: {changed}"
            )

        made: dict[str, WorkingCopy] = {}
        for facts in image_set.images:
            existing = manifest.copies.get(facts.id)
            if existing is not None and not working_copy_changed(job, existing):
                continue
            target = working_copy_path(job, facts.id)
            made[facts.id] = _make_working_copy(image_set.root / facts.id, target, facts)
        if not made:
            return manifest

        job.log_event("server", "working_copies.prepared", details=_summary(made.values()))
        updated = WorkingCopies(copies={**manifest.copies, **made})
        write_atomic(job.paths.working_copies_file, updated.model_dump_json(indent=2).encode())
        return updated


def _check_capture(job: Job, image_set: ImageSet) -> None:
    if Path(job.record.data_path).resolve() != image_set.root.resolve():
        raise ValueError(f"{image_set.root} is not this job's capture ({job.record.data_path})")


def _check_case_collisions(image_set: ImageSet) -> None:
    # On a case-insensitive filesystem two such ids would share one working-copy path.
    by_folded: defaultdict[str, list[str]] = defaultdict(list)
    for facts in image_set.images:
        by_folded[facts.id.casefold()].append(facts.id)
    clashes = sorted(ids for ids in by_folded.values() if len(ids) > 1)
    if clashes:
        raise ValueError(f"image ids that differ only in case: {clashes}")


def _make_working_copy(source: Path, target: Path, facts: ImageFacts) -> WorkingCopy:
    data = source.read_bytes()
    source_sha = hashlib.sha256(data).hexdigest()
    if source_sha != facts.sha256:
        raise SourceChangedError(f"{facts.id} changed since the image set was loaded")

    method: CopyMethod = "copy"
    written, note = data, None
    if facts.format == "JPEG" and (facts.trailer_scan_failed or facts.trailing_bytes):
        end = None if facts.trailer_scan_failed else jpeg_end(data)
        if end is None or end >= len(data):
            note = _NOT_STRIPPED
        else:
            method, written = "stripped-trailer", data[:end]
    # Write the bytes already hashed rather than re-reading, so the recorded hashes hold even
    # if the source is being changed underneath.
    write_atomic(target, written)
    if method == "copy":
        # The recorded mtime_ns is therefore the source's, not the time the copy was made.
        shutil.copystat(source, target)
    stat = target.stat()
    return WorkingCopy(
        image=facts.id,
        source_sha256=source_sha,
        working_sha256=source_sha if written is data else hashlib.sha256(written).hexdigest(),
        method=method,
        bytes_removed=len(data) - len(written),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        note=note,
    )


def _summary(copies: Iterable[WorkingCopy]) -> dict[str, object]:
    copies = list(copies)
    return {
        "images": sorted(c.image for c in copies),
        "methods": dict(Counter(c.method for c in copies)),
        "bytes_removed": sum(c.bytes_removed for c in copies),
        "unstripped": sorted(c.image for c in copies if c.note),
    }


def create_selection(
    job: Job,
    image_set: ImageSet,
    *,
    name: str,
    reason: str,
    include: Sequence[str] | None = None,
    exclusions: Mapping[str, str] | None = None,
    description: str = "",
    motivated_by: Sequence[str] = (),
) -> ImageSelection:
    """Record a new selection; `include=None` means every image not excluded.

    Ids are stored in capture order. Working copies of the included images must already exist.
    """
    _check_capture(job, image_set)
    exclusions = dict(exclusions or {})
    order = image_set.capture_order()
    if include is None:
        include = [i for i in order if i not in exclusions]
    unknown = sorted({*include, *exclusions} - set(order))
    if unknown:
        raise ValueError(f"images not in the image set: {unknown}")
    rank = {image_id: n for n, image_id in enumerate(order)}
    selection = ImageSelection(
        name=name,
        included=tuple(sorted(include, key=rank.__getitem__)),
        exclusions=tuple(
            Exclusion(image=i, reason=exclusions[i])
            for i in sorted(exclusions, key=rank.__getitem__)
        ),
        description=description,
        created_at=job.clock(),
        motivated_by=tuple(motivated_by),
    )
    missing = sorted(set(selection.included) - set(load_working_copies(job).copies))
    if missing:
        raise ValueError(f"no working copies for {missing}; run prepare_working_copies first")
    path = _selection_file(job, name)
    data = selection.model_dump_json(indent=2).encode()
    with job.locked():
        job.check_current()
        _publish_selection(job, name, path, data)
        job.log_event(
            "agent",
            "selection.created",
            reason,
            {
                "name": name,
                "file": path.relative_to(job.paths.root).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "included": len(selection.included),
                "excluded": len(selection.exclusions),
                "motivated_by": list(selection.motivated_by),
            },
        )
    return selection


def _publish_selection(job: Job, name: str, path: Path, data: bytes) -> None:
    """Create the selection file without ever replacing a recorded one."""
    if name in _recorded(job):
        raise FileExistsError(f"selection {name!r} already exists")
    tmp = write_tmp(path, data)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            if name in _recorded(job):
                raise FileExistsError(f"selection {name!r} already exists") from None
            path.unlink()  # an unrecorded leftover from an interrupted create
            os.link(tmp, path)
    finally:
        tmp.unlink()


def load_selection(job: Job, name: str) -> ImageSelection:
    recorded = _recorded(job)
    if name not in recorded:
        raise KeyError(f"no recorded selection {name!r}")
    return _load_recorded(job, name, recorded[name])


class SelectionListing(BaseModel):
    model_config = _MODEL_CONFIG

    selections: tuple[ImageSelection, ...]
    # Recorded selections that could not be loaded: name -> what is wrong.
    problems: dict[str, str] = {}


def list_selections(job: Job) -> SelectionListing:
    """Recorded selections that load, oldest first, and what is wrong with any that do not."""
    selections: list[ImageSelection] = []
    problems: dict[str, str] = {}
    for name, sha in _recorded(job).items():
        try:
            selections.append(_load_recorded(job, name, sha))
        except (OSError, ValueError) as e:
            problems[name] = str(e)
    return SelectionListing(selections=tuple(selections), problems=problems)


def unrecorded_selections(job: Job) -> tuple[str, ...]:
    """Selection files with no ledger entry: left by a create interrupted before ledgering."""
    if not job.paths.selections_dir.is_dir():
        return ()
    recorded = _recorded(job)
    on_disk = (p.stem for p in job.paths.selections_dir.glob("*.json"))
    return tuple(sorted(name for name in on_disk if name not in recorded))


def _load_recorded(job: Job, name: str, sha256: str | None) -> ImageSelection:
    if sha256 is None:
        raise ValueError(f"ledger entry for selection {name!r} has no file hash")
    data = _selection_file(job, name).read_bytes()
    selection = ImageSelection.model_validate_json(data)
    if hashlib.sha256(data).hexdigest() != sha256 or selection.name != name:
        raise ValueError(f"selection file for {name!r} changed since it was recorded")
    return selection


def _recorded(job: Job) -> dict[str, str | None]:
    """Recorded selection names, oldest first, mapped to the file hash ledgered for each."""
    recorded: dict[str, str | None] = {}
    for entry in job.ledger.entries():
        name = entry.details.get("name") if entry.action == "selection.created" else None
        if isinstance(name, str) and name not in recorded:
            recorded[name] = entry.details.get("sha256")
    return recorded


def _selection_file(job: Job, name: str) -> Path:
    if not _SELECTION_NAME.fullmatch(name):
        raise ValueError(f"not a selection name: {name!r}")
    return job.paths.selections_dir / f"{name}.json"
