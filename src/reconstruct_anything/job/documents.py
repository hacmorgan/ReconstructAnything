"""Recorded documents: immutable models stored one file each, made real by a ledger entry.

A document is published first and ledgered second, with the file's sha256 in the entry. Only the
ledger entry makes a document real: an unledgered file is never listed or loaded, is reported by
`unrecorded`, and is replaced by the next create with that key. Loading re-hashes the file, so a
document edited after it was recorded is refused rather than trusted.

Keys are either names the caller chooses (`DocumentStore(...)`) or version numbers the store
assigns, 1, 2, ... (`DocumentStore.versioned(...)`). Either way the document holds its own key.
"""

import hashlib
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ValidationError

from .._files import sweep_temp_files, write_tmp
from .job import Job, JobPaths
from .ledger import Actor

Key = str | int


class NotRecordedError(KeyError):
    """No document (or experiment) is recorded under that key; the message lists what is."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else "not recorded"


NAME_PATTERN = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,62}[a-z0-9])?")


@dataclass(frozen=True)
class DocumentListing[M: BaseModel]:
    """Recorded documents that load, oldest first, and what is wrong with any that do not.

    `problems` is keyed by document key, or by "ledger entry <seq>" for an entry of this
    store's action whose key is missing or invalid.
    """

    documents: tuple[M, ...]
    problems: dict[Key, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentStore[M: BaseModel]:
    """Where one kind of document lives, and the ledger action that records it.

    Methods that write take the job lock and check the handle is current; call them outside
    `job.locked()`.
    """

    kind: str
    model: type[M]
    folder: Callable[[JobPaths], Path]
    action: str
    key_field: str = "name"
    key_pattern: re.Pattern[str] = NAME_PATTERN
    key_type: type[Key] = str

    @classmethod
    def versioned(
        cls, *, kind: str, model: type[M], folder: Callable[[JobPaths], Path], action: str
    ) -> Self:
        return cls(
            kind=kind,
            model=model,
            folder=folder,
            action=action,
            key_field="version",
            key_pattern=re.compile(r"[1-9][0-9]*"),
            key_type=int,
        )

    def file(self, job: Job, key: Key) -> Path:
        if not self._valid_key(key):
            raise ValueError(f"not a {self.kind} {self.key_field}: {key!r}")
        return self.folder(job.paths) / f"{key}.json"

    def create(
        self,
        job: Job,
        document: M,
        *,
        actor: Actor,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> M:
        """Record `document` under the key it holds; FileExistsError if that key is taken."""
        self.file(job, self._key_of(document))
        self._check_details(details)
        with job.locked():
            job.check_current()
            self._record(job, document, actor, reason, details, self.recorded(job))
        return document

    def create_next(
        self,
        job: Job,
        build: Callable[[int], M],
        *,
        actor: Actor,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> M:
        """Record `build(n)`, where n is one more than the highest recorded version."""
        with job.locked():
            return self.record_next(job, build, actor=actor, reason=reason, details=details)

    def record_next(
        self,
        job: Job,
        build: Callable[[int], M],
        *,
        actor: Actor,
        reason: str,
        details: Mapping[str, Any] | None = None,
    ) -> M:
        """As `create_next`, for a caller that already holds `job.locked()`.

        For callers whose own checks must run under the same lock as the write, since the lock
        is not re-entrant.
        """
        if self.key_type is not int:
            raise TypeError(f"{self.kind} documents are named, not versioned")
        self._check_details(details)
        job.require_lock(f"recording a {self.kind}")
        job.check_current()
        recorded = self.recorded(job)
        version = max(recorded, default=0) + 1
        document = build(version)
        if self._key_of(document) != version:
            raise ValueError(f"built {self.kind} {self._key_of(document)!r}, expected {version}")
        self._record(job, document, actor, reason, details, recorded)
        return document

    def load(self, job: Job, key: Key) -> M:
        self.file(job, key)
        recorded = self.recorded(job)
        if key not in recorded:
            listed = ", ".join(str(k) for k in recorded) or "none"
            raise NotRecordedError(
                f"no recorded {self.kind} {key!r}; recorded {self.kind}s: {listed}"
            )
        return self._load(job, key, recorded[key])

    def latest(self, job: Job) -> M | None:
        """The most recently recorded document, or None if there is none.

        A latest document that fails to load raises rather than falling back to an older one.
        """
        recorded = self.recorded(job)
        if not recorded:
            return None
        key = max(recorded) if self.key_type is int else next(reversed(recorded))
        return self._load(job, key, recorded[key])

    def list(self, job: Job) -> DocumentListing[M]:
        recorded, problems = self._scan(job)
        documents: list[M] = []
        for key, sha in recorded.items():
            try:
                documents.append(self._load(job, key, sha))
            except ValueError as e:
                problems[key] = str(e)
        return DocumentListing(documents=tuple(documents), problems=problems)

    def unrecorded(self, job: Job) -> tuple[Key, ...]:
        """Keys of files with no ledger entry: left by a create interrupted before ledgering."""
        folder = self.folder(job.paths)
        if not folder.is_dir():
            return ()
        recorded = self.recorded(job)
        keys = (self._parse_key(p.stem) for p in folder.glob("*.json"))
        return tuple(sorted(k for k in keys if k is not None and k not in recorded))

    def recorded(self, job: Job) -> dict[Key, str | None]:
        """Recorded keys, oldest first, mapped to the file hash ledgered for each."""
        return self._scan(job)[0]

    def _scan(self, job: Job) -> tuple[dict[Key, str | None], dict[Key, str]]:
        recorded: dict[Key, str | None] = {}
        malformed: dict[Key, str] = {}
        for entry in job.ledger.entries():
            if entry.action != self.action:
                continue
            key = entry.details.get(self.key_field)
            if not self._valid_key(key):
                label = f"ledger entry {entry.seq}"
                malformed[label] = f"{label} has no valid {self.kind} {self.key_field}: {key!r}"
            elif key not in recorded:
                recorded[key] = entry.details.get("sha256")
        return recorded, malformed

    def _check_details(self, details: Mapping[str, Any] | None) -> None:
        reserved = sorted({self.key_field, "file", "sha256"} & set(details or {}))
        if reserved:
            raise ValueError(f"details may not set the store's reserved fields: {reserved}")

    def _record(
        self,
        job: Job,
        document: M,
        actor: Actor,
        reason: str,
        details: Mapping[str, Any] | None,
        recorded: Mapping[Key, str | None],
    ) -> None:
        key = self._key_of(document)
        path = self.file(job, key)
        data = document.model_dump_json(indent=2).encode("utf-8")
        sweep_temp_files([path.parent])
        self._publish(job, key, path, data, recorded)
        job.log_event(
            actor,
            self.action,
            reason,
            {
                **(details or {}),
                self.key_field: key,
                "file": path.relative_to(job.paths.root).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
            },
        )

    def _publish(
        self, job: Job, key: Key, path: Path, data: bytes, recorded: Mapping[Key, str | None]
    ) -> None:
        """Create the file without ever replacing a recorded one."""
        if key in recorded:
            raise FileExistsError(f"{self.kind} {key!r} already exists")
        tmp = write_tmp(path, data)
        try:
            try:
                os.link(tmp, path)
            except FileExistsError:
                # Re-read before deleting: the job lock should make this agree with `recorded`,
                # but a wrong answer here would destroy a recorded document.
                if key in self.recorded(job):
                    raise FileExistsError(f"{self.kind} {key!r} already exists") from None
                path.unlink()  # an unrecorded leftover from an interrupted create
                os.link(tmp, path)
        finally:
            tmp.unlink()

    def _load(self, job: Job, key: Key, sha256: str | None) -> M:
        if sha256 is None:
            raise ValueError(f"ledger entry for {self.kind} {key!r} has no file hash")
        try:
            data = self.file(job, key).read_bytes()
        except OSError as e:
            raise ValueError(f"{self.kind} {key!r} is recorded but unreadable: {e}") from e
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{self.kind} file for {key!r} changed since it was recorded")
        try:
            document = self.model.model_validate_json(data)
        except ValidationError as e:
            raise ValueError(f"{self.kind} {key!r} is recorded but unreadable: {e}") from e
        if self._key_of(document) != key:
            raise ValueError(f"{self.kind} file for {key!r} changed since it was recorded")
        return document

    def _key_of(self, document: M) -> Key:
        return getattr(document, self.key_field)

    def _valid_key(self, key: object) -> bool:
        # `type is`, not isinstance: True is an int but must not stand for version 1.
        return type(key) is self.key_type and bool(self.key_pattern.fullmatch(str(key)))

    def _parse_key(self, stem: str) -> Key | None:
        if not self.key_pattern.fullmatch(stem):
            return None
        return int(stem) if self.key_type is int else stem
