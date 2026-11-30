import fcntl
import itertools
import os
import re
import tempfile
import threading
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, PositiveInt, model_validator

from .budget import Budget, BudgetLimits, BudgetUsage
from .ledger import (
    Actor,
    Clock,
    Ledger,
    LedgerCorruptError,
    LedgerEntry,
    StaleJobError,
    utc_now,
)

ApprovalSource = Literal["user (elicited)", "relayed by agent"]

# The slug is at most 40 characters, then "-<n>" when the id was taken in the same second.
_JOB_ID = re.compile(r"\d{8}-\d{6}-[a-z0-9-]{1,40}(-\d{1,6})?")
_MODEL_CONFIG = ConfigDict(
    frozen=True, extra="forbid", ser_json_timedelta="float", revalidate_instances="always"
)
_NOT_REPLAYED = ("id", "ledger_seq", "schema_version")
# The question request_approval gave the agent to relay; ledgered so the answer is stored with it.
RELAYED_QUESTION = "approval.question-relayed"


class Approval(BaseModel):
    """A user decision, stored with the evidence that was shown when it was made."""

    model_config = _MODEL_CONFIG

    subject: str
    decision: Literal["approved", "declined"]
    source: ApprovalSource
    timestamp: datetime
    user_answer: str | None = None
    evidence: tuple[str, ...] = ()
    # Set together for a decision on starting one experiment. `projected` is the job's total
    # usage the start was projected to bring it to (usage so far, runs in flight, this run);
    # the approval covers a start only while its projection is no larger in any hard limit.
    experiment: PositiveInt | None = None
    projected: BudgetUsage | None = None

    @model_validator(mode="after")
    def _relayed_keeps_verbatim_answer(self) -> Self:
        if self.source == "relayed by agent" and not (self.user_answer or "").strip():
            raise ValueError("a relayed approval must record a non-blank user_answer verbatim")
        return self

    @model_validator(mode="after")
    def _experiment_and_projection_together(self) -> Self:
        if (self.experiment is None) != (self.projected is None):
            raise ValueError("an experiment approval names both the experiment and its projection")
        return self


class JobRecord(BaseModel):
    model_config = _MODEL_CONFIG

    schema_version: int = 1
    id: str
    created_at: datetime
    prompt: str
    data_path: str
    goals: tuple[str, ...] = ()
    budget: Budget = Budget()
    ask_threshold_hours: float | None = None
    plateau_length: PositiveInt = 3
    approvals: tuple[Approval, ...] = ()
    # Last ledger entry already reflected here; lets open() spot a truncated or ahead ledger.
    ledger_seq: int = 0


@dataclass(frozen=True)
class JobPaths:
    """Every file location under a job directory; later tasks add to this."""

    root: Path

    @property
    def job_file(self) -> Path:
        return self.root / "job.json"

    @property
    def ledger_file(self) -> Path:
        return self.root / "ledger.jsonl"

    @property
    def experiments_dir(self) -> Path:
        return self.root / "experiments"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def lock_file(self) -> Path:
        return self.root / ".lock"

    @property
    def run_lock_file(self) -> Path:
        """Held by a live engine run for its whole life (the runner's), not by mutations."""
        return self.root / ".run.lock"

    @property
    def tuning_lock_file(self) -> Path:
        """Held shared while a tuning package is built from the job's cache, so prune waits."""
        return self.root / "tuning.lock"

    @property
    def gpu_lock_file(self) -> Path:
        """Shared by every job under the jobs root: an engine start takes it shared, a GPU
        segmenter exclusive, so neither starts on the GPU while the other is using it."""
        return self.root.parent / ".gpu.lock"

    @property
    def images_dir(self) -> Path:
        """One working copy per source image, at `<images_dir>/<image id>`.

        Image paths are part of every engine cache uid, so these paths must never change.
        """
        return self.root / "images"

    @property
    def working_copies_file(self) -> Path:
        # Outside images_dir: an image id may be any relative path, "manifest.json" included.
        return self.root / "working_copies.json"

    @property
    def mask_sets_dir(self) -> Path:
        """One write-once folder per Mask Set version, at `<mask_sets_dir>/<name>/<digest>`.

        Like image paths, a mask folder's path is part of the engine cache uid of the dense nodes.
        """
        return self.root / "masks"

    @property
    def mask_set_records_dir(self) -> Path:
        """Mask Set records (provenance and coverage); the masks are under `mask_sets_dir`."""
        return self.root / "mask_sets"

    @property
    def selections_dir(self) -> Path:
        return self.root / "selections"

    @property
    def inspections_dir(self) -> Path:
        return self.root / "inspections"

    @property
    def scene_assessments_dir(self) -> Path:
        return self.root / "scene_assessments"

    @property
    def evidence_dir(self) -> Path:
        return self.root / "evidence"

    @property
    def trash_dir(self) -> Path:
        """Folders being deleted are renamed here first, so no half-deleted folder is ever left
        at a path the engine reads. Outside `cache_dir`, whose every subfolder is a node type."""
        return self.root / ".trash"

    @property
    def archives_dir(self) -> Path:
        """Each archive's manifest, kept with the job as well as beside the archive."""
        return self.root / "archives"

    @property
    def report_file(self) -> Path:
        return self.root / "report.md"

    @property
    def experiment_records_dir(self) -> Path:
        # Not under experiments_dir: a record store sweeps its folder's temp files, and a run
        # in flight may own temp files under experiments/<id>/.
        return self.root / "experiment_records"


def _canonical_root(jobs_root: Path) -> Path:
    # Image and mask paths under the job are hashed into engine cache uids and must be real
    # paths, so a jobs root reached through a symlink is resolved once, here.
    return jobs_root.resolve()


def make_job_id(now: datetime, name: str | None, data_path: Path) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (name or data_path.name).lower())[:40].strip("-")
    return f"{now:%Y%m%d-%H%M%S}-{slug or 'job'}"


def _apply(record: JobRecord, changes: dict[str, Any]) -> JobRecord:
    return JobRecord.model_validate({**record.model_dump(), **changes})


def _extra_details(details: Mapping[str, Any] | None) -> dict[str, Any]:
    if details and "changes" in details:
        raise ValueError("'changes' is reserved for the record fields an entry changes")
    return dict(details or {})


def _replay(record: JobRecord, entries: list[LedgerEntry]) -> JobRecord:
    for entry in entries[record.ledger_seq :]:
        changes = entry.details.get("changes")
        if changes is None:
            raise LedgerCorruptError(f"ledger entry {entry.seq} has no changes to replay")
        changes = {k: v for k, v in changes.items() if k not in _NOT_REPLAYED}
        record = _apply(record, changes).model_copy(update={"ledger_seq": entry.seq})
    return record


class Job:
    """Aggregate root: the record on disk plus its ledger.

    The ledger is a write-ahead log: each mutation's field changes are in its entry, so a crash
    between the ledger append and the job.json save is repaired by replay on open.
    """

    def __init__(self, record: JobRecord, paths: JobPaths, clock: Clock = utc_now) -> None:
        self._record = record
        self.paths = paths
        self.clock = clock
        self.ledger = Ledger(paths.ledger_file, clock)
        self._lock_owner: int | None = None

    @property
    def record(self) -> JobRecord:
        return self._record

    @property
    def id(self) -> str:
        return self._record.id

    @classmethod
    def create(
        cls,
        jobs_root: Path,
        *,
        prompt: str,
        data_path: Path,
        goals: Sequence[str] = (),
        limits: BudgetLimits | None = None,
        ask_threshold_hours: float | None = None,
        plateau_length: int = 3,
        name: str | None = None,
        clock: Clock = utc_now,
        actor: Actor = "server",
        reason: str = "",
    ) -> Self:
        if isinstance(goals, str):
            raise TypeError("goals must be a sequence of strings, not a single string")
        now = clock()
        record = JobRecord(
            id=make_job_id(now, name, data_path),
            created_at=now,
            prompt=prompt,
            data_path=str(data_path.resolve()),
            goals=tuple(goals),
            budget=Budget(limits=limits or BudgetLimits()),
            ask_threshold_hours=ask_threshold_hours,
            plateau_length=plateau_length,
        )
        root = _canonical_root(jobs_root)
        root.mkdir(parents=True, exist_ok=True)
        base = record.id
        for n in itertools.count(2):
            try:
                # The atomic claim of the id: a job created in the same second takes the next.
                (root / record.id).mkdir()
                break
            except FileExistsError:
                record = record.model_copy(update={"id": f"{base}-{n}"})
        paths = JobPaths(root / record.id)
        job = cls(record, paths, clock)
        details = record.model_dump(mode="json", exclude={"ledger_seq"})
        entry = job.ledger.append(actor, "job.created", reason, details=details)
        job._persist(record.model_copy(update={"ledger_seq": entry.seq}))
        return job

    @classmethod
    def open(
        cls, jobs_root: Path, job_id: str, clock: Clock = utc_now, *, read_only: bool = False
    ) -> Self:
        """`read_only` replays a ledger that is ahead of job.json in memory only, as `open_dir`
        does, for callers that change nothing."""
        if not _JOB_ID.fullmatch(job_id):
            raise ValueError(f"not a job id: {job_id!r}")
        paths = JobPaths(_canonical_root(jobs_root) / job_id)
        text = paths.job_file.read_text(encoding="utf-8")
        record = JobRecord.model_validate_json(text)
        if record.id != job_id:
            raise ValueError(f"{paths.job_file} holds job {record.id!r}, not {job_id!r}")
        return cls._opened(record, paths, clock, read_only=read_only)

    @classmethod
    def open_dir(cls, root: Path, clock: Clock = utc_now, *, read_only: bool = False) -> Self:
        """Open the job in directory `root`, whatever the directory is called.

        For a job directory given by path (the command line, a copied fixture); `open` is the
        way to reopen a job under its jobs root. `read_only` replays a ledger that is ahead of
        job.json in memory only, for callers that must write nothing (a dry run).
        """
        paths = JobPaths(root.resolve())
        record = JobRecord.model_validate_json(paths.job_file.read_text(encoding="utf-8"))
        if not _JOB_ID.fullmatch(record.id):
            raise ValueError(f"{paths.job_file} holds no valid job id: {record.id!r}")
        return cls._opened(record, paths, clock, read_only=read_only)

    @classmethod
    def _opened(
        cls, record: JobRecord, paths: JobPaths, clock: Clock, *, read_only: bool = False
    ) -> Self:
        job = cls(record, paths, clock)
        entries = job.ledger.entries()
        if len(entries) < record.ledger_seq:
            raise LedgerCorruptError(
                f"{paths.ledger_file}: ends at seq {len(entries)}, job.json recorded "
                f"{record.ledger_seq}"
            )
        if len(entries) > record.ledger_seq:
            if read_only:
                job._record = _replay(record, entries)
            else:
                # Under the lock, so this write never lands after a commit's newer one.
                with job.locked():
                    job._persist(_replay(record, job.ledger.entries()))
        return job

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Hold the job's exclusive mutation lock (an flock on `JobPaths.lock_file`).

        Not re-entrant: a second `locked()` on any handle, this one included, blocks. Methods
        that ledger (`_commit`, `log_event`, ...) do not take it, so they are safe inside.
        """
        with self.paths.lock_file.open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self._lock_owner = threading.get_ident()
            try:
                yield
            finally:
                self._lock_owner = None
                fcntl.flock(f, fcntl.LOCK_UN)

    def require_lock(self, what: str) -> None:
        """Raise RuntimeError unless this thread is inside `locked()` on this handle.

        For functions that must run under a lock their caller holds. A per-handle record of the
        owning thread, not a check of the flock itself: it catches a caller that forgot the lock.
        """
        if self._lock_owner != threading.get_ident():
            raise RuntimeError(f"{what} must be called while holding job.locked()")

    def check_current(self) -> None:
        """Raise StaleJobError if another handle has ledgered since this one last did.

        Call before side effects that precede a ledger append, so a stale handle fails before
        it writes files rather than after.
        """
        last = len(self.ledger.entries())
        if last != self._record.ledger_seq:
            raise StaleJobError(
                f"{self.paths.ledger_file}: at seq {last}, this handle is at "
                f"{self._record.ledger_seq}; reopen the job"
            )

    def record_usage(
        self,
        *,
        iterations: int = 0,
        wall_clock: timedelta = timedelta(0),
        gpu_hours: float = 0.0,
        tokens: int = 0,
        images: int = 0,
        reason: str = "",
        details: Mapping[str, Any] | None = None,
        action: str = "usage.recorded",
    ) -> LedgerEntry:
        """Charge usage to the budget; `action` lets an event that spends (a run ending) ledger
        itself and its spend as one entry."""
        spent = BudgetUsage(
            iterations=iterations,
            wall_clock=wall_clock,
            gpu_hours=gpu_hours,
            tokens=tokens,
            images=images,
        )
        budget = self._record.budget.with_usage(spent)
        return self._commit(
            "server",
            action,
            reason,
            {**_extra_details(details), **spent.model_dump(mode="json")},
            budget=budget,
        )

    def log_event(
        self,
        actor: Actor,
        action: str,
        reason: str = "",
        details: Mapping[str, Any] | None = None,
    ) -> LedgerEntry:
        """Ledger something that happened to the job without changing its record.

        Replay applies the entry's empty `changes`, so it is a no-op on reopen.
        """
        return self._commit(actor, action, reason, _extra_details(details))

    def update_budget(self, limits: BudgetLimits, *, actor: Actor, reason: str) -> None:
        details = {
            "previous": self._record.budget.limits.model_dump(mode="json"),
            "new": limits.model_dump(mode="json"),
        }
        budget = self._record.budget.model_copy(update={"limits": limits})
        self._commit(actor, "budget.updated", reason, details, budget=budget)

    def record_approval(self, approval: Approval, *, reason: str) -> None:
        """Record a general approval; one to start an experiment is refused here.

        Experiment approvals answer a ledgered request and withdraw on decline, so they go
        through `experiments.record_approval_decision`, which checks both.
        """
        if approval.experiment is not None:
            raise ValueError(
                "an approval to start an experiment is recorded with "
                "experiments.record_approval_decision"
            )
        self._record_experiment_approval(approval, reason=reason)

    def _record_experiment_approval(self, approval: Approval, *, reason: str) -> None:
        # Also the general path; called directly only by experiments.record_approval_decision.
        actor: Actor = "user" if approval.source == "user (elicited)" else "agent"
        approvals = (*self._record.approvals, approval)
        self._commit(
            actor,
            "approval.recorded",
            reason,
            approval.model_dump(mode="json"),
            approvals=approvals,
        )

    def _commit(
        self, actor: Actor, action: str, reason: str, details: dict[str, Any], **changes: Any
    ) -> LedgerEntry:
        candidate = _apply(self._record, changes)  # validate before anything is written
        applied = candidate.model_dump(mode="json", include=set(changes))
        entry = self.ledger.append(
            actor,
            action,
            reason,
            {**details, "changes": applied},
            expected_seq=self._record.ledger_seq,
        )
        self._persist(candidate.model_copy(update={"ledger_seq": entry.seq}))
        return entry

    def _persist(self, record: JobRecord) -> None:
        # A temp file of its own: two writers sharing one name could rename each other's.
        fd, name = tempfile.mkstemp(prefix=".job-", suffix=".tmp", dir=self.paths.root)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(record.model_dump_json(indent=2))
                f.flush()
                os.fsync(f.fileno())
            os.replace(name, self.paths.job_file)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise
        self._record = record
