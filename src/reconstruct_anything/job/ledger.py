import os
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

Actor = Literal["agent", "user", "server"]
Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


class JobStateError(Exception):
    """A job's files cannot be trusted as they stand, or this handle is out of date."""


class LedgerCorruptError(JobStateError):
    """The ledger file no longer reads as an unbroken, in-order sequence of entries."""


class StaleJobError(JobStateError):
    """This Job handle is behind its ledger: another handle has written since it was opened."""


class LedgerEntry(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

    seq: int
    timestamp: datetime
    actor: Actor
    action: str
    reason: str = ""
    details: dict[str, Any] = {}

    @model_validator(mode="after")
    def _agent_gives_reason(self) -> "LedgerEntry":
        if self.actor == "agent" and not self.reason.strip():
            raise ValueError("agent actions need a stated reason")
        return self


class Ledger:
    """Append-only JSON Lines record of every change to a job.

    The API offers append and read only; read verifies that sequence numbers run 1, 2, 3...
    """

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self.path = path
        self._clock = clock

    def entries(self) -> list[LedgerEntry]:
        if not self.path.exists():
            return []
        entries: list[LedgerEntry] = []
        # newline="\n": JSON may hold raw U+2028/U+0085, which str.splitlines would split on
        with self.path.open(encoding="utf-8", newline="\n") as f:
            for number, line in enumerate(f, start=1):
                self._read_line(entries, number, line)
        return entries

    def _read_line(self, entries: list[LedgerEntry], number: int, line: str) -> None:
        if not line.endswith("\n"):
            raise LedgerCorruptError(
                f"{self.path}:{number}: incomplete final entry (interrupted write)"
            )
        try:
            entry = LedgerEntry.model_validate_json(line)
        except ValidationError as exc:
            raise LedgerCorruptError(f"{self.path}:{number}: unreadable entry") from exc
        if entry.seq != len(entries) + 1:
            raise LedgerCorruptError(
                f"{self.path}:{number}: expected seq {len(entries) + 1}, found {entry.seq}"
            )
        entries.append(entry)

    def append(
        self,
        actor: Actor,
        action: str,
        reason: str = "",
        details: dict[str, Any] | None = None,
        expected_seq: int | None = None,
    ) -> LedgerEntry:
        """Append an entry; with expected_seq, refuse unless that is the current last seq."""
        last = len(self.entries())
        if expected_seq is not None and last != expected_seq:
            raise StaleJobError(
                f"{self.path}: at seq {last}, caller expected {expected_seq}; reopen the job"
            )
        entry = LedgerEntry(
            seq=last + 1,
            timestamp=self._clock(),
            actor=actor,
            action=action,
            reason=reason,
            details=details or {},
        )
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(entry.model_dump_json() + "\n")
            f.flush()
            os.fsync(f.fileno())
        return entry
