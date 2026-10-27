from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from reconstruct_anything.job.ledger import (
    JobStateError,
    Ledger,
    LedgerCorruptError,
    StaleJobError,
)


class StepClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=UTC)

    def __call__(self) -> datetime:
        self.now += timedelta(seconds=1)
        return self.now


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path / "ledger.jsonl", clock=StepClock())


def test_missing_file_reads_as_empty(ledger: Ledger) -> None:
    assert ledger.entries() == []


def test_entries_are_numbered_timestamped_and_kept_in_order(ledger: Ledger) -> None:
    ledger.append("server", "job.created")
    ledger.append("agent", "budget.updated", reason="more time", details={"gpu": 2})

    first, second = ledger.entries()
    assert (first.seq, second.seq) == (1, 2)
    assert first.timestamp < second.timestamp
    assert (second.actor, second.action) == ("agent", "budget.updated")
    assert second.reason == "more time"
    assert second.details == {"gpu": 2}


def test_agent_actions_require_a_reason(ledger: Ledger) -> None:
    with pytest.raises(ValueError, match="reason"):
        ledger.append("agent", "budget.updated")
    assert ledger.entries() == []


def test_appends_survive_reopening(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    Ledger(path).append("server", "a")
    Ledger(path).append("server", "b")
    assert [e.seq for e in Ledger(path).entries()] == [1, 2]


def _tamper(path: Path, edit: Callable[[list[str]], list[str]]) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join(edit(lines)) + "\n")


@pytest.mark.parametrize(
    "edit",
    [
        lambda lines: [lines[0], lines[2]],  # gap
        lambda lines: [lines[0], lines[0], lines[1]],  # duplicate
        lambda lines: [lines[1], lines[0], lines[2]],  # out of order
        lambda lines: lines[1:],  # deleted head
    ],
    ids=["gap", "duplicate", "out-of-order", "deleted-head"],
)
def test_tampering_is_detected_on_read_and_append(
    ledger: Ledger, edit: Callable[[list[str]], list[str]]
) -> None:
    for action in ("a", "b", "c"):
        ledger.append("server", action)
    _tamper(ledger.path, edit)

    with pytest.raises(LedgerCorruptError):
        ledger.entries()
    with pytest.raises(LedgerCorruptError):
        ledger.append("server", "d")


def test_garbage_line_is_reported_as_corruption(ledger: Ledger) -> None:
    ledger.append("server", "a")
    with ledger.path.open("a") as f:
        f.write("not json\n")
    with pytest.raises(LedgerCorruptError):
        ledger.entries()


def test_unicode_line_separators_do_not_split_entries(ledger: Ledger) -> None:
    ledger.append("agent", "a", reason="x\u2028y\x85z\u2029", details={"k": "\u2028"})
    ledger.append("server", "b")

    first, second = ledger.entries()
    assert first.reason == "x\u2028y\x85z\u2029"
    assert second.seq == 2


def test_interrupted_final_write_is_reported_distinctly(ledger: Ledger) -> None:
    ledger.append("server", "a")
    ledger.path.write_text(ledger.path.read_text().rstrip("\n"))

    with pytest.raises(LedgerCorruptError, match="incomplete final entry"):
        ledger.entries()


def test_expected_seq_guards_against_stale_writers(ledger: Ledger) -> None:
    ledger.append("server", "a", expected_seq=0)
    with pytest.raises(StaleJobError, match="expected 0"):
        ledger.append("server", "b", expected_seq=0)
    assert [e.seq for e in ledger.entries()] == [1]


def test_stale_and_corrupt_are_distinct_job_state_errors() -> None:
    assert issubclass(StaleJobError, JobStateError)
    assert issubclass(LedgerCorruptError, JobStateError)
    assert not issubclass(StaleJobError, LedgerCorruptError)
