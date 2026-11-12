"""The watch loop: when it exits, what it keeps on screen, and which job it picks by default."""

import io
import os
import time
from datetime import UTC, datetime, timedelta

import pytest
from experiment_helpers import lock_is_free, tree_digest
from rich.console import Console

from reconstruct_anything.job import Job
from reconstruct_anything.storage.prune import end_job
from reconstruct_anything.watch import app
from reconstruct_anything.watch.app import default_job, run_watch, server_alive


class FakeTime:
    def __init__(self) -> None:
        self.now = 1000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


@pytest.fixture
def fake_time() -> FakeTime:
    return FakeTime()


@pytest.fixture(autouse=True)
def no_gpu(monkeypatch):
    monkeypatch.setattr(app, "read_gpu", lambda: None)


@pytest.fixture
def console() -> Console:
    return Console(file=io.StringIO(), force_terminal=True, width=100, height=30)


@pytest.fixture
def fresh_job(job):
    return job


@pytest.fixture
def ended_job(job):
    end_job(job, best=None, outcome="satisfied", reason="done")
    return job


def watch(job_dir, fake_time, console, **kwargs):
    kwargs.setdefault("server_pid", None)
    return run_watch(
        job_dir, clock=fake_time.clock, sleep=fake_time.sleep, console=console, **kwargs
    )


def test_exits_after_linger_when_the_job_ends_while_watched(fresh_job, fake_time, console):
    def sleep(seconds):
        if not fake_time.slept:
            end_job(fresh_job, best=None, outcome="satisfied", reason="done")
        fake_time.sleep(seconds)

    code = run_watch(
        fresh_job.paths.root,
        server_pid=None,
        clock=fake_time.clock,
        sleep=sleep,
        console=console,
        linger_seconds=5.0,
    )
    assert code == 0
    assert 5.0 <= sum(fake_time.slept) <= 7.0
    assert "job ended" in console.file.getvalue()


def test_an_already_ended_job_exits_at_once(ended_job, fake_time, console):
    assert watch(ended_job.paths.root, fake_time, console, linger_seconds=5.0) == 0
    assert fake_time.slept == []
    assert console.file.getvalue() == ""


def test_exits_when_server_pid_is_gone(fresh_job, fake_time, console, monkeypatch):
    monkeypatch.setattr(app, "server_alive", lambda pid: False)
    assert watch(fresh_job.paths.root, fake_time, console, server_pid=999999) == 0
    assert fake_time.slept == []


def test_a_gone_server_never_enters_the_alternate_screen(
    fresh_job, fake_time, console, monkeypatch
):
    monkeypatch.setattr(app, "server_alive", lambda pid: False)
    assert watch(fresh_job.paths.root, fake_time, console, server_pid=999999) == 0
    assert console.file.getvalue() == ""


def test_keeps_running_while_server_is_alive(fresh_job, fake_time, console, monkeypatch):
    alive = iter([True, True, True, False])
    monkeypatch.setattr(app, "server_alive", lambda pid: next(alive))
    assert watch(fresh_job.paths.root, fake_time, console, server_pid=1) == 0
    assert len(fake_time.slept) == 2


def test_waits_while_the_first_snapshot_is_unavailable(tmp_path, fake_time, console):
    # Unknown jobs are refused by the command line; the loop itself keeps retrying.
    interrupted = []

    def sleep(seconds):
        interrupted.append(seconds)
        if len(interrupted) == 3:
            raise KeyboardInterrupt

    code = run_watch(
        tmp_path / "nope", server_pid=None, clock=fake_time.clock, sleep=sleep, console=console
    )
    assert code == 130
    assert "waiting for nope" in console.file.getvalue()


def test_unreadable_tick_keeps_last_frame(fresh_job, fake_time, console):
    ticks = []

    def sleep(seconds):
        ticks.append(seconds)
        if len(ticks) == 1:
            fresh_job.paths.job_file.write_text("")
        if len(ticks) == 3:
            raise KeyboardInterrupt

    code = run_watch(
        fresh_job.paths.root,
        server_pid=None,
        clock=fake_time.clock,
        sleep=sleep,
        console=console,
    )
    assert code == 130
    assert len(ticks) == 3
    assert "waiting for" not in console.file.getvalue()


def test_repeated_failures_mark_the_last_frame_stale_until_a_read_works(
    fresh_job, fake_time, console
):
    good = fresh_job.paths.job_file.read_bytes()
    marks: dict[int, int] = {}

    def sleep(seconds):
        fake_time.sleep(seconds)
        tick = len(fake_time.slept)
        marks[tick] = len(console.file.getvalue())
        if tick == 1:
            fresh_job.paths.job_file.write_text("")
        if tick == 5:
            fresh_job.paths.job_file.write_bytes(good)
        if tick == 6:
            raise KeyboardInterrupt

    code = run_watch(
        fresh_job.paths.root, server_pid=None, clock=fake_time.clock, sleep=sleep, console=console
    )
    out = console.file.getvalue()
    assert code == 130
    # Ticks 2 and 3 fail quietly; the third failure in a row (tick 4) says so.
    assert "stale" not in out[: marks[3]]
    assert "stale: reading failed for 2s" in out[marks[3] : marks[4]]
    assert "JSONDecodeError" in out or "ValidationError" in out
    assert "stale" not in out[marks[5] :]
    assert fresh_job.id in out[marks[5] :]


def test_ctrl_c_returns_130(fresh_job, fake_time, console):
    def sleep(seconds):
        raise KeyboardInterrupt

    code = run_watch(
        fresh_job.paths.root, server_pid=None, clock=fake_time.clock, sleep=sleep, console=console
    )
    assert code == 130


def test_gpu_is_read_at_most_every_two_seconds(fresh_job, fake_time, console, monkeypatch):
    reads = []
    monkeypatch.setattr(app, "read_gpu", lambda: reads.append(fake_time.now))
    ticks = []

    def sleep(seconds):
        ticks.append(seconds)
        fake_time.now += 0.5
        if len(ticks) == 8:
            raise KeyboardInterrupt

    run_watch(
        fresh_job.paths.root, server_pid=None, clock=fake_time.clock, sleep=sleep, console=console
    )
    assert all(b - a >= 2.0 for a, b in zip(reads, reads[1:], strict=False))
    assert 2 <= len(reads) <= 3


def test_default_job_picks_newest_open_job(tmp_path, capture):
    root = tmp_path / "many"
    t0 = datetime(2026, 10, 1, tzinfo=UTC)
    older = Job.create(root, prompt="a", data_path=capture, clock=lambda: t0)
    newer = Job.create(root, prompt="b", data_path=capture, clock=lambda: t0 + timedelta(hours=2))
    newest = Job.create(root, prompt="c", data_path=capture, clock=lambda: t0 + timedelta(hours=3))
    end_job(newest, best=None, outcome="satisfied", reason="done")
    assert older.id != newer.id
    assert default_job(root) == (newer.paths.root, 0)


def test_default_job_none_when_nothing_open(tmp_path, capture):
    root = tmp_path / "none"
    assert default_job(root) == (None, 0)
    job = Job.create(root, prompt="a", data_path=capture)
    end_job(job, best=None, outcome="satisfied", reason="done")
    assert default_job(root) == (None, 0)


def test_default_job_skips_a_job_whose_ledger_cannot_be_read(tmp_path, capture):
    root = tmp_path / "torn"
    job = Job.create(root, prompt="a", data_path=capture)
    with job.paths.ledger_file.open("a") as f:
        f.write('{"seq": ')
    assert default_job(root) == (None, 1)


def test_watching_a_live_run_writes_nothing_and_takes_no_lock(running_job, fake_time, console):
    root = running_job.job.paths.root
    before = _settled_digest(root)
    own_locks = _locks_held_by_this_process()
    held_while_watching = []

    def sleep(seconds):
        held_while_watching.append(_locks_held_by_this_process())
        fake_time.sleep(seconds)
        if len(fake_time.slept) == 3:
            raise KeyboardInterrupt

    code = run_watch(root, server_pid=None, clock=fake_time.clock, sleep=sleep, console=console)
    assert code == 130
    assert "experiment" in console.file.getvalue()
    assert tree_digest(root) == before
    assert all(held == own_locks for held in held_while_watching)
    assert lock_is_free(running_job.job.paths.run_lock_file) is running_job.lock_was_free


def _settled_digest(root):
    """The tree's digest once the fake engine has finished starting its node (it opens the node's
    log and writes to it just after the node reads as running)."""
    previous = tree_digest(root)
    for _ in range(50):
        time.sleep(0.1)
        current = tree_digest(root)
        if current == previous:
            return current
        previous = current
    raise AssertionError("the run's files never settled")


def _locks_held_by_this_process() -> list[str]:
    pid = str(os.getpid())
    with open("/proc/locks") as locks:
        fields = [[f for f in line.split() if f != "->"] for line in locks]
    return [" ".join(f) for f in fields if f[4] == pid]


def test_server_alive_for_this_process_and_a_gone_one():
    import os
    import subprocess

    assert server_alive(os.getpid())
    child = subprocess.Popen(["true"])
    child.wait()
    assert not server_alive(child.pid)


def test_server_alive_false_for_a_zombie():
    import subprocess

    child = subprocess.Popen(["true"])
    import time

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        from reconstruct_anything.experiments._procs import proc_stat

        stat = proc_stat(child.pid)
        if stat is not None and stat.state == "Z":
            break
        time.sleep(0.02)
    assert not server_alive(child.pid)
    child.wait()
