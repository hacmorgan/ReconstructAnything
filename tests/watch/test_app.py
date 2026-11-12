"""The watch loop: when it exits, what it keeps on screen, and which job it picks by default."""

import io
from datetime import UTC, datetime, timedelta

import pytest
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


def test_exits_after_linger_when_job_ends(ended_job, fake_time, console):
    code = watch(ended_job.paths.root, fake_time, console, linger_seconds=5.0)
    assert code == 0
    assert sum(fake_time.slept) >= 5.0
    assert "job" in console.file.getvalue()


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
    assert default_job(root) == newer.paths.root


def test_default_job_none_when_nothing_open(tmp_path, capture):
    root = tmp_path / "none"
    assert default_job(root) is None
    job = Job.create(root, prompt="a", data_path=capture)
    end_job(job, best=None, outcome="satisfied", reason="done")
    assert default_job(root) is None


def test_default_job_skips_a_job_whose_ledger_cannot_be_read(tmp_path, capture):
    root = tmp_path / "torn"
    job = Job.create(root, prompt="a", data_path=capture)
    with job.paths.ledger_file.open("a") as f:
        f.write('{"seq": ')
    assert default_job(root) is None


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
