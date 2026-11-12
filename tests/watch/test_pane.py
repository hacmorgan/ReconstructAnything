import errno
import fcntl
import logging
import os
import sys
import threading
import time
from pathlib import Path

from reconstruct_anything.watch.pane import PANE_MARK, PaneHost, watch_command
from reconstruct_anything.watch.tmux import Tmux


def stub(job_id: str) -> list[str]:
    # The job id rides along as sh's $0, so the pane's start command names the job.
    return ["sh", "-c", "sleep 600", job_id]


def host(server, tmp_path: Path) -> PaneHost:
    return PaneHost(server.tmux(), server.caller, stub, lock_dir=tmp_path)


def ours(server) -> list[dict[str, str]]:
    return [p for p in server.panes() if p[PANE_MARK] == str(os.getpid())]


def test_show_opens_one_pane_beside_the_caller_without_focus(tmux_server, tmp_path):
    host(tmux_server, tmp_path).show("job-a")

    panes = tmux_server.panes()
    assert len(panes) == 2
    active = [p["pane_id"] for p in panes if p["pane_active"] == "1"]
    assert active == [tmux_server.caller]
    (new,) = ours(tmux_server)
    assert new["pane_id"] != tmux_server.caller
    assert new["@reconstruct-anything-job"] == "job-a"
    assert "job-a" in new["pane_start_command"]
    assert new["pane_current_path"] == str(tmux_server.cwd)


def test_show_twice_same_job_keeps_one_pane(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    pane_host.show("job-a")

    assert len(tmux_server.panes()) == 2
    (again,) = ours(tmux_server)
    assert again["pane_id"] == first["pane_id"]
    assert again["pane_pid"] == first["pane_pid"]


def test_show_other_job_respawns_same_pane(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    pane_host.show("job-b")

    assert len(tmux_server.panes()) == 2
    (second,) = ours(tmux_server)
    assert second["pane_id"] == first["pane_id"]
    assert second["pane_pid"] != first["pane_pid"]
    assert "job-b" in second["pane_start_command"]
    assert second["@reconstruct-anything-job"] == "job-b"


def test_user_closed_pane_is_reopened(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    tmux_server("kill-pane", "-t", first["pane_id"])

    pane_host.show("job-a")

    assert len(tmux_server.panes()) == 2
    (second,) = ours(tmux_server)
    assert second["pane_id"] != first["pane_id"]


def test_close_kills_our_pane(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    pane_host.close()

    assert [p["pane_id"] for p in tmux_server.panes()] == [tmux_server.caller]


def end_viewer_keeping_the_pane(server, pane: dict[str, str]) -> None:
    server("set-option", "-p", "-t", pane["pane_id"], "remain-on-exit", "on")
    os.kill(int(pane["pane_pid"]), 15)
    for _ in range(200):
        if ours(server)[0]["pane_dead"] == "1":
            return
        time.sleep(0.01)
    raise AssertionError("the viewer did not exit")


def test_dead_pane_is_respawned_in_place(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    end_viewer_keeping_the_pane(tmux_server, first)

    pane_host.show("job-a")

    assert len(tmux_server.panes()) == 2
    (again,) = ours(tmux_server)
    assert again["pane_id"] == first["pane_id"]
    assert again["pane_dead"] == "0"


def test_dead_pane_shows_the_next_job(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    end_viewer_keeping_the_pane(tmux_server, first)

    pane_host.show("job-b")

    (again,) = ours(tmux_server)
    assert again["pane_id"] == first["pane_id"]
    assert again["pane_dead"] == "0"
    assert again["@reconstruct-anything-job"] == "job-b"


def test_close_kills_a_dead_marked_pane(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (first,) = ours(tmux_server)
    end_viewer_keeping_the_pane(tmux_server, first)

    pane_host.close()

    assert [p["pane_id"] for p in tmux_server.panes()] == [tmux_server.caller]


def test_unmarked_pane_is_never_killed(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (pane,) = ours(tmux_server)
    tmux_server("set-option", "-p", "-u", "-t", pane["pane_id"], PANE_MARK)

    pane_host.close()

    assert pane["pane_id"] in [p["pane_id"] for p in tmux_server.panes()]


def test_pane_marked_by_another_server_is_never_killed(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    pane_host.show("job-a")
    (pane,) = ours(tmux_server)
    tmux_server("set-option", "-p", "-t", pane["pane_id"], PANE_MARK, "1")

    pane_host.close()

    assert pane["pane_id"] in [p["pane_id"] for p in tmux_server.panes()]


def test_zoomed_window_gets_no_pane(tmux_server, tmp_path):
    tmux_server("split-window", "-d", "-t", tmux_server.caller, "sleep", "600")
    tmux_server("resize-pane", "-Z", "-t", tmux_server.caller)

    host(tmux_server, tmp_path).show("job-a")

    assert len(tmux_server.panes()) == 2
    assert ours(tmux_server) == []
    assert (
        tmux_server("display-message", "-p", "-t", tmux_server.caller, "#{window_zoomed_flag}")
        == "1"
    )


def test_gone_caller_gets_no_pane(tmux_server, tmp_path):
    PaneHost(tmux_server.tmux(), "%999", stub, lock_dir=tmp_path).show("job-a")

    assert len(tmux_server.panes()) == 1


def test_parallel_shows_open_one_pane(tmux_server, tmp_path):
    pane_host = host(tmux_server, tmp_path)
    threads = [threading.Thread(target=pane_host.show, args=("job-a",)) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(tmux_server.panes()) == 2
    assert len(ours(tmux_server)) == 1


def test_hung_tmux_gives_no_pane_and_no_error(tmp_path):
    script = tmp_path / "tmux"
    script.write_text("#!/bin/sh\nexec sleep 10\n")
    script.chmod(0o755)
    tmux = Tmux(
        socket=None, server_args=("-L", "ra-test-hung"), timeout=0.3, executable=str(script)
    )
    pane_host = PaneHost(tmux, "%0", stub, lock_dir=tmp_path)

    started = time.monotonic()
    pane_host.show("job-a")
    pane_host.close()

    assert time.monotonic() - started < 3


def test_tmux_result_reports_gone_and_timeout(tmux_server, tmp_path):
    tmux = tmux_server.tmux()
    deadline = time.monotonic() + 5
    found = tmux.run(
        "display-message", "-p", "-t", tmux_server.caller, "#{pane_id}", deadline=deadline
    )
    assert found.ok and found.stdout.strip() == tmux_server.caller

    missing = tmux.run("kill-pane", "-t", "%999", deadline=deadline)
    assert not missing.ok and missing.gone and not missing.timed_out

    no_server = Tmux(socket=None, server_args=("-L", "ra-test-absent-server"))
    absent = no_server.run("list-panes", deadline=deadline)
    assert not absent.ok and absent.gone

    spent = tmux.run("list-panes", deadline=time.monotonic() - 1)
    assert not spent.ok and spent.timed_out and not spent.gone


def test_from_environment_without_tmux_is_none():
    assert PaneHost.from_environment(stub, environ={}, pid=os.getpid()) is None
    assert PaneHost.from_environment(stub, environ={"TMUX": "/x,1,0"}, pid=os.getpid()) is None


def environ_for(server, tmp_path: Path) -> dict[str, str]:
    return {
        "TMUX": f"{server.socket},1,0",
        "TMUX_PANE": server.caller,
        "XDG_RUNTIME_DIR": str(tmp_path),
    }


def test_from_environment_with_foreign_tmux_pane_is_none(tmux_server, tmp_path):
    environ = environ_for(tmux_server, tmp_path)

    assert PaneHost.from_environment(stub, environ=environ, pid=os.getpid()) is None


def test_from_environment_inside_the_pane_builds_a_working_host(tmux_server, tmp_path):
    pane_pid = int(tmux_server("display-message", "-p", "-t", tmux_server.caller, "#{pane_pid}"))
    environ = environ_for(tmux_server, tmp_path)

    pane_host = PaneHost.from_environment(stub, environ=environ, pid=pane_pid)

    assert pane_host is not None
    pane_host.show("job-a")
    assert len(tmux_server.panes()) == 2
    assert list(tmp_path.glob("pane-*.lock"))


def test_from_environment_with_gone_pane_is_none(tmux_server, tmp_path):
    environ = {**environ_for(tmux_server, tmp_path), "TMUX_PANE": "%999"}

    assert PaneHost.from_environment(stub, environ=environ, pid=os.getpid()) is None


def test_watch_command_runs_this_environments_cli(tmp_path):
    command = watch_command(tmp_path / "jobs", None)("job-a")

    assert command == [
        str(Path(sys.executable).parent / "reconstruct-anything"),
        "watch",
        "--job",
        str(tmp_path / "jobs" / "job-a"),
        "--server-pid",
        str(os.getpid()),
    ]


def test_watch_command_passes_the_config(tmp_path):
    config = tmp_path / "config.toml"
    command = watch_command(tmp_path / "jobs", config)("job-a")

    assert command[1:4] == ["--config", str(config), "watch"]


def test_too_little_time_left_gives_up_before_a_split(tmux_server, tmp_path, caplog):
    # Under the tmux per-call timeout a split could act without answering, leaving a pane
    # without its mark.
    tight = PaneHost(
        tmux_server.tmux(), tmux_server.caller, stub, lock_dir=tmp_path, deadline_seconds=1.0
    )
    object.__setattr__(tight._tmux, "timeout", 5.0)
    with caplog.at_level("WARNING"):
        tight.show("job-a")
    assert len(tmux_server.panes()) == 1
    assert "too little time" in caplog.text


def test_too_little_time_left_gives_up_before_a_respawn(tmux_server, tmp_path, caplog):
    host(tmux_server, tmp_path).show("job-a")
    (first,) = ours(tmux_server)
    tight = PaneHost(
        tmux_server.tmux(), tmux_server.caller, stub, lock_dir=tmp_path, deadline_seconds=1.0
    )
    object.__setattr__(tight._tmux, "timeout", 5.0)
    with caplog.at_level("WARNING"):
        tight.show("job-b")
    (still,) = ours(tmux_server)
    assert still["pane_pid"] == first["pane_pid"]
    assert "job-b" in caplog.text


def fake_tmux(tmp_path: Path, split: str) -> Tmux:
    """A tmux that describes a caller pane, lists no panes, and answers `split-window` with
    `split` (a shell snippet)."""
    script = tmp_path / "tmux"
    script.write_text(
        "#!/bin/sh\n"
        'for arg in "$@"; do\n'
        "  case $arg in\n"
        f'    display-message) echo "%0 @0 0 {os.getpid()}"; exit 0;;\n'
        "    list-panes) exit 0;;\n"
        f"    split-window) {split};;\n"
        "  esac\n"
        "done\n"
    )
    script.chmod(0o755)
    return Tmux(
        socket=None, server_args=("-L", "ra-test-fake"), timeout=0.3, executable=str(script)
    )


def test_a_split_that_times_out_is_logged_as_possibly_opened(tmp_path, caplog):
    pane_host = PaneHost(fake_tmux(tmp_path, "exec sleep 10"), "%0", stub, lock_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        pane_host.show("job-a")
    assert "a pane may have opened" in caplog.text


def test_a_refused_split_is_logged_and_never_raised(tmp_path, caplog):
    tmux = fake_tmux(tmp_path, "echo 'no space for new pane' >&2; exit 1")
    pane_host = PaneHost(tmux, "%0", stub, lock_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        pane_host.show("job-a")
    assert "could not open the pane (no space for new pane)" in caplog.text


def test_an_unusable_lock_directory_gives_no_pane(tmux_server, tmp_path, caplog):
    pane_host = PaneHost(
        tmux_server.tmux(), tmux_server.caller, stub, lock_dir=tmp_path / "missing"
    )
    with caplog.at_level(logging.WARNING):
        pane_host.show("job-a")
    assert len(tmux_server.panes()) == 1
    assert "could not open the lock" in caplog.text


def test_a_lock_held_past_the_deadline_gives_no_second_pane(tmux_server, tmp_path, caplog):
    host(tmux_server, tmp_path).show("job-a")
    (lock,) = tmp_path.glob("pane-*.lock")
    descriptor = os.open(lock, os.O_RDWR)
    fcntl.flock(descriptor, fcntl.LOCK_EX)
    try:
        impatient = PaneHost(
            tmux_server.tmux(), tmux_server.caller, stub, lock_dir=tmp_path, deadline_seconds=0.5
        )
        with caplog.at_level(logging.WARNING):
            impatient.show("job-b")
    finally:
        os.close(descriptor)
    assert "held" in caplog.text and "too long" in caplog.text
    (still,) = ours(tmux_server)
    assert "job-a" in still["pane_start_command"]


def test_an_unexpected_lock_error_gives_no_pane(tmux_server, tmp_path, monkeypatch, caplog):
    def broken(descriptor, operation):
        raise OSError(errno.EIO, "disk on fire")

    monkeypatch.setattr(fcntl, "flock", broken)
    with caplog.at_level(logging.WARNING):
        host(tmux_server, tmp_path).show("job-a")
    assert len(tmux_server.panes()) == 1
    assert "could not lock" in caplog.text


def test_from_environment_with_unreachable_tmux_is_none(tmp_path):
    environ = {"TMUX": f"{tmp_path}/ra-test-nobody,1,0", "TMUX_PANE": "%0"}
    assert PaneHost.from_environment(stub, environ=environ, pid=os.getpid()) is None


def test_tmux_failures_are_classified(tmp_path):
    def failing(stderr: str) -> Tmux:
        script = tmp_path / "tmux"
        script.write_text(f"#!/bin/sh\necho '{stderr}' >&2\nexit 1\n")
        script.chmod(0o755)
        return Tmux(server_args=("-L", "ra-test-fake"), executable=str(script))

    def ask(tmux: Tmux):
        return tmux.run("list-panes", deadline=time.monotonic() + 5)

    refused = ask(failing("error connecting to /tmp/x (Connection refused)"))
    assert refused.gone and not refused.ok
    denied = ask(failing("error connecting to /tmp/x (Permission denied)"))
    assert not denied.gone and "Permission denied" in denied.error
    assert ask(failing("no server running on /tmp/x")).gone
    assert not ask(failing("some other failure")).gone

    missing = ask(Tmux(server_args=("-L", "ra-test-fake"), executable=str(tmp_path / "absent")))
    assert not missing.ok and not missing.gone and not missing.timed_out and missing.error
