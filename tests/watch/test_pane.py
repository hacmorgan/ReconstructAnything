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
