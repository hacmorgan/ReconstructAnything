import shutil
from pathlib import Path

import pytest
from pruning_job import COMMITTED

from reconstruct_anything.cli import main
from reconstruct_anything.job import Job
from reconstruct_anything.storage.retention import retention


@pytest.fixture
def job_dir(tmp_path: Path) -> Path:
    # A copy: the committed fixture must stay as it is.
    return Path(shutil.copytree(COMMITTED, tmp_path / "job_with_experiments"))


def _files(root: Path) -> list[Path]:
    return sorted(root.rglob("*"))


def test_the_dry_run_lists_items_and_sizes_and_deletes_nothing(
    job_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _files(job_dir)

    assert main(["prune", "--dry-run", "--job", str(job_dir)]) == 0

    out = capsys.readouterr().out
    assert "experiments to prune to evidence-only: 3" in out
    assert "cache folders to delete: 2 (16.4 KB)" in out
    assert "cache/DepthMap/" in out and "(for 2, 4)" in out
    assert "nothing deleted" in out
    assert _files(job_dir) == before
    assert main(["prune", "--job", str(job_dir)]) == 0  # a dry run by default
    assert _files(job_dir) == before


def test_apply_prunes_and_ledgers_as_the_user(
    job_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["prune", "--apply", "--job", str(job_dir), "--reason", "disk is full"]) == 0
    assert "freed 16.4 KB" in capsys.readouterr().out
    job = Job.open_dir(job_dir)
    assert retention(job).pruned == (3,)
    entry = job.ledger.entries()[-1]
    assert (entry.actor, entry.reason, entry.details["auto"]) == ("user", "disk is full", False)


def test_pin_unpin_and_refusals_exit_non_zero(
    job_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["pin", "--job", str(job_dir), "2", "--reason", "keep"]) == 0
    assert main(["prune", "--job", str(job_dir), "--experiment", "2"]) == 2
    assert "pinned" in capsys.readouterr().err
    assert main(["unpin", "--job", str(job_dir), "2", "--reason", "done"]) == 0
    assert main(["archive", "--job", str(job_dir), "--reason", "cold"]) == 2
    assert "has not ended" in capsys.readouterr().err


def test_a_job_is_found_by_id_under_the_configured_hot_root(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hot = tmp_path / "hot"
    job_id = Job.open_dir(COMMITTED).id
    shutil.copytree(COMMITTED, hot / "jobs" / job_id)
    config = tmp_path / "config.toml"
    config.write_text(f'[storage]\nhot_root = "{hot}"\nfree_space_floor = 0\n')

    assert main(["--config", str(config), "usage", "--job", job_id]) == 0
    assert f"job {job_id}:" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="no job"):
        main(["--config", str(config), "usage", "--job", "nothing-here"])


def test_read_only_commands_never_rewrite_job_json(
    job_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    before = (job_dir / "job.json").read_bytes()
    Job.open_dir(job_dir).log_event("user", "note", "a later entry")
    (job_dir / "job.json").write_bytes(before)  # the ledger is now ahead of job.json

    assert main(["prune", "--dry-run", "--job", str(job_dir)]) == 0
    assert main(["usage", "--job", str(job_dir)]) == 0
    assert main(["archive", "--dry-run", "--job", str(job_dir)]) == 0

    assert (job_dir / "job.json").read_bytes() == before
    assert not (job_dir / ".lock").exists()


def test_an_os_error_is_reported_without_a_traceback(
    job_dir: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from reconstruct_anything import cli

    def full(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(cli, "restore_job", full)
    assert main(["restore", "--job", str(job_dir)]) == 2
    assert "No space left" in capsys.readouterr().err


@pytest.mark.parametrize("before", [True, False])
def test_serve_takes_config_before_or_after_the_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before: bool
) -> None:
    import reconstruct_anything.mcp as mcp_package

    served = []
    monkeypatch.setattr(mcp_package, "serve", lambda config, jobs_root: served.append(config) or 0)
    config = tmp_path / "config.toml"
    argv = ["--config", str(config), "serve"] if before else ["serve", "--config", str(config)]

    assert main(argv) == 0
    assert served == [config]


def test_cli_watch_parses_job_and_server_pid(monkeypatch, job_dir):
    seen = {}

    def fake_run_watch(path, *, server_pid, **kwargs):
        seen.update(path=path, server_pid=server_pid)
        return 0

    monkeypatch.setattr("reconstruct_anything.watch.app.run_watch", fake_run_watch)
    assert main(["watch", "--job", str(job_dir), "--server-pid", "123"]) == 0
    assert seen == {"path": job_dir, "server_pid": 123}


def test_cli_watch_accepts_config_after_the_subcommand(monkeypatch, job_dir, tmp_path):
    monkeypatch.setattr(
        "reconstruct_anything.watch.app.run_watch", lambda path, *, server_pid, **kw: 0
    )
    assert main(["watch", "--config", str(tmp_path / "c.toml"), "--job", str(job_dir)]) == 0


def test_cli_watch_unknown_job_is_one_on_stderr(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("reconstruct_anything.watch.app.run_watch", lambda *a, **k: 0)
    assert main(["watch", "--job", "nope", "--config", str(_config(tmp_path))]) == 1
    assert "nope" in capsys.readouterr().err


def test_cli_watch_without_job_and_no_open_job_is_one(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr("reconstruct_anything.watch.app.run_watch", lambda *a, **k: 0)
    assert main(["watch", "--config", str(_config(tmp_path))]) == 1
    assert "no job to watch" in capsys.readouterr().err


def test_cli_watch_says_how_many_jobs_could_not_be_read(tmp_path, capsys, monkeypatch):
    from reconstruct_anything.watch.app import DefaultJob

    monkeypatch.setattr(
        "reconstruct_anything.watch.app.default_job", lambda root: DefaultJob(None, 2)
    )
    assert main(["watch", "--config", str(_config(tmp_path))]) == 1
    assert "no job to watch (2 unreadable)" in capsys.readouterr().err


def _config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(f'[storage]\nhot_root = "{tmp_path / "hot"}"\n')
    return path
