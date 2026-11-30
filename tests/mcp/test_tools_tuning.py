import threading
import time
from pathlib import Path

import httpx2 as httpx
import pytest
from mcp_client import McpClient
from pruning_job import launch, make_job, queue, run
from tuning_job import folders_of, meshroom_cloud_job, propose_stage

from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server
from reconstruct_anything.storage.prune import prune
from reconstruct_anything.tuning import session as session_module
from reconstruct_anything.tuning.commit import TUNING_COMMITTED
from reconstruct_anything.tuning.package import build_package, manifest_path
from reconstruct_anything.tuning.session import TuningHost

INSTRUCTION = "Show the user the ssh command and the URL; then call wait_for_tuning."


@pytest.fixture
def config(tmp_path: Path) -> Path:
    path = tmp_path / "config.toml"
    path.write_text('[tuning]\nssh_host = "enzo.example"\n', encoding="utf-8")
    return path


@pytest.fixture
def host(config: Path):
    host = TuningHost(config)
    yield host
    host.stop("test over")


@pytest.fixture
def services(make_services, host: TuningHost) -> Services:
    return make_services(tuning=host)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return meshroom_cloud_job(tmp_path)


def _open(client: McpClient, job: Job, **kwargs) -> dict:
    arguments = {
        "experiment": 1,
        "stopping_point": "dense-cloud",
        "reason": "the rim looks noisy in the sheet",
    }
    return client.ok("open_tuning_session", job_id=job.id, **{**arguments, **kwargs})


def _commit(opened: dict, values: dict, comment: str | None = None) -> httpx.Response:
    url = httpx.URL(opened["url"])
    return httpx.post(
        url.copy_with(path="/commit"), json={"values": values, "comment": comment}, timeout=30
    )


def _refused(url: str) -> bool:
    try:
        httpx.get(url, timeout=2)
    except httpx.ConnectError:
        return True
    return False


def _ended_page(url: str) -> bool:
    reply = httpx.get(url, timeout=5)
    return reply.status_code == 200 and "This tuning session has ended" in reply.text


def _tuning_entries(job: Job) -> list[str]:
    reopened = Job.open_dir(job.paths.root, read_only=True)
    return [e.action for e in reopened.ledger.entries() if e.action.startswith("tuning.")]


def test_open_returns_url_and_ssh_command(client: McpClient, job: Job) -> None:
    opened = _open(client, job)

    port = httpx.URL(opened["url"]).port
    assert opened["ssh_command"] == f"ssh -N -L {port}:127.0.0.1:{port} enzo.example"
    assert httpx.get(opened["url"]).status_code == 200
    assert opened["instruction"] == INSTRUCTION
    assert (opened["job"], opened["experiment"], opened["stopping_point"]) == (
        job.id,
        1,
        "dense-cloud",
    )
    knobs = {k["id"]: k for k in opened["knobs"]}
    assert list(knobs) == ["min-consistent-cams", "min-consistent-cams-low-sim", "max-sim"]
    assert knobs["min-consistent-cams-low-sim"] == {
        "id": "min-consistent-cams-low-sim",
        "label": "Minimum consistent cameras for weak matches",
        "kind": "exact",
        "stock": 5.0,
        "range": [0.0, 10.0],
        "translation": None,
    }
    assert knobs["max-sim"]["stock"] is None
    assert isinstance(opened["notes"], list)
    # Opening records nothing in the ledger: only a commit does.
    assert _tuning_entries(job) == []


def test_open_reuses_the_package_after_the_experiment_is_pruned(
    client: McpClient, job: Job
) -> None:
    built = build_package(job, 1, "dense-cloud")
    prune(job, experiments=[1], reason="free the cache")
    assert not folders_of(job, 1)["DepthMap_1"].exists()

    opened = _open(client, job)

    assert httpx.get(opened["url"]).status_code == 200
    manifest = httpx.get(
        httpx.URL(opened["url"]).copy_with(path="/manifest"),
        params={"token": httpx.URL(opened["url"]).params["token"]},
    )
    assert manifest.json()["digest"] == built.digest


def test_open_refuses_running_experiment(client: McpClient, tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = propose_stage(job, Stage.S2, "meshroom", {})
    queue(job, experiment)
    launch(job, experiment)

    error = client.error(
        "open_tuning_session",
        job_id=job.id,
        experiment=experiment,
        stopping_point="dense-cloud",
        reason="testing",
    )

    assert "still running" in error and "wait_for_experiment" in error


def test_open_refuses_a_failed_experiment(client: McpClient, tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = propose_stage(job, Stage.S2, "meshroom", {})
    run(job, experiment, fail_at="Meshing_1", evaluate=False)

    error = client.error(
        "open_tuning_session",
        job_id=job.id,
        experiment=experiment,
        stopping_point="dense-cloud",
        reason="testing",
    )

    assert "failed" in error and "succeeded" in error


def test_open_refuses_mesh_knobs_on_sparse_only_run(client: McpClient, tmp_path: Path) -> None:
    job = make_job(tmp_path)
    experiment = propose_stage(job, Stage.S1, "meshroom", {})
    run(job, experiment)

    for stopping_point in ("mesh", "dense-cloud"):
        error = client.error(
            "open_tuning_session",
            job_id=job.id,
            experiment=experiment,
            stopping_point=stopping_point,
            reason="testing",
        )

        assert f"stops before the {stopping_point} stopping point" in error


def test_open_with_a_bad_ssh_host_names_the_setting(
    make_services, job: Job, tmp_path: Path
) -> None:
    config = tmp_path / "bad.toml"
    config.write_text("[tuning]\nssh_host = 3\n", encoding="utf-8")
    host = TuningHost(config)
    client = McpClient(build_server(make_services(tuning=host)))

    error = client.error(
        "open_tuning_session",
        job_id=job.id,
        experiment=1,
        stopping_point="dense-cloud",
        reason="testing",
    )

    assert "[tuning] ssh_host" in error
    assert host.current() is None
    # Refused before the package was built.
    assert not (job.paths.experiments_dir / "1" / "evaluation" / "tuning").exists()


def test_second_open_is_refused_naming_cancel(client: McpClient, job: Job) -> None:
    first = _open(client, job)

    error = client.error(
        "open_tuning_session",
        job_id=job.id,
        experiment=1,
        stopping_point="dense-cloud",
        reason="again",
    )

    assert "cancel_tuning" in error and job.id in error and "experiment 1" in error
    assert httpx.get(first["url"]).status_code == 200


def test_wait_returns_commit_and_follow_ups(client: McpClient, job: Job) -> None:
    opened = _open(client, job)
    reply = _commit(opened, {"min-consistent-cams": 3, "max-sim": 2.5}, "keeps the rim")
    assert reply.status_code == 200, reply.text

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=10)

    seq = waited["commit"]["seq"]
    assert waited["state"] == "committed"
    assert waited["commit"]["comment"] == "keeps the rim"
    assert [v["knob"] for v in waited["commit"]["values"]] == ["min-consistent-cams", "max-sim"]
    follow = waited["follow_ups"]
    assert follow["overrides"] == [
        {
            "path": "DepthMapFilter.minNumOfConsistentCams",
            "value": 3.0,
            "reason": f"tuning commit #{seq}: chosen in the tuning viewer",
            "allow_out_of_range": False,
        }
    ]
    assert follow["fused_cloud"] == {"max_sim": 2.5} and follow["cut"] == {}
    next_steps = " ".join(waited["next"])
    assert f"tuning_commit={seq}" in next_steps and "propose_experiment" in next_steps
    assert 'stage="S2", dense_engine="meshroom", parent=1' in next_steps
    assert "get_evidence" in next_steps
    assert _tuning_entries(job) == [TUNING_COMMITTED]
    # The finished session's server stays up, so the stale URL shows the ended page.
    assert _ended_page(opened["url"])
    # Asked again, the result is the same.
    assert client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=0) == waited
    # propose_experiment's overrides parameter takes them as they are.
    assert [Override.model_validate(o) for o in follow["overrides"]][0].value == 3.0


def test_wait_on_a_cut_commit_names_cut_deliverables(
    client: McpClient, host: TuningHost, job: Job
) -> None:
    from reconstruct_anything.tuning.commit import Commit, CommittedValue
    from reconstruct_anything.tuning.session import SessionInfo

    commit = Commit(
        seq=7,
        experiment=1,
        stopping_point="mesh",
        package="digest",
        values=(
            CommittedValue(
                knob="cloud-distance",
                value=0.02,
                stock=None,
                kind="estimate",
                target="cut",
                path=None,
                translation=None,
            ),
        ),
        comment=None,
        at="2026-11-30T10:00:00Z",
    )
    info = SessionInfo(
        job=job.id,
        experiment=1,
        stopping_point="mesh",
        port=1,
        token="t",
        url="http://127.0.0.1:1/?token=t",
        ssh_command="ssh -N -L 1:127.0.0.1:1 enzo.example",
        state="committed",
        commit=commit,
        reason="committed in the viewer",
    )

    class Finished:
        def info(self) -> SessionInfo:
            return info

        def wait(self, timeout: float) -> SessionInfo:
            return info

        def stop(self, reason: str) -> None:
            pass

    host._session = Finished()  # type: ignore[assignment]

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=1)

    assert waited["follow_ups"]["cut"] == {"max_cloud_distance": 0.02}
    assert "estimate" in " ".join(waited["follow_ups"]["notes"])
    next_steps = " ".join(waited["next"])
    assert "cut_deliverables" in next_steps and "tuning_commit=7" in next_steps
    assert "propose_experiment" not in next_steps


def test_openmvs_commit_names_the_experiments_stage_and_engine(
    client: McpClient, host: TuningHost, job: Job
) -> None:
    from reconstruct_anything.tuning.commit import Commit, CommittedValue
    from reconstruct_anything.tuning.session import SessionInfo

    reopened = Job.open_dir(job.paths.root)
    experiment = propose_stage(reopened, Stage.S3, "openmvs", {})
    commit = Commit(
        seq=9,
        experiment=experiment,
        stopping_point="dense-cloud",
        package="digest",
        values=(
            CommittedValue(
                knob="min-views",
                value=4,
                stock=None,
                kind="exact",
                target="engine-override",
                path="DensifyPointCloud.number-views-fuse",
                translation="views",
            ),
        ),
        comment=None,
        at="2026-11-30T10:00:00Z",
    )
    info = SessionInfo(
        job=job.id,
        experiment=experiment,
        stopping_point="dense-cloud",
        port=1,
        token="t",
        url="http://127.0.0.1:1/?token=t",
        ssh_command="ssh -N -L 1:127.0.0.1:1 enzo.example",
        state="committed",
        commit=commit,
        reason="committed in the viewer",
    )

    class Finished:
        def info(self) -> SessionInfo:
            return info

        def wait(self, timeout: float) -> SessionInfo:
            return info

        def stop(self, reason: str) -> None:
            pass

    host._session = Finished()  # type: ignore[assignment]

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=1)

    next_steps = " ".join(waited["next"])
    assert (
        f'propose_experiment(stage="S3", dense_engine="openmvs", parent={experiment}' in next_steps
    )
    assert "tuning_commit=9" in next_steps


def test_wait_returns_open_on_timeout(client: McpClient, job: Job) -> None:
    opened = _open(client, job)

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=0.1)

    assert waited["state"] == "open" and "wait_for_tuning" in " ".join(waited["next"])
    assert "a commit is being recorded" in " ".join(waited["next"])
    assert httpx.get(opened["url"]).status_code == 200


def test_wait_returns_ended_after_shutdown(client: McpClient, services: Services, job: Job) -> None:
    opened = _open(client, job)

    services.tuning.stop("the MCP server is stopping")
    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=5)

    assert waited["state"] == "ended" and waited["reason"] == "the MCP server is stopping"
    assert "commit" not in waited
    assert _refused(opened["url"])


def test_wait_without_a_session_names_open(client: McpClient, job: Job) -> None:
    error = client.error("wait_for_tuning", job_id=job.id, timeout_seconds=0)

    assert "open_tuning_session" in error


def test_wait_for_another_jobs_session_is_refused(
    client: McpClient, job: Job, tmp_path: Path
) -> None:
    _open(client, job)
    other = Job.create(
        tmp_path / "jobs", prompt="Another object", data_path=tmp_path / "capture", name="other"
    )

    error = client.error("wait_for_tuning", job_id=other.id, timeout_seconds=0)

    assert f"the tuning session is for job {job.id}" in error


def test_cancel_logs_and_ends(client: McpClient, job: Job) -> None:
    opened = _open(client, job)

    cancelled = client.ok("cancel_tuning", job_id=job.id, reason="the user wants to rerun first")

    assert cancelled["state"] == "cancelled"
    assert cancelled["reason"] == "the user wants to rerun first"
    assert _tuning_entries(job) == []
    assert _ended_page(opened["url"])
    assert client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=0)["state"] == "cancelled"
    # A finished session never blocks the next one.
    reopened = _open(client, job)
    assert httpx.get(reopened["url"]).status_code == 200


def test_cancel_during_a_commit_says_it_was_not_applied(
    client: McpClient, job: Job, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(session_module, "_COMMIT_WAIT_SECONDS", 0.2)
    opened = _open(client, job)
    replies: list[httpx.Response] = []
    with job.locked():
        committing = threading.Thread(
            target=lambda: replies.append(_commit(opened, {"min-consistent-cams": 4}))
        )
        committing.start()
        time.sleep(0.3)

        cancelled = client.ok("cancel_tuning", job_id=job.id, reason="too slow")
    committing.join(timeout=10)

    assert cancelled["state"] == "open"
    assert "still being recorded" in cancelled["note"] and "wait_for_tuning" in cancelled["note"]
    assert replies[0].status_code == 200
    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=5)
    assert waited["state"] == "committed"


def test_stop_waits_for_a_commit_in_flight(host: TuningHost, job: Job) -> None:
    manifest = build_package(job, 1, "dense-cloud")
    info = host.open(job.paths.root, manifest_path(job, manifest))
    url = httpx.URL(info.url).copy_with(path="/commit")
    locked, release = threading.Event(), threading.Event()

    def hold_lock() -> None:
        with job.locked():
            locked.set()
            release.wait(10)

    holder = threading.Thread(target=hold_lock)
    holder.start()
    locked.wait(5)
    replies: list = []
    committing = threading.Thread(
        target=lambda: replies.append(
            httpx.post(url, json={"values": {"min-consistent-cams": 2}}, timeout=30)
        )
    )
    committing.start()
    time.sleep(0.3)
    threading.Timer(0.5, release.set).start()

    host.stop("the MCP server is stopping", settle_seconds=10)

    session = host.current()
    assert session is not None and session.info().state == "committed"
    assert _tuning_entries(job) == [TUNING_COMMITTED]
    holder.join(5)
    committing.join(5)


def test_open_stops_a_finished_session(host: TuningHost, job: Job) -> None:
    manifest = build_package(job, 1, "dense-cloud")
    path = manifest_path(job, manifest)
    first = host.open(job.paths.root, path)
    host.current().cancel("done")  # type: ignore[union-attr]

    second = host.open(job.paths.root, path)

    assert _refused(first.url)
    assert httpx.get(second.url).status_code == 200


def test_serve_stops_tuning_on_shutdown(
    services: Services, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from reconstruct_anything.mcp import server as server_module

    stopped: list[tuple[Path | None, str, float]] = []

    class RecordingHost:
        def __init__(self, config: Path | None = None) -> None:
            self.config = config

        def stop(self, reason: str, *, settle_seconds: float = 0.0) -> None:
            stopped.append((self.config, reason, settle_seconds))

    config = tmp_path / "serve.toml"
    config.write_text("[progress_pane]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setattr(server_module, "local_services", lambda *a, **k: services)
    monkeypatch.setattr(server_module, "TuningHost", RecordingHost)

    class Boom(Exception):
        pass

    def run(self, transport):
        raise Boom

    monkeypatch.setattr(server_module.MCPServer, "run", run)

    with pytest.raises(Boom):
        server_module.serve(config)

    ((given, reason, settle),) = stopped
    assert given == config and "stopping" in reason and settle > 0


def test_tool_results_unchanged_without_tuning(client: McpClient, job: Job) -> None:
    status = client.ok("get_job_status", job_id=job.id)
    described = client.ok("describe_experiment", job_id=job.id, experiment=1)

    _open(client, job)
    client.ok("cancel_tuning", job_id=job.id, reason="smoke test")

    assert client.ok("get_job_status", job_id=job.id) == status
    assert client.ok("describe_experiment", job_id=job.id, experiment=1) == described
    names = {t.name for t in client.tools()}
    assert {"open_tuning_session", "wait_for_tuning", "cancel_tuning"} <= names


def _value(knob: str, value: float, target: str, path: str | None = None):
    from reconstruct_anything.tuning.commit import CommittedValue

    return CommittedValue(
        knob=knob,
        value=value,
        stock=None,
        kind="estimate" if target == "cut" else "exact",
        target=target,
        path=path,
        translation=None,
    )


def _held(host: TuningHost, job: Job, *, state: str, commit=None, last_error=None) -> list[str]:
    """Puts a session in `host` that reports `state` (and the commit or last error); returns
    the reasons it is stopped with."""
    from reconstruct_anything.tuning.session import SessionInfo

    info = SessionInfo(
        job=job.id,
        experiment=commit.experiment if commit else 1,
        stopping_point=commit.stopping_point if commit else "dense-cloud",
        port=1,
        token="t",
        url="http://127.0.0.1:1/?token=t",
        ssh_command="ssh -N -L 1:127.0.0.1:1 enzo.example",
        state=state,
        commit=commit,
        reason=None if state == "open" else "committed in the viewer",
        last_error=last_error,
    )

    class Held:
        def info(self) -> SessionInfo:
            return info

        def wait(self, timeout: float) -> SessionInfo:
            return info

        def stop(self, reason: str) -> None:
            stops.append(reason)

    stops: list[str] = []
    host._session = Held()  # type: ignore[assignment]
    return stops


def _commit_of(experiment: int, stopping_point: str, *values):
    from reconstruct_anything.tuning.commit import Commit

    return Commit(
        seq=11,
        experiment=experiment,
        stopping_point=stopping_point,
        package="digest",
        values=values,
        comment=None,
        at="2026-11-30T10:00:00Z",
    )


def test_a_mixed_mesh_commit_says_to_cut_the_child_once_it_has_run(
    client: McpClient, host: TuningHost, job: Job
) -> None:
    commit = _commit_of(
        1,
        "mesh",
        _value(
            "large-triangles", 2.5, "engine-override", "MeshFiltering.filterLargeTrianglesFactor"
        ),
        _value("cloud-distance", 0.02, "cut"),
    )
    stops = _held(host, job, state="committed", commit=commit)

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=1)

    cut = next(step for step in waited["next"] if "cut_deliverables" in step)
    assert "child" in cut and "once it has run" in cut and "tuning_commit=11" in cut
    # A finished session is left serving its ended page.
    assert stops == []


def test_a_commit_on_an_unknown_experiment_is_a_tool_error_naming_it(
    client: McpClient, host: TuningHost, job: Job
) -> None:
    commit = _commit_of(
        99,
        "dense-cloud",
        _value(
            "min-consistent-cams", 3, "engine-override", "DepthMapFilter.minNumOfConsistentCams"
        ),
    )
    _held(host, job, state="committed", commit=commit)

    error = client.error("wait_for_tuning", job_id=job.id, timeout_seconds=1)

    assert "there is no experiment 99" in error


def test_wait_reports_a_commit_that_failed(client: McpClient, host: TuningHost, job: Job) -> None:
    _held(host, job, state="open", last_error="the commit could not be recorded: disk full")

    waited = client.ok("wait_for_tuning", job_id=job.id, timeout_seconds=0)

    assert waited["state"] == "open"
    assert waited["last_error"] == "the commit could not be recorded: disk full"
    assert any("disk full" in step for step in waited["next"])
