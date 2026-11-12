import logging
from dataclasses import replace
from pathlib import Path

import pytest
from mcp_client import McpClient

from reconstruct_anything import config as config_module
from reconstruct_anything.config import load_pane_enabled
from reconstruct_anything.mcp import Services, build_server

HYPOTHESIS = {"change": "baseline", "expectation": "every camera registers"}


class RecordingPane:
    def __init__(self, fail: bool = False) -> None:
        self.shown: list[str] = []
        self.closed = False
        self.fail = fail

    def show(self, job_id: str) -> None:
        if self.fail:
            raise RuntimeError("tmux exploded")
        self.shown.append(job_id)

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def services(engine_services: Services) -> Services:
    return engine_services


def _with_pane(services: Services, pane: RecordingPane | None) -> McpClient:
    return McpClient(build_server(replace(services, progress_pane=pane)))  # type: ignore[arg-type]


def _create(client: McpClient, capture: Path, **options) -> dict:
    return client.ok(
        "create_job",
        images=str(capture),
        prompt="Reconstruct the box",
        reason="the user asked for a model of the box",
        image_budget=3,
        **options,
    )


def _start(client: McpClient, job_id: str) -> dict:
    proposed = client.ok(
        "propose_experiment", job_id=job_id, stage="S1", reason="next step", **HYPOTHESIS
    )
    return client.ok(
        "start_experiment", job_id=job_id, experiment=proposed["experiment"], reason="go"
    )


def test_create_job_shows_the_new_job(services: Services, capture: Path) -> None:
    pane = RecordingPane()
    client = _with_pane(services, pane)

    created = _create(client, capture)

    assert pane.shown == [created["job"]]


def test_a_relayed_question_shows_nothing(services: Services, capture: Path) -> None:
    pane = RecordingPane()
    client = _with_pane(services, pane)
    _create(client, capture)
    pane.shown.clear()

    asked = _create(client, capture)

    assert asked["created"] is False and pane.shown == []


def test_start_experiment_shows_the_job(services: Services, capture: Path) -> None:
    pane = RecordingPane()
    client = _with_pane(services, pane)
    job_id = _create(client, capture)["job"]
    pane.shown.clear()

    _start(client, job_id)

    assert pane.shown == [job_id]


def test_a_refused_start_shows_nothing(services: Services, capture: Path) -> None:
    pane = RecordingPane()
    client = _with_pane(services, pane)
    job_id = _create(client, capture, max_gpu_hours=0)["job"]
    pane.shown.clear()
    proposed = client.ok(
        "propose_experiment", job_id=job_id, stage="S1", reason="next step", **HYPOTHESIS
    )

    client.error("start_experiment", job_id=job_id, experiment=proposed["experiment"], reason="go")

    assert pane.shown == []


def test_no_pane_outside_tmux_changes_nothing(services: Services, capture: Path) -> None:
    assert services.progress_pane is None
    client = _with_pane(services, None)

    created = _create(client, capture)
    started = _start(client, created["job"])

    assert created["created"] is True and started["state"] == "running"


def test_pane_failure_never_reaches_the_tool_result(
    services: Services, capture: Path, caplog: pytest.LogCaptureFixture
) -> None:
    client = _with_pane(services, RecordingPane(fail=True))

    with caplog.at_level(logging.WARNING):
        created = _create(client, capture)
        started = _start(client, created["job"])

    assert created["created"] is True and started["state"] == "running"
    assert "tmux exploded" in caplog.text


def test_config_switch_disables_the_pane(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[progress_pane]\nenabled = false\n", encoding="utf-8")

    assert load_pane_enabled(config) is False


def test_config_default_is_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[storage]\nfree_space_floor = 1\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "DEFAULT_CONFIG_PATH", tmp_path / "absent.toml")

    assert load_pane_enabled(config) is True
    assert load_pane_enabled() is True


def test_an_explicit_config_must_exist(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pane_enabled(tmp_path / "absent.toml")


def test_a_non_bool_switch_names_the_key(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[progress_pane]\nenabled = "no"\n', encoding="utf-8")

    with pytest.raises(ValueError, match=r"progress_pane.*enabled"):
        load_pane_enabled(config)


def test_serve_closes_the_pane_on_shutdown(
    services: Services, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from reconstruct_anything.mcp import server as server_module

    pane = RecordingPane()
    config = tmp_path / "config.toml"
    config.write_text("[progress_pane]\nenabled = true\n", encoding="utf-8")
    monkeypatch.setattr(server_module, "local_services", lambda *a, **k: services)
    monkeypatch.setattr(server_module.PaneHost, "from_environment", lambda command: pane)

    class Boom(Exception):
        pass

    def run(self, transport):
        raise Boom

    monkeypatch.setattr(server_module.MCPServer, "run", run)

    with pytest.raises(Boom):
        server_module.serve(config)

    assert pane.closed is True


def test_serve_without_the_switch_builds_no_host(
    services: Services, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from reconstruct_anything.mcp import server as server_module

    config = tmp_path / "config.toml"
    config.write_text("[progress_pane]\nenabled = false\n", encoding="utf-8")
    monkeypatch.setattr(server_module, "local_services", lambda *a, **k: services)
    monkeypatch.setattr(
        server_module.PaneHost,
        "from_environment",
        lambda command: pytest.fail("the switch is off"),
    )
    monkeypatch.setattr(server_module.MCPServer, "run", lambda self, transport: None)

    assert server_module.serve(config) == 0


def test_serve_with_a_bad_switch_runs_without_a_pane(
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from reconstruct_anything.mcp import server as server_module

    config = tmp_path / "config.toml"
    config.write_text('[progress_pane]\nenabled = "no"\n', encoding="utf-8")
    monkeypatch.setattr(server_module, "local_services", lambda *a, **k: services)
    monkeypatch.setattr(
        server_module.PaneHost,
        "from_environment",
        lambda command: pytest.fail("the switch is not valid"),
    )
    monkeypatch.setattr(server_module.MCPServer, "run", lambda self, transport: None)

    with caplog.at_level(logging.WARNING):
        assert server_module.serve(config) == 0
    assert "progress_pane" in caplog.text and "enabled" in caplog.text


def test_serve_without_the_watch_program_runs_without_a_pane(
    services: Services,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from reconstruct_anything.mcp import server as server_module

    config = tmp_path / "config.toml"
    config.write_text("[progress_pane]\nenabled = true\n", encoding="utf-8")
    missing = tmp_path / "bin" / "reconstruct-anything"
    monkeypatch.setattr(server_module, "local_services", lambda *a, **k: services)
    monkeypatch.setattr(server_module, "watch_executable", lambda: missing)
    monkeypatch.setattr(
        server_module.PaneHost,
        "from_environment",
        lambda command: pytest.fail("the pane could not run"),
    )
    monkeypatch.setattr(server_module.MCPServer, "run", lambda self, transport: None)

    with caplog.at_level(logging.WARNING):
        assert server_module.serve(config) == 0
    assert f"{missing} is not an executable program" in caplog.text
