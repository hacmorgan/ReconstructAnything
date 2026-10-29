import json
from pathlib import Path

from mcp_client import McpClient, text_of
from pruning_job import launch, propose, queue

from reconstruct_anything.experiments import get_experiment
from reconstruct_anything.experiments.service import DEFAULT_LIMITS
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server

MUTATING = {
    "create_job",
    "inspect_capture",
    "sample_images",
    "record_scene_assessment",
    "create_selection",
    "create_mask_set",
    "propose_experiment",
    "prune",
    "pin_experiment",
    "unpin_experiment",
}
READ_ONLY = {
    "list_jobs",
    "get_job_status",
    "search_catalogue",
    "list_recipes",
    "describe_recipe",
    "disk_usage",
}


def test_the_tool_groups_are_served_and_every_mutation_requires_a_reason(
    client: McpClient,
) -> None:
    tools = {t.name: t for t in client.tools()}

    assert set(tools) == MUTATING | READ_ONLY | {"open_job"}
    for name in MUTATING:
        assert "reason" in tools[name].input_schema["required"], name
    for name in READ_ONLY:
        assert tools[name].annotations is not None and tools[name].annotations.read_only_hint


def test_a_missing_reason_is_a_tool_error_naming_it(client: McpClient, capture: Path) -> None:
    text = client.error("create_job", images=str(capture), prompt="p")

    assert "reason" in text and "Field required" in text
    assert "Traceback" not in text


def test_create_job_prepares_the_capture_and_ledgers_the_agents_reason(
    client: McpClient, capture: Path, jobs_root: Path
) -> None:
    created = client.ok(
        "create_job",
        images=str(capture),
        prompt="Reconstruct the box",
        reason="the user asked for a model of the box",
        name="box",
        goals=["the lid is present"],
        image_budget=5,
    )

    job = Job.open(jobs_root, created["job"])
    assert created["job"].endswith("-box")
    assert created["capture"]["images"] == 4 and created["capture"]["selection"] == "all"
    budget = {line["name"]: line for line in created["budget"]}
    assert budget["iterations"]["limit"] == DEFAULT_LIMITS.max_iterations
    assert budget["gpu_hours"]["limit"] == DEFAULT_LIMITS.max_gpu_hours
    assert budget["wall_clock_hours"]["limit"] == 8.0
    assert budget["images"] == {
        "name": "images",
        "hard": False,
        "used": 0,
        "limit": 5,
        "remaining": 5,
    }
    entries = job.ledger.entries()
    first = entries[0]
    assert (first.action, first.actor, first.reason) == (
        "job.created",
        "agent",
        "the user asked for a model of the box",
    )
    selection = next(e for e in entries if e.action == "selection.created")
    assert selection.reason == "the user asked for a model of the box"
    assert job.record.goals == ("the lid is present",)


def test_a_folder_without_photos_is_refused_and_leaves_no_job(
    client: McpClient, tmp_path: Path, jobs_root: Path
) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()

    text = client.error("create_job", images=str(empty), prompt="p", reason="r")
    assert "no readable images" in text
    assert not list(jobs_root.glob("*/job.json"))

    text = client.error("create_job", images=str(tmp_path / "missing"), prompt="p", reason="r")
    assert "is not a folder of images" in text


def test_an_unknown_job_names_the_known_ones(client: McpClient, job_id: str) -> None:
    text = client.error("get_job_status", job_id="20260101-000000-nope")

    assert "no job '20260101-000000-nope'" in text
    assert job_id in text and "list_jobs" in text


def test_list_jobs_filters_by_capture(
    client: McpClient, make_job, capture: Path, tmp_path: Path
) -> None:
    first = make_job(name="one")
    second = make_job(name="two")

    listed = client.ok("list_jobs")
    assert [j["job"] for j in listed["jobs"]] == [first, second]
    assert client.ok("list_jobs", data_path=str(capture))["jobs"][0]["job"] == first
    assert client.ok("list_jobs", data_path=str(tmp_path / "other"))["jobs"] == []


def test_open_job_reattaches_and_reports_status(client: McpClient, job_id: str) -> None:
    opened = client.ok("open_job", job_id=job_id)

    assert opened["job"] == job_id
    assert opened["runs_in_flight"] == [] and opened["orphan"] is None
    assert opened["experiments"] == {"total": 0, "by_state": {}, "in_flight": []}
    assert opened["capture"]["selections"] == ["all"]
    assert opened["capture"]["inspection_version"] == 1


def test_status_reports_budget_records_and_recent_ledger(client: McpClient, job_id: str) -> None:
    client.ok("sample_images", job_id=job_id, image_ids=["IMG_0.jpg"], reason="look at one")

    status = client.ok("get_job_status", job_id=job_id)

    images = next(line for line in status["budget"] if line["name"] == "images")
    assert (images["used"], images["remaining"]) == (1, 2)
    assert status["best"] is None and status["ended"] is None
    assert status["report"] is False
    recent = status["ledger"]["recent"]
    assert recent[-1]["action"] == "usage.recorded" and recent[-1]["reason"] == "look at one"
    assert status["ledger"]["by_actor"]["agent"] >= 1


def test_clients_that_use_the_initialize_handshake_are_served(
    services: Services, job_id: str
) -> None:
    legacy = McpClient(build_server(services), mode="legacy")

    result = legacy.call("get_job_status", job_id=job_id)

    assert not result.is_error
    assert json.loads(text_of(result))["job"] == job_id


def test_open_job_records_the_end_of_a_run_that_finished_while_no_server_watched(
    client: McpClient, job_id: str, jobs_root: Path
) -> None:
    job = Job.open(jobs_root, job_id)
    experiment = propose(job)
    queue(job, experiment)
    launch(job, experiment)  # recorded as running; no engine process is left

    opened = client.ok("open_job", job_id=job_id)

    (run,) = opened["runs_in_flight"]
    assert run["experiment"] == experiment and run["state"] != "running"
    assert opened["experiments"]["in_flight"] == []
    assert get_experiment(Job.open(jobs_root, job_id), experiment).state == run["state"]
