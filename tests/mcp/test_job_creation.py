from pathlib import Path

import pytest
from dialog import MODES, User
from mcp_client import McpClient

from reconstruct_anything.experiments.service import DEFAULT_LIMITS
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server
from reconstruct_anything.report import ReportContent, render_report
from reconstruct_anything.storage.retention import JOB_ENDED

REASON = "the user wants every detail of the box"
RAISED = {
    "raised": ({"max_iterations": 50}, "iterations: 50 (default 20)", {"iterations": 50}),
    "unlimited": (
        {"max_gpu_hours": None},
        "GPU-hours: unlimited (default 4)",
        {"gpu_hours": None},
    ),
}
NOT_APPROVED = {
    "declined": (User(action="decline"), "declined in the dialog"),
    "cancelled": (
        User(action="cancel"),
        "cancelled the dialog, or it was dismissed unanswered",
    ),
    "unticked": (
        User(content={"approve": False, "comment": "keep it small"}),
        "accepted the dialog without ticking approve: keep it small",
    ),
}


def _client(services: Services, user: User | None, mode: str = "auto") -> McpClient:
    return McpClient(build_server(services), mode=mode, elicitation=user)


def _create(client: McpClient, capture: Path, **options):
    return client.call(
        "create_job", images=str(capture), prompt="Reconstruct the box", reason=REASON, **options
    )


def _ok(client: McpClient, capture: Path, **options) -> dict:
    return client.ok(
        "create_job", images=str(capture), prompt="Reconstruct the box", reason=REASON, **options
    )


def _limits(created: dict) -> dict:
    return {line["name"]: line["limit"] for line in created["budget"] if line["hard"]}


def _jobs(jobs_root: Path) -> list[str]:
    return sorted(p.parent.name for p in jobs_root.glob("*/job.json"))


def _end(jobs_root: Path, job_id: str) -> None:
    job = Job.open(jobs_root, job_id)
    with job.locked():
        job.log_event("agent", JOB_ENDED, "done", {"outcome": "satisfied", "best": None})


DEFAULT_HARD = {
    "iterations": DEFAULT_LIMITS.max_iterations,
    "wall_clock_hours": 8.0,
    "gpu_hours": DEFAULT_LIMITS.max_gpu_hours,
}


@pytest.mark.parametrize("mode", MODES)
def test_limits_within_the_defaults_create_the_job_without_asking(
    services: Services, capture: Path, jobs_root: Path, mode: str
) -> None:
    user = User()

    created = _ok(
        _client(services, user, mode),
        capture,
        max_iterations=5,
        max_wall_clock_hours=8,
        max_gpu_hours=1.5,
        image_budget=100,
        token_budget=10**9,
    )

    assert user.shown == []
    assert created["created"] and created["approval"] is None
    assert _limits(created) == {"iterations": 5, "wall_clock_hours": 8.0, "gpu_hours": 1.5}
    assert Job.open(jobs_root, created["job"]).record.approvals == ()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("asked", RAISED.values(), ids=RAISED.keys())
def test_limits_above_the_defaults_are_the_users_to_approve(
    services: Services, capture: Path, jobs_root: Path, mode: str, asked
) -> None:
    limits, line, granted = asked
    user = User(content={"approve": True, "comment": "fine, take your time"})

    created = _ok(_client(services, user, mode), capture, **limits)

    (shown,) = user.shown
    assert str(capture) in shown and line in shown and REASON in shown
    assert "default limits" in shown  # what a decline means
    assert set(user.schemas[0]["properties"]) == {"approve", "comment"}
    assert created["limits"] == "requested"
    assert _limits(created) == {**DEFAULT_HARD, **granted}
    approval = created["approval"]
    assert (approval["decision"], approval["source"]) == ("approved", "user (elicited)")
    job = Job.open(jobs_root, created["job"])
    (recorded,) = job.record.approvals
    assert recorded.user_answer == "fine, take your time" and recorded.evidence == (shown,)
    assert recorded.experiment is None and "above the defaults" in recorded.subject
    entry = job.ledger.entries()[-1]
    assert (entry.action, entry.actor, entry.reason) == ("approval.recorded", "user", REASON)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("asked", RAISED.values(), ids=RAISED.keys())
@pytest.mark.parametrize("answer", NOT_APPROVED.values(), ids=NOT_APPROVED.keys())
def test_anything_but_an_approve_creates_the_job_with_the_defaults(
    services: Services, capture: Path, jobs_root: Path, mode: str, asked, answer
) -> None:
    limits, _, _ = asked
    user, said = answer
    user.shown.clear()

    created = _ok(_client(services, user, mode), capture, max_wall_clock_hours=2, **limits)

    assert len(user.shown) == 1
    assert created["created"] and created["limits"] == "defaults"
    assert "default limits" in created["note"]
    # Only the raised limit falls back; one below its default stays as asked.
    assert _limits(created) == {**DEFAULT_HARD, "wall_clock_hours": 2.0}
    assert created["approval"]["decision"] == "declined"
    (recorded,) = Job.open(jobs_root, created["job"]).record.approvals
    assert (recorded.decision, recorded.user_answer) == ("declined", said)


@pytest.mark.parametrize("mode", MODES)
def test_a_second_open_job_over_the_same_photos_needs_approval(
    services: Services, capture: Path, jobs_root: Path, mode: str
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    user = User()

    second = _ok(_client(services, user, mode), capture, name="again")

    (shown,) = user.shown
    assert "second job" in shown and first in shown and str(capture) in shown
    assert second["created"] and second["earlier_jobs_over_this_folder"] == [first]
    (recorded,) = Job.open(jobs_root, second["job"]).record.approvals
    assert recorded.decision == "approved" and "second open job" in recorded.subject
    assert Job.open(jobs_root, first).record.approvals == ()


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("answer", NOT_APPROVED.values(), ids=NOT_APPROVED.keys())
def test_a_declined_second_job_is_refused_and_points_at_the_open_one(
    services: Services, capture: Path, jobs_root: Path, mode: str, answer
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    user, said = answer

    refused = _ok(_client(services, user, mode), capture, max_iterations=99)

    assert refused["created"] is False and refused["job"] is None
    assert refused["open_jobs"] == [first] and first in refused["next"]
    assert _jobs(jobs_root) == [first]
    # Recorded on the open job, whose report then shows it.
    (recorded,) = Job.open(jobs_root, first).record.approvals
    assert (recorded.decision, recorded.user_answer) == ("declined", said)
    assert "iterations: 99 (default 20)" in recorded.evidence[-1]


def test_a_job_that_ended_does_not_count_as_open(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    _end(jobs_root, first)
    user = User()

    second = _ok(_client(services, user), capture, name="again")

    assert user.shown == [] and second["approval"] is None


def test_a_job_opened_over_the_photos_while_the_user_answered_is_not_covered(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    def another_job() -> None:
        services.experiments.create_job(capture, prompt="p", name="meanwhile")

    user = User(before=another_job)

    answer = _ok(_client(services, user, "legacy"), capture, max_iterations=50)

    assert answer["created"] is False and "create_job again" in answer["why"]
    assert len(_jobs(jobs_root)) == 1


def test_on_the_input_required_protocol_a_changed_question_is_asked_again(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    def another_job() -> None:
        services.experiments.create_job(capture, prompt="p", name="meanwhile")

    user = User(before=another_job)

    created = _ok(_client(services, user, "auto"), capture, max_iterations=50)

    first, second = user.shown
    assert "second job" not in first and "second job" in second
    assert created["created"] and _limits(created)["iterations"] == 50


def test_without_elicitation_the_agent_relays_the_question_and_the_reply(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    client = _client(services, None)

    asked = _ok(client, capture, max_gpu_hours=None)

    assert asked["created"] is False and asked["elicitation"] == "not supported by this client"
    question = asked["ask_the_user"]
    assert "GPU-hours: unlimited (default 4)" in question and REASON in question
    assert "create_job again" in asked["then"] and asked["request"] in asked["then"]
    assert _jobs(jobs_root) == []

    blank = client.error(
        "create_job",
        images=str(capture),
        prompt="Reconstruct the box",
        reason=REASON,
        max_gpu_hours=None,
        decision="approved",
        user_answer=" ",
        request=asked["request"],
    )
    assert "user_answer" in blank
    created = _ok(
        client,
        capture,
        max_gpu_hours=None,
        decision="approved",
        user_answer="Yes, no GPU cap this time.",
        request=asked["request"],
    )

    assert created["created"] and created["limits"] == "requested"
    assert _limits(created)["gpu_hours"] is None
    job = Job.open(jobs_root, created["job"])
    (recorded,) = job.record.approvals
    assert (recorded.source, recorded.user_answer) == (
        "relayed by agent",
        "Yes, no GPU cap this time.",
    )
    assert recorded.evidence == (question,)
    assert job.ledger.entries()[-1].actor == "agent"


def test_a_relayed_decline_creates_the_job_with_the_defaults(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    client = _client(services, None)
    asked = _ok(client, capture, max_iterations=40)

    created = _ok(
        client,
        capture,
        max_iterations=40,
        decision="declined",
        user_answer="No, 20 is plenty.",
        request=asked["request"],
    )

    assert created["limits"] == "defaults" and _limits(created) == DEFAULT_HARD


def test_a_relayed_decline_of_a_second_job_refuses_it(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    client = _client(services, None)
    first = _ok(client, capture)["job"]
    asked = _ok(client, capture)
    assert "second job" in asked["ask_the_user"]

    refused = _ok(
        client,
        capture,
        decision="declined",
        user_answer="use the one you have",
        request=asked["request"],
    )

    assert refused["created"] is False and refused["open_jobs"] == [first]
    (recorded,) = Job.open(jobs_root, first).record.approvals
    assert recorded.source == "relayed by agent" and recorded.decision == "declined"


def test_a_relayed_answer_must_be_to_the_question_as_asked(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    client = _client(services, None)
    asked = _ok(client, capture, max_iterations=40)

    changed = client.error(
        "create_job",
        images=str(capture),
        prompt="p",
        reason=REASON,
        max_iterations=80,
        decision="approved",
        user_answer="yes",
        request=asked["request"],
    )
    partial = client.error(
        "create_job",
        images=str(capture),
        prompt="p",
        reason=REASON,
        max_iterations=40,
        user_answer="yes",
    )
    unneeded = client.error(
        "create_job",
        images=str(capture),
        prompt="p",
        reason=REASON,
        decision="approved",
        user_answer="yes",
        request=asked["request"],
    )

    assert "question has changed" in changed
    assert "decision" in partial and "request" in partial
    assert "no approval is needed" in unneeded
    assert _jobs(jobs_root) == []


def test_a_relayed_answer_is_refused_when_the_client_can_show_the_dialog(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    asked = _ok(_client(services, None), capture, max_iterations=40)
    user = User()

    text = _client(services, user).error(
        "create_job",
        images=str(capture),
        prompt="p",
        reason=REASON,
        max_iterations=40,
        decision="approved",
        user_answer="yes",
        request=asked["request"],
    )

    assert "supports elicitation" in text and user.shown == []
    assert _jobs(jobs_root) == []


def test_the_report_lists_job_approvals_with_experiment_ones(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    user = User(content={"approve": True, "comment": "ok"})
    created = _ok(_client(services, user), capture, max_iterations=30)
    job_id = created["job"]
    _client(services, User(action="decline")).ok(
        "request_approval", job_id=job_id, question="Mask the turntable?", reason="r"
    )

    report = render_report(Job.open(jobs_root, job_id), ReportContent(summary="s"))

    approvals = report.split("## Approvals")[1].split("\n## ")[0]
    assert "above the defaults" in approvals and "approved, user (elicited)" in approvals
    assert "  > - iterations: 30 (default 20)" in approvals
    assert "**Mask the turntable?**: declined, user (elicited)" in approvals


def test_the_dialog_and_its_question_are_not_tool_arguments(client: McpClient) -> None:
    (tool,) = [t for t in client.tools() if t.name == "create_job"]

    properties = set(tool.input_schema["properties"])
    wanted = {"images", "reason", "max_iterations", "user_answer", "decision", "request"}
    assert wanted <= properties
    assert not properties & {"asked", "answer", "ctx"}
