import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from dialog import MODES, User
from mcp_client import McpClient

from reconstruct_anything.experiments.service import DEFAULT_LIMITS, ExperimentService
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
    assert "each raised limit at its default" in shown  # what a decline means
    assert set(user.schemas[0]["properties"]) == {"approve", "comment"}
    assert created["raised_limits"] == "approved"
    assert created["limits"] == _limits(created) == {**DEFAULT_HARD, **granted}
    approval = created["approval"]
    assert (approval["decision"], approval["source"]) == ("approved", "user (elicited)")
    job = Job.open(jobs_root, created["job"])
    (recorded,) = job.record.approvals
    assert recorded.user_answer == "fine, take your time" and recorded.evidence == (shown,)
    assert recorded.experiment is None and "above the defaults" in recorded.subject
    # The raised limits come only after the approval that allows them.
    entries = job.ledger.entries()
    actions = [e.action for e in entries]
    assert actions[0] == "job.created" and actions[-2:] == ["approval.recorded", "budget.updated"]
    created_limits = entries[0].details["budget"]["limits"]
    assert created_limits["max_iterations"] <= 20 and created_limits["max_gpu_hours"] == 4.0
    approved = entries[-2]
    assert (approved.actor, approved.reason) == ("user", REASON)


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
    assert created["created"]
    assert created["raised_limits"] == "each raised limit at its default"
    assert "each raised limit at its default" in created["note"]
    # Only the raised limit falls back; one below its default stays as asked.
    expected = {**DEFAULT_HARD, "wall_clock_hours": 2.0}
    assert created["limits"] == _limits(created) == expected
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

    assert created["created"] and created["raised_limits"] == "approved"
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

    assert created["raised_limits"] == "each raised limit at its default"
    assert _limits(created) == DEFAULT_HARD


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


def test_a_relayed_answer_to_a_combined_question(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    client = _client(services, None)
    first = _ok(client, capture)["job"]
    asked = _ok(client, capture, name="again", max_iterations=60)
    question = asked["ask_the_user"]
    assert "second job" in question and "iterations: 60 (default 20)" in question
    # Asked about the open job, so the question is ledgered there when it was relayed.
    entry = Job.open(jobs_root, first).ledger.entries()[-1]
    assert entry.action == "approval.question-relayed" and entry.details["message"] == question

    created = _ok(
        client,
        capture,
        name="again",
        max_iterations=60,
        decision="approved",
        user_answer="Yes, both.",
        request=asked["request"],
    )

    assert created["created"] and created["limits"]["iterations"] == 60
    (recorded,) = Job.open(jobs_root, created["job"]).record.approvals
    assert "above the defaults" in recorded.subject and "second open job" in recorded.subject
    assert recorded.source == "relayed by agent"


@pytest.mark.parametrize("spelling", ["symlink", "trailing slash"])
def test_the_same_photos_by_another_spelling_are_the_same_folder(
    services: Services, capture: Path, tmp_path: Path, spelling: str
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    if spelling == "symlink":
        other = tmp_path / "linked"
        other.symlink_to(capture)
        images = str(other)
    else:
        images = str(capture) + "/"
    user = User(action="decline")

    refused = _client(services, user).ok("create_job", images=images, prompt="p", reason=REASON)

    assert first in user.shown[0]
    assert refused["created"] is False and refused["open_jobs"] == [first]


def _exhaust(jobs_root: Path, job_id: str) -> None:
    job = Job.open(jobs_root, job_id)
    with job.locked():
        job.record_usage(gpu_hours=4.0, reason="spent")


@pytest.mark.parametrize("mode", MODES)
def test_a_new_job_after_one_that_used_up_its_budget_needs_approval(
    services: Services, capture: Path, jobs_root: Path, mode: str
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    _exhaust(jobs_root, first)
    _end(jobs_root, first)
    user = User(action="decline")

    refused = _ok(_client(services, user, mode), capture, name="fresh")

    (shown,) = user.shown
    assert first in shown and "GPU-hours limit used up" in shown and "fresh budget" in shown
    assert refused["created"] is False and refused["ended_job"] == first
    assert _jobs(jobs_root) == [first]
    (recorded,) = Job.open(jobs_root, first).record.approvals
    assert recorded.decision == "declined" and "after " + first + " ended" in recorded.subject

    approved = _ok(_client(services, User(), mode), capture, name="fresh")
    assert approved["created"]


def test_a_new_job_after_a_declined_approval_needs_approval(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    _client(services, User(action="decline")).ok(
        "request_approval", job_id=first, question="Run S3 at full size?", reason="r"
    )
    _end(jobs_root, first)
    user = User()

    _ok(_client(services, user), capture, name="fresh")

    (shown,) = user.shown
    assert "declined: Run S3 at full size?" in shown


def test_a_job_whose_records_cannot_be_read_counts_as_open(
    services: Services, capture: Path, jobs_root: Path
) -> None:
    first = _ok(_client(services, None), capture)["job"]
    job = Job.open(jobs_root, first)
    # A ledger entry retention cannot read: the job's state is unknown.
    job.ledger.append("agent", JOB_ENDED, "r", details={"changes": {}, "outcome": "?"})
    user = User(action="decline")

    refused = _ok(_client(services, user), capture, name="again")

    assert f"{first} (its records could not be read" in user.shown[0]
    assert refused["created"] is False and refused["unreadable_jobs"] == [first]


def test_parallel_creations_over_the_same_photos_make_one_job(
    services: Services, capture: Path, jobs_root: Path, monkeypatch
) -> None:
    make = ExperimentService.create_job_with_capture

    def slow(self, *args, **kwargs):
        time.sleep(0.5)  # both calls have composed their (empty) question by now
        return make(self, *args, **kwargs)

    monkeypatch.setattr(ExperimentService, "create_job_with_capture", slow)
    results: dict[str, dict] = {}

    def create(name: str) -> None:
        results[name] = _ok(_client(services, None), capture, name=name)

    threads = [threading.Thread(target=create, args=(n,)) for n in ("one", "two")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(_jobs(jobs_root)) == 1
    made = [r for r in results.values() if r["created"]]
    other = [r for r in results.values() if not r["created"]]
    assert len(made) == 1 and len(other) == 1
    assert "create_job again" in other[0]["why"]


def test_two_unnamed_jobs_over_the_same_photos_in_one_second(
    services: Services, capture: Path, jobs_root: Path, monkeypatch
) -> None:
    from reconstruct_anything.job import job as job_module

    fixed = datetime(2026, 11, 3, 12, 0, 0, tzinfo=UTC)
    make = job_module.make_job_id
    monkeypatch.setattr(job_module, "make_job_id", lambda _, *args: make(fixed, *args))

    first = _ok(_client(services, None), capture)["job"]
    second = _ok(_client(services, User()), capture)["job"]

    assert second == first + "-2"
    assert _jobs(jobs_root) == [first, second]
