from pathlib import Path

import pytest
from mcp.types import ElicitResult
from mcp_client import McpClient
from pruning_job import queue

from reconstruct_anything.experiments import ExperimentState, get_experiment
from reconstruct_anything.job import Job
from reconstruct_anything.mcp import Services, build_server

HYPOTHESIS = {"change": "baseline", "expectation": "every camera registers"}
# The in-process client negotiates 2026-07-28 (input-required) in auto mode; Claude Code's
# initialize handshake negotiates 2025-11-25, where the dialog is sent mid-call.
MODES = ["auto", "legacy"]


@pytest.fixture
def services(engine_services: Services) -> Services:
    return engine_services


class User:
    """Answers the dialog as told, and remembers what it was shown."""

    def __init__(self, action: str = "accept", content: dict | None = None, before=None) -> None:
        self.action = action
        self.content = content if content is not None else {"approve": True, "comment": ""}
        self.before = before
        self.shown: list[str] = []
        self.schemas: list[dict] = []

    async def __call__(self, context, params) -> ElicitResult:
        self.shown.append(params.message)
        self.schemas.append(params.requested_schema)
        if self.before is not None:
            self.before()
            self.before = None
        if self.action == "accept":
            return ElicitResult(action="accept", content=self.content)
        return ElicitResult(action=self.action)


def _client(services: Services, user: User | None, mode: str = "auto") -> McpClient:
    return McpClient(build_server(services), mode=mode, elicitation=user)


def _job(jobs_root: Path, job_id: str) -> Job:
    return Job.open(jobs_root, job_id)


@pytest.fixture
def over_budget(client: McpClient, make_job) -> tuple[str, int]:
    """A job with no GPU hours left and a proposed S1 experiment."""
    job_id = make_job(max_gpu_hours=0.0)
    proposed = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    return job_id, proposed["experiment"]


@pytest.mark.parametrize("mode", MODES)
def test_an_approval_in_the_dialog_lets_the_run_start(
    services: Services, over_budget, jobs_root: Path, mode: str
) -> None:
    job_id, experiment = over_budget
    user = User(content={"approve": True, "comment": "go ahead"})
    client = _client(services, user, mode)

    answer = client.ok(
        "request_approval",
        job_id=job_id,
        experiment=experiment,
        reason="the sparse run is over the GPU budget",
        evidence=["inspection 1: 4 sharp photos"],
    )

    assert (answer["decision"], answer["source"]) == ("approved", "user (elicited)")
    assert answer["user_answer"] == "go ahead" and answer["state"] == "awaiting-approval"
    (shown,) = user.shown
    assert f"Start experiment {experiment}" in shown and "exceeds the job's gpu_hours" in shown
    assert "the sparse run is over the GPU budget" in shown
    assert "of 0 GPU-hours" in shown and "unlimited" not in shown.split("GPU-hours")[0]
    assert set(user.schemas[0]["properties"]) == {"approve", "comment"}
    job = _job(jobs_root, job_id)
    entry = job.ledger.entries()[-1]
    assert (entry.action, entry.actor, entry.reason) == (
        "approval.recorded",
        "user",
        "the sparse run is over the GPU budget",
    )
    (approval,) = job.record.approvals
    assert approval.evidence[0] == "inspection 1: 4 sharp photos"
    assert approval.evidence[-1] == shown

    started = client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    assert started["approval"] == 0 and started["state"] == "running"


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("user", "said"),
    [
        (User(action="decline"), "declined in the dialog"),
        (User(action="cancel"), "cancelled the dialog, or it was dismissed unanswered"),
        (
            User(content={"approve": False, "comment": "too long"}),
            "accepted the dialog without ticking approve: too long",
        ),
    ],
    ids=["declined", "cancelled", "unticked"],
)
def test_anything_but_an_approve_blocks_the_run(
    services: Services, over_budget, jobs_root: Path, mode: str, user: User, said: str
) -> None:
    job_id, experiment = over_budget
    user.shown.clear()
    client = _client(services, user, mode)

    answer = client.ok("request_approval", job_id=job_id, experiment=experiment, reason="r")

    assert (answer["decision"], answer["user_answer"]) == ("declined", said)
    assert answer["state"] == "withdrawn" and "cannot start" in answer["next"]
    job = _job(jobs_root, job_id)
    assert get_experiment(job, experiment).state == ExperimentState.WITHDRAWN
    (approval,) = job.record.approvals
    assert (approval.decision, approval.source) == ("declined", "user (elicited)")
    text = client.error("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    assert "withdrawn" in text


def test_without_elicitation_the_agent_relays_the_question_and_the_reply(
    services: Services, over_budget, jobs_root: Path
) -> None:
    job_id, experiment = over_budget
    client = _client(services, None)

    asked = client.ok("request_approval", job_id=job_id, experiment=experiment, reason="r")

    assert asked["elicitation"] == "not supported by this client"
    assert f"Start experiment {experiment}" in asked["ask_the_user"]
    assert asked["state"] == "awaiting-approval"
    pending = client.error("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    assert "awaits the user's answer" in pending and "record_relayed_approval" in pending
    eliciting = _client(services, User()).error(
        "start_experiment", job_id=job_id, experiment=experiment, reason="r"
    )
    assert "request_approval" in eliciting and "record_relayed_approval" not in eliciting

    blank = client.error(
        "record_relayed_approval",
        job_id=job_id,
        experiment=experiment,
        decision="approved",
        user_answer="",
        reason="r",
    )
    assert "user_answer" in blank
    relayed = client.ok(
        "record_relayed_approval",
        job_id=job_id,
        experiment=experiment,
        decision="approved",
        user_answer="Yes, run it, but nothing bigger.",
        reason="the user replied in chat",
    )

    assert relayed["source"] == "relayed by agent"
    job = _job(jobs_root, job_id)
    (approval,) = job.record.approvals
    assert approval.user_answer == "Yes, run it, but nothing bigger."
    # The question as relayed is stored with the answer, as a dialog's is.
    assert approval.evidence == (asked["ask_the_user"],)
    assert job.ledger.entries()[-1].actor == "agent"
    started = client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    assert started["approval"] == 0


def test_a_relayed_answer_is_refused_when_the_client_can_show_the_dialog(
    services: Services, over_budget, jobs_root: Path
) -> None:
    job_id, experiment = over_budget
    client = _client(services, User())

    text = client.error(
        "record_relayed_approval",
        job_id=job_id,
        experiment=experiment,
        decision="approved",
        user_answer="yes",
        reason="r",
    )

    assert "supports elicitation" in text and "request_approval" in text
    _client(services, None).ok("request_approval", job_id=job_id, experiment=experiment, reason="r")
    awaiting = client.error(
        "record_relayed_approval",
        job_id=job_id,
        experiment=experiment,
        decision="approved",
        user_answer="yes",
        reason="r",
    )
    assert "supports elicitation" in awaiting
    assert _job(jobs_root, job_id).record.approvals == ()


def test_a_relayed_answer_needs_a_recorded_request(services: Services, over_budget) -> None:
    job_id, experiment = over_budget

    text = _client(services, None).error(
        "record_relayed_approval",
        job_id=job_id,
        experiment=experiment,
        decision="approved",
        user_answer="yes",
        reason="r",
    )

    assert "not awaiting approval" in text and "request_approval first" in text


def test_a_general_question_is_approved_in_the_dialog(
    services: Services, job_id: str, jobs_root: Path
) -> None:
    user = User(content={"approve": True, "comment": ""})

    answer = _client(services, user).ok(
        "request_approval",
        job_id=job_id,
        question="Stop here and report the capture as the limit?",
        reason="three runs without improvement",
    )

    assert answer["decision"] == "approved" and answer["experiment"] is None
    assert "Stop here and report" in user.shown[0]
    (approval,) = _job(jobs_root, job_id).record.approvals
    assert approval.subject == "Stop here and report the capture as the limit?"
    assert approval.experiment is None and approval.source == "user (elicited)"


def test_the_subject_must_be_an_experiment_or_a_question(services: Services, over_budget) -> None:
    job_id, experiment = over_budget
    user = User()
    client = _client(services, user)

    both = client.error(
        "request_approval", job_id=job_id, experiment=experiment, question="ok?", reason="r"
    )
    neither = client.error("request_approval", job_id=job_id, reason="r")

    assert "not both, not neither" in both and "not both, not neither" in neither
    assert user.shown == []


def test_an_experiment_past_proposal_is_not_asked_about(
    services: Services, client: McpClient, make_job, jobs_root: Path
) -> None:
    job_id = make_job()
    experiment = client.ok(
        "propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS
    )["experiment"]
    client.ok("start_experiment", job_id=job_id, experiment=experiment, reason="r")
    user = User()

    text = _client(services, user).error(
        "request_approval", job_id=job_id, experiment=experiment, reason="r"
    )

    assert "is running" in text and "Propose a new one" in text
    assert user.shown == []


@pytest.fixture
def one_iteration(client: McpClient, make_job) -> tuple[str, int]:
    """A job with one iteration left and a proposed S1 experiment that fits in it."""
    job_id = make_job(max_iterations=1)
    proposed = client.ok("propose_experiment", job_id=job_id, stage="S1", reason="r", **HYPOTHESIS)
    return job_id, proposed["experiment"]


def _queue_another(jobs_root: Path, job_id: str, client: McpClient):
    other = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S1",
        overrides=[{"path": "FeatureExtraction.maxNbFeatures", "value": 5000, "reason": "r"}],
        reason="r",
        **HYPOTHESIS,
    )["experiment"]
    return lambda: queue(_job(jobs_root, job_id), other)


def test_an_answer_given_while_the_job_changed_is_not_recorded(
    services: Services, client: McpClient, one_iteration, jobs_root: Path
) -> None:
    job_id, experiment = one_iteration
    user = User(before=_queue_another(jobs_root, job_id, client))

    answer = _client(services, user, "legacy").ok(
        "request_approval", job_id=job_id, experiment=experiment, reason="r"
    )

    assert answer["recorded"] == "the request only, not the answer"
    assert "request_approval again" in answer["why"]
    assert _job(jobs_root, job_id).record.approvals == ()


def test_on_the_input_required_protocol_a_changed_question_is_asked_again(
    services: Services, client: McpClient, one_iteration, jobs_root: Path
) -> None:
    job_id, experiment = one_iteration
    user = User(before=_queue_another(jobs_root, job_id, client))

    answer = _client(services, user, "auto").ok(
        "request_approval", job_id=job_id, experiment=experiment, reason="r"
    )

    assert answer["decision"] == "approved"
    first, second = user.shown
    assert "1 of 1 iterations" in first and "2 of 1 iterations" in second
    job = _job(jobs_root, job_id)
    experiment_now = get_experiment(job, experiment)
    assert job.record.approvals[-1].projected == experiment_now.request.projected


def test_the_dialog_and_its_question_are_not_tool_arguments(client: McpClient) -> None:
    tools = {t.name: t for t in client.tools()}

    for name in ("request_approval", "record_relayed_approval"):
        properties = set(tools[name].input_schema["properties"])
        assert {"job_id", "reason", "experiment", "question", "evidence"} <= properties
        assert not properties & {"asked", "answer", "ctx"}, name


def test_a_decline_given_while_the_job_changed_still_blocks_the_run(
    services: Services, client: McpClient, one_iteration, jobs_root: Path
) -> None:
    job_id, experiment = one_iteration
    user = User(action="decline", before=_queue_another(jobs_root, job_id, client))

    answer = _client(services, user, "legacy").ok(
        "request_approval", job_id=job_id, experiment=experiment, reason="r"
    )

    assert answer["decision"] == "declined" and answer["state"] == "withdrawn"
    job = _job(jobs_root, job_id)
    assert get_experiment(job, experiment).state == ExperimentState.WITHDRAWN
    (approval,) = job.record.approvals
    assert approval.projected == get_experiment(job, experiment).request.projected


def test_an_approval_for_one_experiment_does_not_start_another(
    services: Services, client: McpClient, over_budget, jobs_root: Path
) -> None:
    job_id, approved = over_budget
    other = client.ok(
        "propose_experiment",
        job_id=job_id,
        stage="S1",
        overrides=[{"path": "FeatureExtraction.maxNbFeatures", "value": 5000, "reason": "r"}],
        reason="r",
        **HYPOTHESIS,
    )["experiment"]
    _client(services, User()).ok("request_approval", job_id=job_id, experiment=approved, reason="r")

    text = client.error("start_experiment", job_id=job_id, experiment=other, reason="r")

    assert "[budget]" in text
    assert get_experiment(_job(jobs_root, job_id), other).state == ExperimentState.PROPOSED


def test_an_untouched_form_counts_as_a_decline(
    services: Services, over_budget, jobs_root: Path
) -> None:
    job_id, experiment = over_budget

    answer = _client(services, User(content={})).ok(
        "request_approval", job_id=job_id, experiment=experiment, reason="r"
    )

    assert answer["decision"] == "declined" and answer["state"] == "withdrawn"
