"""Approvals: the user's decision, asked by elicitation where the client supports it (spec 6).

`request_approval` asks the user directly with an MCP elicitation dialog when the client
declares form elicitation; the model cannot answer it, so the decision is recorded as the
user's ("user (elicited)"). Only an accept with approval ticked approves: declining the dialog,
cancelling it (or the client dismissing it unanswered) and an accept left unticked are all
recorded as declines, and a decline withdraws the experiment, so it cannot start.

When the client does not support elicitation, the request is recorded and the question returned
for the agent to relay in chat; the user's reply, verbatim, is then recorded with
`record_relayed_approval`, which the ledger marks "relayed by agent". A relayed answer is
refused while the client supports elicitation, so the dialog cannot be bypassed.

Elicitation goes through the SDK's resolvers, so both protocol generations work: before
2026-07-28 the dialog is a request sent mid-call; from 2026-07-28 the call returns
input-required and the client retries it with the answer. The question is composed on every
round, so if the estimate or the job's usage changed in between, the user is asked again.

This module is written without `from __future__ import annotations`: the resolvers are closures,
and the SDK reads them from the tools' evaluated annotations.
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from mcp.server.elicitation import AcceptedElicitation, ElicitationResult
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from pydantic import BaseModel, Field

from ..experiments import (
    CostEstimate,
    Experiment,
    ExperimentState,
    get_experiment,
    list_experiments,
    record_approval_decision,
    request_approval,
    start_approval,
)
from ..experiments.experiment import projected_usage
from ..experiments.rules import budget_overrun
from ..job import Approval, BudgetUsage, Job
from .services import Services, tool_errors
from .tools_job import JobId, Reason

Decision = Literal["approved", "declined"]
# The question the agent is to relay, ledgered so the relayed answer is stored with it.
RELAYED_QUESTION = "approval.question-relayed"
DECLINED = "declined in the dialog"
CANCELLED = "cancelled the dialog, or it was dismissed unanswered"
UNTICKED = "accepted the dialog without ticking approve"

OptionalExperiment = Annotated[
    int | None, Field(ge=1, description="The experiment to approve starting.")
]
Question = Annotated[
    str | None,
    Field(
        min_length=1,
        description="For an approval not about starting an experiment: the "
        "question, as the user should see it.",
    ),
]
Evidence = Annotated[
    tuple[str, ...],
    Field(description="What the user is shown it on: evidence items, images, numbers."),
]


class ApprovalAnswer(BaseModel):
    """The dialog's form: flat primitives only, as elicitation requires."""

    approve: bool = Field(
        default=False, title="Approve", description="Tick to approve; leave it to decline."
    )
    comment: str = Field(default="", title="Comment", description="Anything to tell the agent.")


@dataclass(frozen=True)
class Asked:
    """The question the user is shown, and for an experiment what approving it covers."""

    message: str
    subject: str
    experiment: int | None = None
    estimate: CostEstimate | None = None
    projected: BudgetUsage | None = None


def supports_elicitation(ctx: Context) -> bool:
    """Whether the client declared form elicitation (a bare capability counts as form)."""
    capabilities = ctx.client_capabilities
    elicitation = capabilities.elicitation if capabilities is not None else None
    return elicitation is not None and (elicitation.form is not None or elicitation.url is None)


def _limits(job: Job, projected: BudgetUsage) -> str:
    limits = job.record.budget.limits
    clock = limits.max_wall_clock
    hours = projected.wall_clock.total_seconds() / 3600
    return ", ".join(
        [
            f"{projected.iterations} of {_limit(limits.max_iterations)} iterations",
            f"{projected.gpu_hours:.2f} of {_limit(limits.max_gpu_hours)} GPU-hours",
            f"{hours:.2f} of {_limit(None if clock is None else clock.total_seconds() / 3600)} "
            "wall-clock hours",
        ]
    )


def _limit(value: float | None) -> str:
    return "unlimited" if value is None else f"{value:g}"


def _experiment_question(
    job: Job, experiment: Experiment, estimate: CostEstimate, reason: str, evidence: tuple[str, ...]
) -> Asked:
    experiments = list_experiments(job)
    projected = projected_usage(job, experiments, experiment, estimate.spend())
    over = budget_overrun(job, experiments, experiment, estimate.spend())
    record = experiment.record
    seconds = estimate.time_seconds
    lines = [
        f"Start experiment {experiment.id} ({record.stage}, {record.configuration.dense_engine}) "
        f"of job {job.id}?",
        f"It changes: {record.hypothesis.change}",
        f"Expected: {record.hypothesis.expectation}",
        f"Estimate: {seconds.expected / 3600:.2f} h expected, up to {seconds.upper / 3600:.2f} h.",
        f"With the runs in flight the job would reach {_limits(job, projected)}.",
    ]
    if over:
        lines.append(f"That exceeds the job's {', '.join(over)} limit: it needs your approval.")
    lines.append(f"Why the agent asks: {reason}")
    if evidence:
        lines.append(f"Evidence: {'; '.join(evidence)}")
    return Asked(
        message="\n".join(lines),
        subject=f"start experiment {experiment.id}",
        experiment=experiment.id,
        estimate=estimate,
        projected=projected,
    )


def _general_question(job: Job, question: str, reason: str, evidence: tuple[str, ...]) -> Asked:
    lines = [f"Job {job.id}: {question}", f"Why the agent asks: {reason}"]
    if evidence:
        lines.append(f"Evidence: {'; '.join(evidence)}")
    return Asked(message="\n".join(lines), subject=question)


def _one_subject(experiment: int | None, question: str | None) -> None:
    if (experiment is None) == (question is None):
        raise ToolError(
            "name either the experiment whose start needs approval, or the question for an "
            "approval about something else; not both, not neither"
        )


def _awaiting(job: Job, experiment_id: int) -> Experiment:
    experiment = get_experiment(job, experiment_id)
    if experiment.state not in (ExperimentState.PROPOSED, ExperimentState.AWAITING_APPROVAL):
        raise ToolError(
            f"experiment {experiment_id} is {experiment.state}; approval is asked only for a "
            "proposed (or awaiting-approval) experiment. Propose a new one to ask about it"
        )
    return experiment


def _relayed_question(job: Job, subject: str | None) -> str | None:
    """The latest question request_approval gave the agent to relay on `subject`."""
    for entry in reversed(job.ledger.entries()):
        if entry.action == RELAYED_QUESTION and entry.details.get("subject") == subject:
            return entry.details["message"]
    return None


def _record_general(job: Job, approval: Approval, reason: str) -> None:
    with job.locked():
        job.check_current()
        job.record_approval(approval, reason=reason)


def register(server: MCPServer, services: Services) -> None:
    @tool_errors
    def compose(
        job_id: str,
        reason: str,
        experiment: int | None,
        question: str | None,
        evidence: tuple[str, ...],
    ) -> Asked:
        _one_subject(experiment, question)
        job = services.job(job_id, read_only=True)
        if question is not None:
            return _general_question(job, question, reason, evidence)
        assert experiment is not None
        current = _awaiting(job, experiment)
        estimate = services.experiments.estimate(job, current.record.configuration).estimate
        return _experiment_question(job, current, estimate, reason, evidence)

    def ask(asked: Annotated[Asked, Resolve(compose)], ctx: Context) -> Any:
        if not supports_elicitation(ctx):
            return None
        return Elicit(asked.message, ApprovalAnswer)

    @server.tool(name="request_approval", structured_output=False)
    @tool_errors
    def request(
        job_id: JobId,
        reason: Reason,
        experiment: OptionalExperiment = None,
        question: Question = None,
        evidence: Evidence = (),
        *,
        asked: Annotated[Asked, Resolve(compose)],
        answer: Annotated[ElicitationResult[ApprovalAnswer], Resolve(ask)],
    ) -> dict[str, Any]:
        """Ask the user to approve starting an experiment (needed when its estimate exceeds
        the job's remaining budget; worth asking above the ask threshold), or to approve
        something else (`question`). Where the client supports it the user answers in a
        dialog the agent cannot answer; only an approve counts, and a decline or a dismissed
        dialog withdraws the experiment. Otherwise the request is recorded and the question
        returned: relay it in chat and record the reply with record_relayed_approval."""
        job = services.job(job_id)
        unsupported = isinstance(answer, AcceptedElicitation) and not isinstance(
            answer.data, ApprovalAnswer
        )
        requested = None
        if asked.experiment is not None:
            assert asked.estimate is not None
            requested = request_approval(job, asked.experiment, asked.estimate, reason=reason)
            assert requested.request is not None
            changed = requested.request.projected != asked.projected
            # Only an approval is tied to what was shown; any other answer blocks the run, so
            # it is recorded against the new request, which withdraws the experiment.
            if not unsupported and changed and _outcome(answer)[0] == "approved":
                return {
                    "experiment": asked.experiment,
                    "state": requested.state,
                    "recorded": "the request only, not the answer",
                    "why": "the job's usage or the estimate changed while the user was "
                    "answering, so the approval is not for what would now be started; call "
                    "request_approval again",
                }
        if unsupported:
            with job.locked():
                job.check_current()
                job.log_event(
                    "agent",
                    RELAYED_QUESTION,
                    reason,
                    {
                        "subject": asked.subject,
                        "experiment": asked.experiment,
                        "message": asked.message,
                    },
                )
            return {
                "experiment": asked.experiment,
                "state": None if requested is None else requested.state,
                "elicitation": "not supported by this client",
                "ask_the_user": asked.message,
                "then": "record their reply, verbatim, with record_relayed_approval "
                "(decision approved only if they clearly approved)",
            }
        decision, user_answer = _outcome(answer)
        approval_kwargs: dict[str, Any] = {
            "decision": decision,
            "source": "user (elicited)",
            "timestamp": job.clock(),
            "user_answer": user_answer,
            "evidence": (*evidence, asked.message),
        }
        if requested is not None:
            done = record_approval_decision(
                job, start_approval(requested, **approval_kwargs), reason=reason
            )
            state: str | None = done.state
        else:
            _record_general(job, Approval(subject=asked.subject, **approval_kwargs), reason)
            state = None
        return {
            "experiment": asked.experiment,
            "subject": asked.subject,
            "decision": decision,
            "source": "user (elicited)",
            "user_answer": user_answer,
            "state": state,
            "next": _after(asked.experiment, decision),
        }

    @server.tool(name="record_relayed_approval", structured_output=False)
    @tool_errors
    def relayed(
        job_id: JobId,
        reason: Reason,
        decision: Annotated[
            Decision, Field(description="approved only when the user clearly approved.")
        ],
        user_answer: Annotated[
            str, Field(min_length=1, description="The user's reply in chat, verbatim.")
        ],
        ctx: Context,
        experiment: OptionalExperiment = None,
        question: Question = None,
        evidence: Evidence = (),
    ) -> dict[str, Any]:
        """Record the user's answer to an approval the agent relayed in chat, because the
        client cannot show an elicitation dialog. The ledger marks it "relayed by agent".
        For an experiment, request_approval must have recorded the request first. Refused
        when the client supports elicitation: then ask with request_approval."""
        if supports_elicitation(ctx):
            raise ToolError(
                "this client supports elicitation, so the user answers in the dialog: call "
                "request_approval instead of relaying their answer"
            )
        _one_subject(experiment, question)
        job = services.job(job_id)
        subject = f"start experiment {experiment}" if experiment is not None else question
        asked = _relayed_question(job, subject)
        if asked is None and question is not None:
            asked = _general_question(job, question, reason, evidence).message
        approval_kwargs: dict[str, Any] = {
            "decision": decision,
            "source": "relayed by agent",
            "timestamp": job.clock(),
            "user_answer": user_answer,
            # As for a dialog, the question's text is the last item.
            "evidence": (*evidence, asked) if asked else evidence,
        }
        if experiment is not None:
            current = get_experiment(job, experiment)
            if current.state != ExperimentState.AWAITING_APPROVAL:
                raise ToolError(
                    f"experiment {experiment} is {current.state}, not awaiting approval; call "
                    "request_approval first so the request the user answers is recorded"
                )
            done = record_approval_decision(
                job, start_approval(current, **approval_kwargs), reason=reason
            )
            state: str | None = done.state
            subject = f"start experiment {experiment}"
        else:
            assert question is not None
            _record_general(job, Approval(subject=question, **approval_kwargs), reason)
            state, subject = None, question
        return {
            "experiment": experiment,
            "subject": subject,
            "decision": decision,
            "source": "relayed by agent",
            "state": state,
            "next": _after(experiment, decision),
        }


def _outcome(answer: ElicitationResult[ApprovalAnswer]) -> tuple[Decision, str]:
    if isinstance(answer, AcceptedElicitation):
        comment = answer.data.comment.strip()
        if answer.data.approve:
            return "approved", comment or "approved in the dialog"
        return "declined", f"{UNTICKED}: {comment}" if comment else UNTICKED
    return "declined", DECLINED if answer.action == "decline" else CANCELLED


def _after(experiment: int | None, decision: Decision) -> str | None:
    if experiment is None:
        return None
    if decision == "approved":
        return f"start_experiment(experiment={experiment})"
    return (
        f"experiment {experiment} is withdrawn and cannot start; propose another, or ask "
        "the user what they would accept"
    )
