"""create_job, and the user's approval it needs beyond the defaults (spec 3.1, 6).

A job whose hard limits are all at or below `DEFAULT_LIMITS` is created without asking, unless
the jobs already over its photos make it a way round their budget. Otherwise the user is asked,
as `approvals` asks: in a dialog where the client supports elicitation (either protocol
generation), and only accepting the dialog counts.

- **Limits above the defaults, or unlimited**: approved, the job gets the requested limits;
  otherwise it is still created, with each raised limit at its default, and the result says so.
- **A second open job over the same photos** (one that has not ended, or whose records cannot be
  read, so it may not have), or **a fresh job after the last one over them ended** with a hard
  limit used up or a declined approval as its last decision: approved, it is created; otherwise
  it is refused and the agent is pointed at the job in the way, on which the decline is recorded.

Without elicitation nothing is created: the question is returned for the agent to relay, with
a `request` token (a digest of the question), and ledgered on the job in the way, if any. The
agent calls create_job again with the same arguments plus the user's reply verbatim, the
decision and the token; the question is composed again and the reply is accepted only if it is
the same question, so it cannot be recorded against limits or jobs the user was not asked about.
It is recorded "relayed by agent".

The decision is a general approval (the question as its last evidence item), so the report lists
it. A new job is created with its limits within the defaults; raised limits are applied after
the approval is recorded, so the ledger never shows them without it. The checks against the jobs
over the photos and the creation run under the jobs root's creation lock (not the dialog), and
the question is composed again under it: changed meanwhile, nothing is created.

Written without `from __future__ import annotations`: the SDK reads the resolvers from the
tool's evaluated annotations.
"""

import hashlib
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Any

from mcp.server.elicitation import ElicitationResult
from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.mcpserver.resolve import Elicit, Resolve
from pydantic import Field

from ..experiments.service import (
    DEFAULT_LIMITS,
    FolderJob,
    creation_lock,
    folder_jobs,
    job_records,
)
from ..job import Approval, BudgetLimits, Job
from ..job.job import ApprovalSource
from ..job.ledger import utc_now
from .approvals import (
    RELAYED_QUESTION,
    ApprovalAnswer,
    Decision,
    outcome,
    supports_elicitation,
)
from .services import Services, tool_errors
from .tools_job import Reason, budget_lines, capture_summary

# The hard limits, as BudgetLimits names them and as the user is shown them.
HARD_LIMITS = (
    ("max_iterations", "iterations"),
    ("max_wall_clock", "wall-clock hours"),
    ("max_gpu_hours", "GPU-hours"),
)
# The same limits by their budget-line names.
_LINE_LABELS = {
    "iterations": "iterations",
    "wall_clock": "wall-clock hours",
    "gpu_hours": "GPU-hours",
}
_DEFAULT_WALL_CLOCK_HOURS = (
    DEFAULT_LIMITS.max_wall_clock.total_seconds() / 3600 if DEFAULT_LIMITS.max_wall_clock else None
)
AT_DEFAULTS = "each raised limit at its default"


@dataclass(frozen=True)
class CreationAsked:
    """What creating this job needs the user to approve; `message` is None when nothing."""

    folder: Path
    limits: BudgetLimits
    raised: tuple[str, ...]
    open_jobs: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    # The last job over the photos, when it ended in a way that makes a fresh one need approval.
    ended_job: str | None = None
    # The newest readable job in the way: where a refusal and a relayed question are ledgered.
    record_on: str | None = None
    message: str | None = None
    subject: str = ""

    @property
    def blocked(self) -> bool:
        return bool(self.open_jobs or self.ended_job)

    @property
    def request(self) -> str | None:
        if self.message is None:
            return None
        return hashlib.sha256(self.message.encode()).hexdigest()[:12]


def _shown(value: int | float | timedelta | None) -> str:
    if value is None:
        return "unlimited"
    if isinstance(value, timedelta):
        value = value.total_seconds() / 3600
    return f"{value:g}"


def _raised(limits: BudgetLimits) -> tuple[str, ...]:
    """The hard limits above their defaults; an unlimited one is above any finite default."""
    raised = []
    for field, _ in HARD_LIMITS:
        requested, default = getattr(limits, field), getattr(DEFAULT_LIMITS, field)
        if default is not None and (requested is None or requested > default):
            raised.append(field)
    return tuple(raised)


def _within_defaults(limits: BudgetLimits) -> BudgetLimits:
    return limits.model_copy(update={f: getattr(DEFAULT_LIMITS, f) for f in _raised(limits)})


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _why_ended(job: FolderJob) -> str | None:
    """Why a fresh job after this ended one needs approval, or None if it does not."""
    reasons = []
    if job.used_up:
        names = ", ".join(_LINE_LABELS[n] for n in job.used_up)
        reasons.append(f"with its {names} limit used up")
    if job.last_declined is not None:
        reasons.append(f"after the user declined: {_one_line(job.last_declined)}")
    return " and ".join(reasons) or None


def _listed(job: FolderJob) -> str:
    if job.state == "unreadable":
        return f"{job.record.id} (its records could not be read, so it counts as open)"
    return f'{job.record.id} ("{_one_line(job.record.prompt)}")'


def _asked(
    folder: Path, limits: BudgetLimits, jobs: tuple[FolderJob, ...], reason: str
) -> CreationAsked:
    raised = _raised(limits)
    in_way = tuple(j for j in jobs if j.state != "ended")
    last = jobs[-1] if jobs else None
    ended = last if last is not None and last.state == "ended" and _why_ended(last) else None
    readable = [j.record.id for j in in_way if j.state == "open"]
    asked = CreationAsked(
        folder=folder,
        limits=limits,
        raised=raised,
        open_jobs=tuple(j.record.id for j in in_way),
        unreadable=tuple(j.record.id for j in in_way if j.state == "unreadable"),
        ended_job=None if ended is None else ended.record.id,
        record_on=readable[-1] if readable else (None if ended is None else ended.record.id),
    )
    if not raised and not asked.blocked:
        return asked
    above = ", with limits above the defaults" if raised else ""
    if in_way:
        lines = [f"Open a second job over {folder}{above}?"]
    elif ended is not None:
        lines = [f"Start a new job over {folder}{above}, with a fresh budget?"]
    else:
        lines = [f"Create a job over {folder} with limits above the defaults?"]
    lines.append("Requested limits:")
    for field, label in HARD_LIMITS:
        flag = ", above the default" if field in raised else ""
        lines.append(
            f"- {label}: {_shown(getattr(limits, field))} "
            f"(default {_shown(getattr(DEFAULT_LIMITS, field))}){flag}"
        )
    subjects = []
    if raised:
        names = dict(HARD_LIMITS)
        subjects.append(
            "job limits above the defaults: "
            + ", ".join(f"{names[f]} {_shown(getattr(limits, f))}" for f in raised)
        )
    if in_way:
        lines.append(f"Already open over these photos: {'; '.join(_listed(j) for j in in_way)}.")
        subjects.append(f"a second open job over {folder} (open: {', '.join(asked.open_jobs)})")
    if ended is not None:
        why = _why_ended(ended)
        lines.append(
            f"The last job over these photos, {ended.record.id}, ended {why}; a new job brings "
            "a fresh budget."
        )
        subjects.append(f"a new job over {folder} after {ended.record.id} ended ({why})")
    if in_way:
        lines.append(
            "If you do not approve, no job is created and the agent continues in the open one."
        )
    elif ended is not None:
        lines.append("If you do not approve, no job is created.")
    else:
        lines.append(f"If you do not approve, the job is created with {AT_DEFAULTS}.")
    lines.append(f"Why the agent asks: {reason}")
    return replace(asked, message="\n".join(lines), subject="; ".join(subjects))


def _approval_summary(approval: Approval) -> dict[str, Any]:
    return {
        "subject": approval.subject,
        "decision": approval.decision,
        "source": approval.source,
        "user_answer": approval.user_answer,
    }


def _hard_limits(job: Job) -> dict[str, Any]:
    return {line["name"]: line["limit"] for line in budget_lines(job) if line["hard"]}


CHANGED = {
    "job": None,
    "created": False,
    "recorded": "nothing",
    "why": "the jobs over these photos changed while this call ran, so the question that now "
    "applies is not the one answered (or none was asked); call create_job again",
}


def register(server: MCPServer, services: Services) -> None:
    @tool_errors
    def compose(
        images: str,
        reason: str,
        max_iterations: int | None,
        max_wall_clock_hours: float | None,
        max_gpu_hours: float | None,
        token_budget: int | None,
        image_budget: int | None,
    ) -> CreationAsked:
        folder = Path(images).expanduser()
        if not folder.is_absolute():
            raise ToolError(
                f"images must be an absolute path (the server runs in {Path.cwd()}, so "
                f"{images!r} would mean {Path.cwd() / folder}); give the folder's full path"
            )
        limits = BudgetLimits(
            max_iterations=max_iterations,
            max_wall_clock=(
                None if max_wall_clock_hours is None else timedelta(hours=max_wall_clock_hours)
            ),
            max_gpu_hours=max_gpu_hours,
            token_budget=token_budget,
            image_budget=image_budget,
        )
        return _asked(folder, limits, folder_jobs(services.jobs_root, folder), reason)

    def ask(
        asked: Annotated[CreationAsked, Resolve(compose)],
        ctx: Context,
        user_answer: str | None,
        decision: Decision | None,
        request: str | None,
    ) -> Any:
        if not supports_elicitation(ctx):
            return None
        if (user_answer, decision, request) != (None, None, None):
            raise ToolError(
                "this client supports elicitation, so the user answers in the dialog: call "
                "create_job without user_answer, decision and request"
            )
        return None if asked.message is None else Elicit(asked.message, ApprovalAnswer)

    def ledgered(
        job_id: str, action: str, reason: str, approval: Approval | None, **details: Any
    ) -> None:
        job = services.job(job_id)
        with job.locked():
            job.check_current()
            if approval is not None:
                job.record_approval(approval, reason=reason)
            else:
                job.log_event("agent", action, reason, details)

    def created(
        asked: CreationAsked,
        granted: bool,
        approval: Approval | None,
        *,
        prompt: str,
        reason: str,
        **options: Any,
    ) -> dict[str, Any]:
        earlier = [r.id for r in job_records(services.jobs_root, asked.folder)]
        initial = _within_defaults(asked.limits)
        job, capture = services.experiments.create_job_with_capture(
            asked.folder, prompt=prompt, limits=initial, actor="agent", reason=reason, **options
        )
        if approval is not None:
            with job.locked():
                job.check_current()
                job.record_approval(approval, reason=reason)
                if granted and asked.limits != initial:
                    job.update_budget(
                        asked.limits,
                        actor="user" if approval.source == "user (elicited)" else "agent",
                        reason=reason,
                    )
        result: dict[str, Any] = {
            "job": job.id,
            "created": True,
            "directory": str(job.paths.root),
            "budget": budget_lines(job),
            "limits": _hard_limits(job),
            "raised_limits": None if not asked.raised else ("approved" if granted else AT_DEFAULTS),
            "approval": None if approval is None else _approval_summary(approval),
            "capture": capture_summary(capture),
            "earlier_jobs_over_this_folder": earlier,
        }
        if asked.raised and not granted:
            names = dict(HARD_LIMITS)
            result["note"] = (
                "the user did not approve the limits above the defaults "
                f"({', '.join(names[f] for f in asked.raised)}), so the job has {AT_DEFAULTS}; "
                "work within them, and tell the user if they prove too small"
            )
        return result

    def refused(asked: CreationAsked, approval: Approval, reason: str) -> dict[str, Any]:
        if asked.record_on is not None:
            ledgered(asked.record_on, "approval.recorded", reason, approval)
        if asked.record_on is not None and asked.record_on in asked.open_jobs:
            then = (
                f"the user did not approve a second job: continue in {asked.record_on} "
                f"(open_job(job_id={asked.record_on!r})), where their answer is recorded"
            )
        elif asked.open_jobs:
            then = (
                f"the user did not approve a new job; {', '.join(asked.unreadable)} could not be "
                "read, so ask the user to look at it before going on"
            )
        else:
            then = (
                f"the user did not approve a fresh job after {asked.ended_job} ended; ask them "
                "how to go on"
            )
        return {
            "job": None,
            "created": False,
            "approval": _approval_summary(approval),
            "open_jobs": list(asked.open_jobs),
            "unreadable_jobs": list(asked.unreadable),
            "ended_job": asked.ended_job,
            "recorded_on": asked.record_on,
            "next": then,
        }

    @server.tool(structured_output=False)
    @tool_errors
    def create_job(
        images: Annotated[
            str, Field(description="The absolute path of the folder of photos to reconstruct.")
        ],
        prompt: Annotated[str, Field(min_length=1, description="The user's request, verbatim.")],
        reason: Reason,
        name: Annotated[str | None, Field(description="Short name for the job id.")] = None,
        goals: Annotated[
            tuple[str, ...], Field(description="The user's stated goals, in their words.")
        ] = (),
        max_iterations: Annotated[
            int | None, Field(ge=0, description="Hard limit; null for none (needs approval).")
        ] = DEFAULT_LIMITS.max_iterations,
        max_wall_clock_hours: Annotated[
            float | None, Field(ge=0, description="Hard limit; null for none (needs approval).")
        ] = _DEFAULT_WALL_CLOCK_HOURS,
        max_gpu_hours: Annotated[
            float | None, Field(ge=0, description="Hard limit; null for none (needs approval).")
        ] = DEFAULT_LIMITS.max_gpu_hours,
        token_budget: Annotated[int | None, Field(ge=0, description="Advisory.")] = None,
        image_budget: Annotated[int | None, Field(ge=0, description="Advisory.")] = None,
        ask_threshold_hours: Annotated[
            float | None, Field(ge=0, description="Ask before runs estimated above this.")
        ] = None,
        plateau_length: Annotated[int, Field(ge=1)] = 3,
        user_answer: Annotated[
            str | None,
            Field(
                description="Only without elicitation: the user's reply in chat to the "
                "question create_job returned, verbatim."
            ),
        ] = None,
        decision: Annotated[
            Decision | None,
            Field(description="With user_answer: approved only when the user clearly approved."),
        ] = None,
        request: Annotated[
            str | None,
            Field(description="With user_answer: the request token create_job returned."),
        ] = None,
        *,
        ctx: Context,
        asked: Annotated[CreationAsked, Resolve(compose)],
        answer: Annotated[ElicitationResult[ApprovalAnswer], Resolve(ask)],
    ) -> dict[str, Any]:
        """Create a job over a folder of photos and prepare its capture: inspect it, make
        working copies and record the 'all' selection. Hard limits (iterations, wall clock,
        GPU hours) are enforced by the server; the token and image budgets are advisory.
        Limits above the defaults (or unlimited), a second open job over the same photos, and
        a new job after the last one over them ended with a hard limit used up or a declined
        approval, are the user's to approve: where the client supports it they answer in a
        dialog the agent cannot answer. Not approved, each raised limit is at its default and
        a second or fresh job is refused. Without elicitation nothing is created and the
        question is returned: relay it, then call again with user_answer, decision and
        request."""
        options: dict[str, Any] = {
            "prompt": prompt,
            "reason": reason,
            "name": name,
            "goals": goals,
            "ask_threshold_hours": ask_threshold_hours,
            "plateau_length": plateau_length,
        }
        arguments = (
            images,
            reason,
            max_iterations,
            max_wall_clock_hours,
            max_gpu_hours,
            token_budget,
            image_budget,
        )
        relayed = (user_answer, decision, request) != (None, None, None)
        approval: Approval | None = None
        verdict: Decision = "approved"
        if asked.message is None:
            if relayed:
                raise ToolError(
                    "no approval is needed: these limits are within the defaults and no job "
                    "over these photos is in the way; call create_job without user_answer, "
                    "decision and request"
                )
        else:
            source: ApprovalSource
            if supports_elicitation(ctx):
                verdict, said = outcome(answer)
                source = "user (elicited)"
            elif not relayed:
                if asked.record_on is not None and asked.blocked:
                    ledgered(
                        asked.record_on,
                        RELAYED_QUESTION,
                        reason,
                        None,
                        subject=asked.subject,
                        experiment=None,
                        message=asked.message,
                    )
                return {
                    "job": None,
                    "created": False,
                    "elicitation": "not supported by this client",
                    "ask_the_user": asked.message,
                    "request": asked.request,
                    "then": "relay the question in chat, then call create_job again with the "
                    "same arguments plus user_answer (their reply, verbatim), decision "
                    f"(approved only if they clearly approved) and request={asked.request!r}",
                }
            else:
                given = {"user_answer": user_answer, "decision": decision, "request": request}
                missing = [n for n, v in given.items() if v is None]
                if missing:
                    raise ToolError(
                        "a relayed answer needs user_answer, decision and request together; "
                        f"missing: {', '.join(missing)}"
                    )
                if request != asked.request:
                    raise ToolError(_CHANGED_QUESTION)
                assert decision is not None and user_answer is not None
                verdict, said, source = decision, user_answer, "relayed by agent"
            approval = Approval(
                subject=asked.subject,
                decision=verdict,
                source=source,
                timestamp=utc_now(),
                user_answer=said,
                evidence=(asked.message,),
            )
        with creation_lock(services.jobs_root):
            if compose(*arguments).message != asked.message:
                if relayed:
                    raise ToolError(_CHANGED_QUESTION)
                return dict(CHANGED)
            if approval is not None and asked.blocked and verdict != "approved":
                return refused(asked, approval, reason)
            result = created(asked, verdict == "approved", approval, **options)
        services.show_progress(result["job"])
        return result


_CHANGED_QUESTION = (
    "the question has changed since it was relayed (other arguments, or the jobs over these "
    "photos changed); call create_job without user_answer, decision and request for the "
    "current question, and relay that"
)
