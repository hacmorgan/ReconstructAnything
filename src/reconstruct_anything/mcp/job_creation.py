"""create_job, and the user's approval it needs beyond the defaults (spec 3.1, 6).

A job whose hard limits are all at or below `DEFAULT_LIMITS`, over photos no open job covers, is
created without asking. Otherwise the user is asked, as `approvals` asks: in a dialog where the
client supports elicitation (either protocol generation), and only an accept with approve
ticked counts.

- **Limits above the defaults, or unlimited**: approved, the job gets the requested limits;
  otherwise it is still created, with each raised limit at its default, and the result says so.
- **A second open job over the same photos** (one that has not ended): approved, it is created;
  otherwise it is refused and the agent is pointed at the open job, on which the decline is
  recorded.

Without elicitation nothing is created: the question is returned for the agent to relay, with
a `request` token (a digest of the question). The agent calls create_job again with the same
arguments plus the user's reply verbatim, the decision and the token; the question is composed
again and the reply is accepted only if it is the same question, so it cannot be recorded
against limits or open jobs the user was not asked about. It is recorded "relayed by agent".

Either way the decision is recorded as a general approval (the question as its last evidence
item), in the new job, or in the open job when a second one is refused, so the report lists it.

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

from ..experiments.service import DEFAULT_LIMITS, job_records, open_job_records
from ..job import Approval, BudgetLimits, JobRecord
from ..job.job import ApprovalSource
from ..job.ledger import utc_now
from .approvals import ApprovalAnswer, Decision, outcome, supports_elicitation
from .services import Services, tool_errors
from .tools_job import Reason, budget_lines, capture_summary

# The hard limits, as BudgetLimits names them and as the user is shown them.
HARD_LIMITS = (
    ("max_iterations", "iterations"),
    ("max_wall_clock", "wall-clock hours"),
    ("max_gpu_hours", "GPU-hours"),
)
_DEFAULT_WALL_CLOCK_HOURS = (
    DEFAULT_LIMITS.max_wall_clock.total_seconds() / 3600 if DEFAULT_LIMITS.max_wall_clock else None
)


@dataclass(frozen=True)
class CreationAsked:
    """What creating this job needs the user to approve; `message` is None when nothing."""

    folder: Path
    limits: BudgetLimits
    raised: tuple[str, ...]
    open_jobs: tuple[str, ...]
    message: str | None = None
    subject: str = ""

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


def _question(
    folder: Path,
    limits: BudgetLimits,
    raised: tuple[str, ...],
    open_records: tuple[JobRecord, ...],
    reason: str,
) -> tuple[str, str]:
    """The dialog's message and the approval's subject."""
    if open_records:
        above = ", with limits above the defaults" if raised else ""
        lines = [f"Open a second job over {folder}{above}?"]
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
    if open_records:
        listed = "; ".join(f'{r.id} ("{_one_line(r.prompt)}")' for r in open_records)
        lines.append(f"Already open over these photos: {listed}.")
        lines.append(
            "If you do not approve, no job is created and the agent continues in the open one."
        )
        subjects.append(
            f"a second open job over {folder} (open: {', '.join(r.id for r in open_records)})"
        )
    else:
        lines.append("If you do not approve, the job is created with the default limits.")
    lines.append(f"Why the agent asks: {reason}")
    return "\n".join(lines), "; ".join(subjects)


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
        raised = _raised(limits)
        open_records = open_job_records(services.jobs_root, folder)
        asked = CreationAsked(
            folder=folder,
            limits=limits,
            raised=raised,
            open_jobs=tuple(r.id for r in open_records),
        )
        if not raised and not open_records:
            return asked
        message, subject = _question(folder, limits, raised, open_records, reason)
        return replace(asked, message=message, subject=subject)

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

    def created(
        asked: CreationAsked,
        limits: BudgetLimits,
        approval: Approval | None,
        *,
        prompt: str,
        reason: str,
        **options: Any,
    ) -> dict[str, Any]:
        earlier = [r.id for r in job_records(services.jobs_root, asked.folder)]
        job, capture = services.experiments.create_job_with_capture(
            asked.folder, prompt=prompt, limits=limits, actor="agent", reason=reason, **options
        )
        if approval is not None:
            with job.locked():
                job.check_current()
                job.record_approval(approval, reason=reason)
        result: dict[str, Any] = {
            "job": job.id,
            "created": True,
            "directory": str(job.paths.root),
            "budget": budget_lines(job),
            "limits": "requested" if limits == asked.limits else "defaults",
            "approval": None if approval is None else _approval_summary(approval),
            "capture": capture_summary(capture),
            "earlier_jobs_over_this_folder": earlier,
        }
        if limits != asked.limits:
            names = dict(HARD_LIMITS)
            result["note"] = (
                "the user did not approve the limits above the defaults "
                f"({', '.join(names[f] for f in asked.raised)}), so the job has the default "
                "limits for them; work within them, and tell the user if they prove too small"
            )
        return result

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
        Limits above the defaults (or unlimited), and a second open job over the same photos,
        are the user's to approve: where the client supports it they answer in a dialog the
        agent cannot answer. Not approved, raised limits fall back to the defaults and a
        second job is refused. Without elicitation nothing is created and the question is
        returned: relay it, then call again with user_answer, decision and request."""
        options: dict[str, Any] = {
            "prompt": prompt,
            "reason": reason,
            "name": name,
            "goals": goals,
            "ask_threshold_hours": ask_threshold_hours,
            "plateau_length": plateau_length,
        }
        relayed = (user_answer, decision, request) != (None, None, None)
        if asked.message is None:
            if relayed:
                raise ToolError(
                    "no approval is needed: these limits are within the defaults and no open "
                    "job covers these photos; call create_job without user_answer, decision "
                    "and request"
                )
            return created(asked, asked.limits, None, **options)
        source: ApprovalSource
        if supports_elicitation(ctx):
            now = compose(
                images,
                reason,
                max_iterations,
                max_wall_clock_hours,
                max_gpu_hours,
                token_budget,
                image_budget,
            )
            if now.message != asked.message:
                return {
                    "job": None,
                    "created": False,
                    "recorded": "nothing",
                    "why": "the jobs open over these photos changed while the user was "
                    "answering, so the answer is not to the question that now applies; call "
                    "create_job again",
                }
            verdict, said = outcome(answer)
            source = "user (elicited)"
        elif not relayed:
            return {
                "job": None,
                "created": False,
                "elicitation": "not supported by this client",
                "ask_the_user": asked.message,
                "request": asked.request,
                "then": "relay the question in chat, then call create_job again with the same "
                "arguments plus user_answer (their reply, verbatim), decision (approved only "
                f"if they clearly approved) and request={asked.request!r}",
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
                raise ToolError(
                    "the question has changed since it was relayed (other arguments, or the "
                    "jobs open over these photos changed); call create_job without "
                    "user_answer, decision and request for the current question, and relay that"
                )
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
        if asked.open_jobs and verdict != "approved":
            newest = asked.open_jobs[-1]
            job = services.job(newest)
            with job.locked():
                job.check_current()
                job.record_approval(approval, reason=reason)
            return {
                "job": None,
                "created": False,
                "approval": _approval_summary(approval),
                "open_jobs": list(asked.open_jobs),
                "next": f"the user did not approve a second job: continue in {newest} "
                f"(open_job(job_id={newest!r})), where their answer is recorded",
            }
        limits = asked.limits if verdict == "approved" else _within_defaults(asked.limits)
        return created(asked, limits, approval, **options)


def _approval_summary(approval: Approval) -> dict[str, Any]:
    return {
        "subject": approval.subject,
        "decision": approval.decision,
        "source": approval.source,
        "user_answer": approval.user_answer,
    }
