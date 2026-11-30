"""The Job's report: what was made, how the agent got there, and what to do next (spec 4.4, 6).

The report is Markdown at `JobPaths.report_file`, rendered from the Job's records and the
agent's own words (`ReportContent`: a summary, capture advice, open issues, notes on
experiments). Its sections:

1. **Header**: the prompt, the images, when the job ran, how it ended and the best experiment.
2. **Summary**, in the agent's words.
3. **Best experiment and its artefacts**: configuration, headline metrics, the engine outputs
   with their paths and whether they are still there (pruned and archived ones say so).
4. **Per-object deliverables**: the latest cut, per target: how it was separated (box, line or
   combined, with the line), each file with its dimensions and top-above-floor height (model
   units), and its previews.
5. **Goals**: the user's words, each goal and the best experiment's verdict.
6. **Lineage**: every experiment as a tree, each hypothesis and whether it held, its headline
   metrics or failure, its retention, and the agent's note on it.
7. **Approvals**: each decision with its source (asked in a dialog, or relayed by the agent),
   the user's answer and the message the user was shown.
8. **Tuning**: each commit made in the tuning viewer, with its values.
9. **Capture advice** and 10. **Open issues**, in the agent's words.
11. **Budget** and 12. **Storage**: usage against the limits; pins, prunes and archives.

Writing it is ledgered (`report.written`, with the agent's content, the file's hash and the
deliverable set it lists), so a report can be traced to what it was written from, and
rewritten. Everything else, the auto-prune at the end included, is read from the ledger, so a
report written later says the same. Free text is kept to one line in lists and can never start
a heading.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from datetime import timedelta
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveInt

from ._files import write_atomic
from .deliverables import REPORT_CITES, DeliverableSet, check_deliverables, latest_deliverables
from .evaluation.evidence import check_references, latest_evidence
from .evaluation.goals import current_goals, goal_verdicts
from .experiments import Experiment, LineageNode, lineage, list_experiments
from .job import Actor, Job
from .storage.policy import format_bytes
from .storage.prune import AUTO_PRUNE_REFUSED
from .storage.retention import JOB_ENDED, PRUNED, Retention, retention
from .tuning.commit import commits

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

REPORT_WRITTEN = "report.written"

OUTCOMES = {
    "satisfied": "Satisfied: the goals pass and the evidence was judged sufficient.",
    "budget-exhausted": "Budget exhausted: the best experiment so far is reported.",
    "plateau": "Plateau: consecutive experiments brought no meaningful improvement.",
    "capture-limited": "Capture-limited: the capture itself is the limit; see the capture advice.",
}


class ExperimentNote(BaseModel):
    model_config = _MODEL_CONFIG

    experiment: PositiveInt
    note: str = Field(min_length=1)


class ReportContent(BaseModel):
    """What only the agent can say; everything else comes from the Job's records."""

    model_config = _MODEL_CONFIG

    summary: str = Field(min_length=1)
    capture_advice: tuple[str, ...] = ()
    open_issues: tuple[str, ...] = ()
    experiment_notes: tuple[ExperimentNote, ...] = ()


def _inline(text: object) -> str:
    """Free text as one Markdown line: newlines collapse and a leading `#` or `>` is
    escaped, so the agent's or user's words cannot start a heading or a quote."""
    line = " ".join(str(text).split())
    return f"\\{line}" if line[:1] in ("#", ">") else line


def _paragraphs(text: str) -> str:
    """Free text as paragraphs: any line that would start a heading or quote is escaped."""
    rows = []
    for row in text.splitlines():
        stripped = row.lstrip()
        rows.append(f"\\{stripped}" if stripped[:1] in ("#", ">") else row)
    return "\n".join(rows)


def _cell(text: object) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _number(value: float) -> str:
    return f"{value:.4g}"


def _bullets(items: Iterable[str], empty: str) -> list[str]:
    rows = [f"- {_inline(item)}" for item in items]
    return rows or [empty]


def _hours(value: float | int | timedelta | None) -> str:
    if value is None:
        return "no limit"
    if isinstance(value, timedelta):
        return f"{value.total_seconds() / 3600:.2f} h"
    return _number(value) if isinstance(value, float) else str(value)


# --- sections -------------------------------------------------------------------------------


def _header(job: Job, held: Retention, refused: str | None) -> list[str]:
    record = job.record
    lines = [
        f"# Reconstruction report: {job.id}",
        "",
        f"- **Prompt**: {_inline(record.prompt)}",
        f"- **Images**: `{record.data_path}`",
        f"- **Created**: {record.created_at:%Y-%m-%d %H:%M} UTC",
    ]
    if held.ended is None:
        lines.append("- **Status**: not ended; this is a draft")
    else:
        lines.append(f"- **Ended**: {held.ended.at:%Y-%m-%d %H:%M} UTC")
        lines.append(f"- **Outcome**: {OUTCOMES[held.ended.outcome]}")
    best = held.best
    lines.append(f"- **Best experiment**: {best if best is not None else 'none named'}")
    if refused:
        lines.append(f"- **Auto-prune**: not done ({_inline(refused)}); run prune later")
    return lines


def _configuration(experiment: Experiment) -> list[str]:
    configuration = experiment.record.configuration
    overrides = sum(
        1
        for s in (*configuration.settings, *configuration.openmvs_settings)
        if s.source == "override"
    )
    recipes = ", ".join(f"{r.id} v{r.version}" for r in configuration.recipes) or "none"
    hypothesis = experiment.record.hypothesis
    return [
        f"- Stage {configuration.stage}, dense engine {configuration.dense_engine}, recipes "
        f"{recipes}, {overrides} one-off override(s)",
        f"- Hypothesis: {_inline(hypothesis.change)}; expected {_inline(hypothesis.expectation)}",
        f"- State: {experiment.state}"
        + (f"; failed: {_inline(experiment.failure.message)}" if experiment.failure else ""),
    ]


def _best(job: Job, experiments: dict[int, Experiment], held: Retention) -> list[str]:
    lines = ["## Best experiment and its artefacts", ""]
    if held.best is None:
        return [*lines, "No best experiment has been named (the job ends naming one)."]
    experiment = experiments[held.best]
    lines += [f"Experiment {held.best} ({held.class_of(held.best)}).", ""]
    lines += _configuration(experiment)
    evidence = latest_evidence(job, held.best)
    if evidence is None:
        return [*lines, "", "No evidence was collected for it."]
    headline = evidence.headline()
    if headline:
        lines.append(
            "- Headline metrics: " + ", ".join(f"{k} {_number(v)}" for k, v in headline.items())
        )
    problems = dict(_split(check_references(job, evidence)))
    lines += ["", "| Artefact | Path | Size | Status |", "|---|---|---|---|"]
    for artefact in evidence.artefacts:
        status = problems.get(artefact.key, "present")
        lines.append(
            f"| {artefact.key} | `{artefact.path}` | {format_bytes(artefact.bytes)} | "
            f"{_cell(status)} |"
        )
    return lines


def _split(problems: Iterable[str]) -> Iterable[tuple[str, str]]:
    for problem in problems:
        label, _, text = problem.partition(": ")
        yield label, text


def _deliverables(job: Job, recorded: DeliverableSet | None) -> list[str]:
    lines = ["## Per-object deliverables", ""]
    if recorded is None:
        return [*lines, "None were cut."]
    lines += [
        f"Cut {recorded.version} in `{recorded.folder}`, against object frame "
        f"{recorded.frame_version}; the floor was removed up to {_number(recorded.floor_cut)} "
        "above it. Files are in the SfM frame; lengths are model units (there is no scale). "
        f"Plan view of every cut: `{recorded.overview.path}`.",
    ]
    for problem in check_deliverables(job, recorded):
        lines.append(f"- Note: {problem}")
    for deliverable in recorded.deliverables:
        lines += ["", f"### {deliverable.label}", ""]
        if deliverable.method == "box":
            lines.append("Cut with its box: no other target's box overlaps it.")
        elif deliverable.method == "line":
            lines.append("Separated from its neighbours by plan-view lines through the gap:")
        else:
            lines.append(
                f"These targets touch, so they are delivered together: "
                f"{', '.join(map(str, deliverable.targets))}."
            )
        for line in deliverable.lines:
            lines.append(
                f"- {line.first} | {line.second}: normal ({line.normal[0]:.4f}, "
                f"{line.normal[1]:.4f}) at {line.angle_deg:.2f} degrees, offset "
                f"{_number(line.offset)}, through a gap of {_number(line.gap)}"
            )
        lines.extend(f"- {note}" for note in deliverable.notes)
        if not deliverable.files:
            lines.append("- No files: nothing of any source was inside the cut.")
            continue
        lines += [
            "",
            "| File | From | Points | Faces | Depth x width x height | Top above floor | "
            "Previews |",
            "|---|---|---|---|---|---|---|",
        ]
        for cut in deliverable.files:
            depth, width, height = cut.dimensions
            lines.append(
                f"| `{cut.path}` | experiment {cut.experiment}, {cut.role} ({cut.engine}) | "
                f"{cut.points} | {cut.faces if cut.faces is not None else ''} | "
                f"{_number(depth)} x {_number(width)} x {_number(height)} | "
                f"{_number(cut.top_above_floor)} | `{cut.plan_preview.path}`, "
                f"`{cut.side_preview.path}` |"
            )
    return lines


def _goals(job: Job, best: int | None) -> list[str]:
    lines = ["## Goals", ""]
    goals = current_goals(job)
    if goals is None:
        return [*lines, "The user stated no goals."]
    lines.append(f'The user\'s words: "{_inline(goals.stated)}"')
    lines.append("")
    verdicts = goal_verdicts(job, best) if best is not None else {}
    for goal in goals.goals:
        verdict = verdicts.get(goal.id)
        judged = (
            f"{verdict.verdict} ({verdict.actor}: {verdict.basis})"
            if verdict
            else "no verdict recorded on the best experiment"
        )
        lines.append(f"- **{goal.id}** ({goal.kind}): {_inline(goal.statement)}. {_inline(judged)}")
    return lines


def _lineage(
    nodes: Iterable[LineageNode],
    held: Retention,
    notes: dict[int, str],
    depth: int = 0,
) -> list[str]:
    lines = []
    for node in nodes:
        held_text = f"held: {node.hypothesis_held}" if node.hypothesis_held else "not judged"
        parts = [
            f"{'  ' * depth}- **Experiment {node.id}** ({node.stage}, {node.state}, "
            f"{held.class_of(node.id)}): {_inline(node.hypothesis.change)}; expected "
            f"{_inline(node.hypothesis.expectation)}. Hypothesis {held_text}."
        ]
        if node.failure_class:
            parts.append(f"Failure: {node.failure_class}.")
        if node.metrics:
            metrics = ", ".join(f"{k} {_number(v)}" for k, v in node.metrics)
            parts.append(f"Metrics: {metrics}.")
        if node.id in notes:
            parts.append(f"Note: {_inline(notes[node.id])}")
        lines.append(" ".join(parts))
        lines += _lineage(node.children, held, notes, depth + 1)
    return lines


def _approvals(job: Job) -> list[str]:
    lines = ["## Approvals", ""]
    approvals = job.record.approvals
    if not approvals:
        return [*lines, "No approvals were asked for."]
    for a in approvals:
        lines.append(
            f"- **{_inline(a.subject)}**: {a.decision}, {a.source}, "
            f'{a.timestamp:%Y-%m-%d %H:%M} UTC. Answer: "{_inline(a.user_answer or "")}".'
        )
        cited: list[str] = list(a.evidence)
        if a.evidence:
            # The question's text is stored as the approval's last evidence item.
            *cited, shown = a.evidence
            how = "Shown to the user" if a.source == "user (elicited)" else "Asked in chat"
            lines.append(f"  {how}:")
            lines.extend(f"  > {row}" for row in shown.splitlines())
        if cited:
            lines.append(f"  Evidence cited: {_inline('; '.join(cited))}")
    return lines


def _tuning(job: Job) -> list[str]:
    lines = ["## Tuning", ""]
    made = commits(job)
    if not made:
        return [*lines, "No tuning commits."]
    for c in made:
        chosen = ", ".join(
            f"{v.knob} = {v.value:g}" + ("" if v.stock is None else f" (stock {v.stock:g})")
            for v in c.values
        )
        lines.append(
            f"- **Experiment {c.experiment}**, {c.stopping_point}: {chosen}. "
            f"Source: user, in the tuning viewer, {c.at:%Y-%m-%d %H:%M} UTC."
        )
        if c.comment:
            lines.append(f"  Comment: {_inline(c.comment)}")
    return lines


def _budget(job: Job) -> list[str]:
    lines = ["## Budget", "", "| Resource | Used | Limit | Kind |", "|---|---|---|---|"]
    for line in job.record.budget.summary():
        lines.append(
            f"| {line.name} | {_hours(line.used)} | {_hours(line.limit)} | "
            f"{'hard' if line.hard else 'advisory'} |"
        )
    return lines


def _auto_prune(job: Job) -> tuple[str | None, str | None]:
    """From the ledger, after the job's end: what the auto-prune deleted, or why it was
    refused."""
    done = refused = None
    ended = False
    for entry in job.ledger.entries():
        if entry.action == JOB_ENDED:
            ended = True
        elif ended and entry.action == PRUNED and entry.details.get("auto"):
            experiments = ", ".join(map(str, entry.details["experiments"])) or "none"
            done = (
                f"Auto-prune at the end: experiments {experiments} to evidence-only, "
                f"{format_bytes(entry.details.get('bytes', 0))} of engine cache deleted"
            )
        elif ended and entry.action == AUTO_PRUNE_REFUSED:
            refused = entry.reason
    return done, refused


def _storage(held: Retention, auto_prune: str | None) -> list[str]:
    lines = ["## Storage", ""]
    lines.append(f"- Pinned: {', '.join(map(str, held.pinned)) or 'none'}")
    lines.append(f"- Pruned to evidence-only: {', '.join(map(str, held.pruned)) or 'none'}")
    if held.archives:
        lines.append(f"- Archived: {', '.join(held.archives)}")
    if auto_prune:
        lines.append(f"- {auto_prune}")
    return lines


# --- rendering and writing ------------------------------------------------------------------


def check_content(job: Job, content: ReportContent) -> None:
    """Refuse content the report cannot be written from; call it before ending the job, so
    a mistake never leaves an ended job without its report."""
    experiments = [e.id for e in list_experiments(job)]
    unknown = sorted({n.experiment for n in content.experiment_notes} - set(experiments))
    if unknown:
        raise ValueError(
            f"notes on experiments {unknown}, which the job does not have; experiments: "
            f"{', '.join(map(str, experiments)) or 'none'}"
        )


def render_report(job: Job, content: ReportContent) -> str:
    """The report as Markdown, from the Job as it stands and the agent's content."""
    check_content(job, content)
    held = retention(job)
    experiments = {e.id: e for e in list_experiments(job)}
    auto_prune, refused = _auto_prune(job)
    notes = {n.experiment: n.note for n in content.experiment_notes}
    sections = [
        _header(job, held, refused),
        ["## Summary", "", _paragraphs(content.summary)],
        _best(job, experiments, held),
        _deliverables(job, latest_deliverables(job)),
        _goals(job, held.best),
        ["## Lineage", "", *(_lineage(lineage(job), held, notes) or ["No experiments."])],
        _approvals(job),
        _tuning(job),
        ["## Capture advice", "", *_bullets(content.capture_advice, "None given.")],
        ["## Open issues", "", *_bullets(content.open_issues, "None.")],
        _budget(job),
        _storage(held, auto_prune),
    ]
    return "\n\n".join("\n".join(s) for s in sections) + "\n"


def write_report(
    job: Job,
    content: ReportContent,
    *,
    actor: Actor = "agent",
    reason: str,
) -> Path:
    """Render the report, write it to `report_file` (replacing any earlier one) and ledger it."""
    with job.locked():
        job.check_current()
        text = render_report(job, content)
        cited = latest_deliverables(job)
        data = text.encode("utf-8")
        path = job.paths.report_file
        write_atomic(path, data)
        job.log_event(
            actor,
            REPORT_WRITTEN,
            reason,
            {
                "file": path.relative_to(job.paths.root).as_posix(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "content": content.model_dump(mode="json"),
                REPORT_CITES: None if cited is None else cited.version,
            },
        )
    return path
