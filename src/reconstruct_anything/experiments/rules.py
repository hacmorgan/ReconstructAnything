"""The hard rules the server enforces when an experiment starts (spec 4.3, 3.6).

1. **Budget**: a run that, with the runs already queued or running, would breach a hard budget
   limit needs a recorded approval of a projection at least as large (`covering_approval`).
2. **No blind full runs**: an S3 or S4 run needs an evaluated, successful S2 among its ancestors
   that differs from it only in resolution or camera subset, unless an override reason is given.
3. **Disk floor**: a run whose disk estimate, with the runs already queued or running, would leave
   less than the free-space floor (or breach the job quota) is refused. Nothing overrides this.
4. **Repeats**: a configuration whose fingerprint another experiment of this job already ran, or
   has queued or running, needs a rerun reason. An identical fingerprint is a full engine-cache
   hit, so a deliberate re-run (SfM is not bit-reproducible) must also invalidate the cached
   nodes; that is the runner's and pruning's concern (Tasks 18, 26), not this check's.

Every estimate is taken at its upper bound, and runs in flight count at theirs. That is
deliberately conservative: a running experiment's disk estimate still counts in full though its
writes are already reducing free space, so a start may be refused that would just have fit.
Advisory rules (the ask threshold, low-confidence traits) are the playbook's, not the server's.

`start_experiment` also takes an `admission` check (Task 17's free-VRAM admission), run under
the same lock hold; its problems are refusals like the rules', unless an admission override
reason is given: then they are recorded on the start as overridden warnings. Running out of GPU
memory is a classified failure that destroys nothing, so this may be overridden; the disk floor
may not.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt

from ..engine.catalogue import CatalogueError, load_catalogue
from ..engine.fingerprint import is_resource_parameter, non_default
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import RESOLUTION_PARAMETERS, Stage, nodes_for
from ..job import Actor, BudgetUsage, Job
from ..storage import DiskCheck, StoragePolicy, check_disk, job_usage
from ..storage.policy import FreeSpace, disk_free
from .experiment import (
    IN_FLIGHT,
    CostEstimate,
    Experiment,
    ExperimentRecord,
    ExperimentState,
    StartRecord,
    add_usage,
    ancestors,
    check_transition,
    committed_starts,
    covering_approval,
    find_experiment,
    get_experiment,
    list_experiments,
    projected_usage,
    queue_experiment,
)

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

Rule = Literal["budget", "no-blind-full-run", "disk", "repeat", "admission"]
FULL_STAGES = frozenset({Stage.S3, Stage.S4})

# Extra admission for a start, given the experiment and its estimate: the problems, if any.
Admission = Callable[[Experiment, CostEstimate], Sequence[str]]


class Refusal(BaseModel):
    model_config = _MODEL_CONFIG

    rule: Rule
    message: str


class StartCheck(BaseModel):
    """Every rule's verdict on one start; `refusals` is empty when the start may go ahead."""

    model_config = _MODEL_CONFIG

    experiment: PositiveInt
    refusals: tuple[Refusal, ...]
    spend: BudgetUsage
    committed: BudgetUsage
    projected: BudgetUsage
    over_budget: tuple[str, ...] = ()
    approval: NonNegativeInt | None = None
    preview: PositiveInt | None = None
    preview_rejections: tuple[str, ...] = ()
    repeats: tuple[PositiveInt, ...] = ()
    disk: DiskCheck
    # Admission problems an admission override reason turned from refusals into warnings.
    admission_warnings: tuple[str, ...] = ()

    @property
    def allowed(self) -> bool:
        return not self.refusals


class StartRefusedError(Exception):
    """A start broke one or more hard rules; `check` holds every refusal."""

    def __init__(self, check: StartCheck) -> None:
        self.check = check
        reasons = "; ".join(f"[{r.rule}] {r.message}" for r in check.refusals)
        super().__init__(f"Experiment {check.experiment} cannot start: {reasons}")


# --- rule 2: no blind full runs -------------------------------------------------------------


def preview_differences(preview: ExperimentRecord, full: ExperimentRecord) -> tuple[str, ...]:
    """How `full` differs from `preview` beyond resolution and camera subset; empty if it doesn't.

    Every setting of the S2 graph's nodes is compared (sparse ones too: a preview of a different
    SfM previewed a different reconstruction), except the resolution parameters and parameters
    that only set threads or GPUs. Each preview image must be in the full run with the same
    content, so re-curating an image at the same path is caught.

    Previews always run on Meshroom. For an OpenMVS full run only the nodes both graphs run are
    compared (the sparse stage and PrepareDenseScene): the preview showed that this solve and
    these undistorted images densify, and Meshroom's dense settings do not apply to OpenMVS.
    """
    before_config, after_config = preview.configuration, full.configuration
    if before_config.stage != Stage.S2:
        return (f"it targets {before_config.stage}, not S2",)
    if before_config.engine_version != after_config.engine_version:
        return (
            f"it ran engine {before_config.engine_version}, this run uses "
            f"{after_config.engine_version}",
        )
    try:
        catalogue = load_catalogue(after_config.engine_version)
    except CatalogueError as err:
        return (str(err),)
    differences: list[str] = []
    full_images = dict(full.image_sha256)
    missing = sorted(p for p, _ in preview.image_sha256 if p not in full_images)
    if missing:
        differences.append(f"it used images this run does not: {missing}")
    changed = sorted(
        p for p, sha in preview.image_sha256 if p in full_images and full_images[p] != sha
    )
    if changed:
        differences.append(f"images whose content changed since it ran: {changed}")
    if before_config.mask_set != after_config.mask_set:
        differences.append("its mask set differs")
    preview_types = {n.type for n in nodes_for(Stage.S2)} & {
        n.type for n in nodes_for(after_config.stage, after_config.dense_engine)
    }

    def compared(config: PipelineConfiguration) -> dict[str, object]:
        settings = (
            (s.path, s.value)
            for s in config.settings
            if s.node_type in preview_types
            and s.path not in RESOLUTION_PARAMETERS
            and not is_resource_parameter(s.path, catalogue)
        )
        return non_default(settings, catalogue)

    before, after = compared(before_config), compared(after_config)
    for path in sorted(set(before) | set(after)):
        if before.get(path) != after.get(path):
            differences.append(f"'{path}' is {before.get(path)!r} there, {after.get(path)!r} here")
    return tuple(differences)


def _preview_rule(
    experiments: tuple[Experiment, ...], experiment: Experiment, override_reason: str | None
) -> tuple[int | None, tuple[str, ...], Refusal | None]:
    if experiment.record.stage not in FULL_STAGES:
        return None, (), None
    rejected: list[str] = []
    for ancestor in ancestors(experiments, experiment):
        if ancestor.record.stage != Stage.S2:
            continue
        if ancestor.state != ExperimentState.EVALUATED or ancestor.failure is not None:
            how = "failed" if ancestor.failure is not None else ancestor.state
            rejected.append(f"S2 experiment {ancestor.id} is {how}, not evaluated successfully")
            continue
        differences = preview_differences(ancestor.record, experiment.record)
        if not differences:
            return ancestor.id, (), None
        rejected.append(f"S2 experiment {ancestor.id} differs: {'; '.join(differences)}")
    if not rejected:
        rejected.append("there is no S2 experiment among its ancestors")
    if override_reason is not None and override_reason.strip():
        return None, tuple(rejected), None
    return (
        None,
        tuple(rejected),
        Refusal(
            rule="no-blind-full-run",
            message=(
                f"a {experiment.record.stage} run needs an evaluated S2 ancestor whose settings "
                f"differ only in resolution ({', '.join(sorted(RESOLUTION_PARAMETERS))}) or "
                f"camera subset ({'; '.join(rejected)}). Run and evaluate an S2 preview of this "
                "configuration first, or give an override reason"
            ),
        ),
    )


# --- the check ------------------------------------------------------------------------------


def budget_overrun(
    job: Job, experiments: tuple[Experiment, ...], experiment: Experiment, spend: BudgetUsage
) -> tuple[str, ...]:
    """The hard limits that `spend` on top of the runs already queued or running would breach;
    starting past any of them needs a recorded approval."""
    in_flight = committed_starts(experiments, excluding=experiment.id)
    return tuple(job.record.budget.would_exceed(add_usage(*(s.spend for s in in_flight), spend)))


def _check(
    job: Job,
    experiments: tuple[Experiment, ...],
    experiment: Experiment,
    estimate: CostEstimate,
    *,
    policy: StoragePolicy,
    override_reason: str | None,
    rerun_reason: str | None,
    free_space: FreeSpace,
    job_bytes: int | None,
    admission: Admission | None,
    admission_override_reason: str | None,
) -> StartCheck:
    refusals: list[Refusal] = []
    in_flight = committed_starts(experiments, excluding=experiment.id)

    spend = estimate.spend()
    committed = add_usage(*(s.spend for s in in_flight))
    projected = projected_usage(job, experiments, experiment, spend)
    over = budget_overrun(job, experiments, experiment, spend)
    approval = covering_approval(job, experiment, projected) if over else None
    if over and approval is None:
        refusals.append(
            Refusal(
                rule="budget",
                message=(
                    f"its estimate (up to {spend.wall_clock.total_seconds() / 3600:.2f} h), with "
                    f"{len(in_flight)} run(s) already queued or running, exceeds the remaining "
                    f"{', '.join(over)} budget, and no recorded approval covers the job reaching "
                    f"{projected.gpu_hours:.2f} GPU-hours and {projected.iterations} "
                    "iteration(s). Request approval for this estimate, or propose a cheaper "
                    "experiment"
                ),
            )
        )

    preview, rejections, refusal = _preview_rule(experiments, experiment, override_reason)
    if refusal:
        refusals.append(refusal)

    committed_disk = sum(s.estimate.disk_upper_bytes for s in in_flight)
    used = job_usage(job.paths).total if job_bytes is None else job_bytes
    disk = check_disk(
        policy,
        estimate.disk_upper_bytes + committed_disk,
        job_bytes=used,
        free_space=free_space,
    )
    if not disk.allowed:
        refusals.append(
            Refusal(
                rule="disk",
                message=(
                    f"its disk estimate (with {len(in_flight)} run(s) already queued or running) "
                    f"{disk.reason}. Free space or prune experiments; the floor cannot be "
                    "overridden"
                ),
            )
        )

    repeats = tuple(
        e.id
        for e in experiments
        if e.id != experiment.id
        and (e.ran or e.state in IN_FLIGHT)
        and e.record.fingerprint == experiment.record.fingerprint
    )
    if repeats and not (rerun_reason or "").strip():
        refusals.append(
            Refusal(
                rule="repeat",
                message=(
                    f"experiment(s) {list(repeats)} already ran or will run this exact "
                    f"configuration (fingerprint {experiment.record.fingerprint[:12]}). Change the "
                    "configuration, or give a rerun reason: SfM is not bit-reproducible, so a "
                    "re-run must be deliberate"
                ),
            )
        )

    problems = tuple(admission(experiment, estimate)) if admission is not None else ()
    overridden = bool((admission_override_reason or "").strip())
    if not overridden:
        refusals.extend(Refusal(rule="admission", message=p) for p in problems)

    return StartCheck(
        experiment=experiment.id,
        refusals=tuple(refusals),
        spend=spend,
        committed=committed,
        projected=projected,
        over_budget=over,
        approval=approval,
        preview=preview,
        preview_rejections=rejections,
        repeats=repeats,
        disk=disk,
        admission_warnings=problems if overridden else (),
    )


def check_start(
    job: Job,
    experiment_id: int,
    estimate: CostEstimate,
    *,
    policy: StoragePolicy,
    override_reason: str | None = None,
    rerun_reason: str | None = None,
    free_space: FreeSpace = disk_free,
    job_bytes: int | None = None,
    admission: Admission | None = None,
    admission_override_reason: str | None = None,
) -> StartCheck:
    """Every hard rule's verdict on starting the experiment now; writes nothing.

    `job_bytes` defaults to the job directory's measured usage.
    """
    experiments = list_experiments(job)
    experiment = find_experiment(experiments, experiment_id)
    check_transition(experiment, ExperimentState.QUEUED)
    return _check(
        job,
        experiments,
        experiment,
        estimate,
        policy=policy,
        override_reason=override_reason,
        rerun_reason=rerun_reason,
        free_space=free_space,
        job_bytes=job_bytes,
        admission=admission,
        admission_override_reason=admission_override_reason,
    )


def start_experiment(
    job: Job,
    experiment_id: int,
    estimate: CostEstimate,
    *,
    policy: StoragePolicy,
    override_reason: str | None = None,
    rerun_reason: str | None = None,
    actor: Actor = "agent",
    reason: str,
    free_space: FreeSpace = disk_free,
    job_bytes: int | None = None,
    admission: Admission | None = None,
    admission_override_reason: str | None = None,
) -> Experiment:
    """Queue the experiment if every hard rule allows it; StartRefusedError otherwise.

    The rules (and `admission`) are checked and the start ledgered under one hold of the job
    lock. The estimate should be fresh (made at start time); it is recorded with the start.
    """
    with job.locked():
        job.check_current()
        experiments = list_experiments(job)
        experiment = find_experiment(experiments, experiment_id)
        check_transition(experiment, ExperimentState.QUEUED)
        check = _check(
            job,
            experiments,
            experiment,
            estimate,
            policy=policy,
            override_reason=override_reason,
            rerun_reason=rerun_reason,
            free_space=free_space,
            job_bytes=job_bytes,
            admission=admission,
            admission_override_reason=admission_override_reason,
        )
        if not check.allowed:
            raise StartRefusedError(check)
        overridden = experiment.record.stage in FULL_STAGES and check.preview is None
        start = StartRecord(
            estimate=estimate,
            spend=check.spend,
            projected=check.projected,
            approval=check.approval,
            preview=check.preview,
            override_reason=override_reason if overridden else None,
            preview_rejections=check.preview_rejections if overridden else (),
            rerun_reason=rerun_reason if check.repeats else None,
            repeats=check.repeats,
            free_after_bytes=check.disk.free_after,
            admission_override_reason=(
                admission_override_reason if check.admission_warnings else None
            ),
            admission_overridden=check.admission_warnings,
        )
        queue_experiment(job, experiment, start, actor=actor, reason=reason)
    return get_experiment(job, experiment_id)
