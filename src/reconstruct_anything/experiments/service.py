"""The domain calls an agent makes, composed: job → capture → propose → estimate → start → wait.

This is what the MCP tools (Tasks 27, 28) wrap, and what `scripts/run_job.py` drives. It holds
no state of its own: everything is read from the job directory on every call, so a fresh
service (a new server, a new script run) picks up where the last one left off.

- **Capture.** `prepare_capture` loads the image folder, records an inspection when the images
  differ from the last one recorded, makes working copies and records the `all` selection.
- **Estimates** come from a Cost Model that has learned every run this job has finished
  (`history_from` over the ledger), so the history grows with each run and needs no store of
  its own. Only nodes not already in the job cache with SUCCESS status are estimated: their
  folders are resolved the way the engine will (`prepare_project`) and read with
  `cached_fingerprints`. Image size comes from the inspected Image Set.
- **Starts** re-estimate at start time (the cache may have changed since the proposal), then
  check the hard rules with free-VRAM admission, then launch. A launch that fails leaves the
  experiment queued, with its estimate committed; `cancel_queued` releases it.

Lock rules: `configure_for_job` runs inside `propose_experiment`'s lock hold (or one taken
here); every other domain call here takes the lock itself, so none is called under `locked()`.
"""

from __future__ import annotations

import fcntl
import shutil
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ..capture import (
    ImageFacts,
    ImageSelection,
    ImageSet,
    RecordedInspection,
    create_selection,
    inspect_capture,
    latest_inspection,
    list_selections,
    load_image_set,
    prepare_working_copies,
    record_inspection,
)
from ..capture.masking import MaskSet
from ..engine.graph_writer import prepare_project
from ..engine.meshroom_api import MeshroomInstall
from ..engine.pipeline_config import (
    MaskSetInput,
    ObjectFrameBounds,
    Override,
    PipelineConfigError,
    PipelineConfiguration,
    configure_for_job,
    invalidated_stages,
)
from ..engine.recipes import RecipeLibrary, load_recipe_library
from ..engine.stages import DenseEngine, Stage, stage_of
from ..evaluation.object_frame import ObjectFrame, meshing_bounds
from ..evaluation.outputs import SFM_JSON_NODE
from ..job import Actor, BudgetLimits, Job, JobRecord, JobStateError
from ..storage import StoragePolicy
from ..storage.retention import refuse_if_ended, retention
from .cost_model import (
    DEFAULT_VRAM_MARGIN_BYTES,
    CostModel,
    CostSeed,
    ImageSize,
    RunEstimate,
    RunFacts,
    VramProbe,
    history_from,
    load_cost_seed,
    nvidia_smi_probe,
    vram_admission,
)
from .experiment import (
    Experiment,
    ExperimentRecord,
    ExperimentState,
    Hypothesis,
    LineageNode,
    cancel_queued,
    get_experiment,
    lineage,
    list_experiments,
    propose_experiment,
)
from .meshroom_runner import Prepare
from .node_status import cached_fingerprints
from .rules import start_experiment
from .runner import Reattachment, Runner, RunnerError, RunProgress

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

ALL_IMAGES = "all"
# A new job's hard limits unless the user gives others: room for a handful of S1/S2 iterations
# and one S3 on enzo's GTX 980, which the agent must ask about beyond.
DEFAULT_LIMITS = BudgetLimits(
    max_iterations=20, max_wall_clock=timedelta(hours=8), max_gpu_hours=4.0
)


class CaptureState(BaseModel):
    model_config = _MODEL_CONFIG

    image_set: ImageSet
    inspection: RecordedInspection
    selection: ImageSelection


class Proposal(BaseModel):
    """A recorded experiment with the estimate it was proposed with and what it re-runs."""

    model_config = _MODEL_CONFIG

    record: ExperimentRecord
    estimate: RunEstimate
    # Stages with work to re-run given the parent's run is cached (spec test 3); all of the
    # configuration's stages when it has no parent.
    invalidated_stages: tuple[Stage, ...]


class Started(BaseModel):
    model_config = _MODEL_CONFIG

    experiment: Experiment
    estimate: RunEstimate
    progress: RunProgress


def job_records(jobs_root: Path, data_path: Path | None = None) -> tuple[JobRecord, ...]:
    """The readable jobs under `jobs_root`, oldest first; with `data_path`, only those over the
    capture there."""
    wanted = None if data_path is None else str(data_path.resolve())
    found = []
    for job_file in sorted(jobs_root.expanduser().glob("*/job.json")):
        try:
            record = JobRecord.model_validate_json(job_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if wanted is None or record.data_path == wanted:
            found.append(record)
    return tuple(found)


class FolderJob(BaseModel):
    """A job over a capture, as a new job over the same capture must consider it."""

    model_config = _MODEL_CONFIG

    record: JobRecord
    # "unreadable": job.json names the capture but the job could not be opened or its ledger
    # read, so whether it ended is unknown.
    state: Literal["open", "ended", "unreadable"]
    # Hard limits with nothing left (BudgetLimits field names' budget-line names).
    used_up: tuple[str, ...] = ()
    # The subject of the job's last approval, when that was a decline.
    last_declined: str | None = None


def _used_up(job: Job) -> tuple[str, ...]:
    return tuple(
        line.name
        for line in job.record.budget.summary()
        if line.hard
        and line.remaining is not None
        and line.remaining <= (timedelta(0) if isinstance(line.remaining, timedelta) else 0)
    )


def folder_jobs(jobs_root: Path, data_path: Path) -> tuple[FolderJob, ...]:
    """The jobs over the capture at `data_path`, oldest first, with what a new job needs to
    know of each. A job.json that cannot be parsed names no capture, so it is not among them."""
    found = []
    for record in job_records(jobs_root, data_path):
        try:
            job = Job.open(jobs_root.expanduser(), record.id, read_only=True)
            ended = retention(job).ended is not None
        except (OSError, ValueError, JobStateError):
            found.append(FolderJob(record=record, state="unreadable"))
            continue
        approvals = job.record.approvals
        declined = (
            approvals[-1].subject if approvals and approvals[-1].decision == "declined" else None
        )
        found.append(
            FolderJob(
                record=job.record,
                state="ended" if ended else "open",
                used_up=_used_up(job),
                last_declined=declined,
            )
        )
    return tuple(found)


@contextmanager
def creation_lock(jobs_root: Path) -> Iterator[None]:
    """Held while a new job's checks against the jobs over its capture, and its creation, run,
    so two creations over one capture cannot both pass the checks."""
    root = jobs_root.expanduser()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".create.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def find_jobs(jobs_root: Path, data_path: Path) -> tuple[str, ...]:
    """Ids of the jobs under `jobs_root` over the capture at `data_path`, oldest first."""
    return tuple(r.id for r in job_records(jobs_root, data_path))


def megapixels(facts: Sequence[ImageFacts]) -> float:
    """The mean image size in megapixels, as the Cost Model takes it."""
    if not facts:
        raise ValueError("no images to take a size from")
    return sum(f.width * f.height for f in facts) / len(facts) / 1e6


def largest_size(facts: Sequence[ImageFacts]) -> ImageSize:
    """The largest width and the largest height, as DepthMap sizes its buffers (they may come
    from different images)."""
    if not facts:
        raise ValueError("no images to take a size from")
    return max(f.width for f in facts), max(f.height for f in facts)


class ExperimentService:
    """See the module docstring. `prepare` and `install` must be the runner's, so estimates
    resolve node folders exactly as the runs will."""

    def __init__(
        self,
        policy: StoragePolicy,
        runner: Runner,
        *,
        jobs_root: Path | None = None,
        library: RecipeLibrary | None = None,
        prepare: Prepare = prepare_project,
        install: MeshroomInstall | None = None,
        seed: CostSeed | None = None,
        probe: VramProbe = nvidia_smi_probe,
        vram_margin_bytes: int = DEFAULT_VRAM_MARGIN_BYTES,
    ) -> None:
        self.policy = policy
        self.runner = runner
        self.jobs_root = jobs_root or policy.jobs_root
        self.library = library or load_recipe_library()
        self.prepare = prepare
        self.install = install
        self.seed = seed or load_cost_seed()
        self.probe = probe
        self.vram_margin_bytes = vram_margin_bytes

    @classmethod
    def local(
        cls, policy: StoragePolicy, *, jobs_root: Path | None = None, **runner_options: Any
    ) -> ExperimentService:
        """A service over the local engines: Meshroom, and OpenMVS for its dense stages
        (`OpenMVSRunner`, which runs Meshroom configurations as `MeshroomRunner` does)."""
        from ..engine.openmvs.runner import OpenMVSRunner

        runner = OpenMVSRunner(policy, **runner_options)
        return cls(
            policy, runner, jobs_root=jobs_root, prepare=runner.prepare, install=runner.install
        )

    # --- jobs ---

    def create_job(
        self,
        images: Path,
        *,
        prompt: str,
        limits: BudgetLimits | None = None,
        name: str | None = None,
        goals: Sequence[str] = (),
        ask_threshold_hours: float | None = None,
        plateau_length: int = 3,
        actor: Actor = "server",
        reason: str = "",
    ) -> Job:
        if not images.is_dir():
            raise ValueError(f"{images} is not a folder of images")
        return Job.create(
            self.jobs_root,
            prompt=prompt,
            data_path=images,
            goals=goals,
            limits=limits or DEFAULT_LIMITS,
            ask_threshold_hours=ask_threshold_hours,
            plateau_length=plateau_length,
            name=name,
            actor=actor,
            reason=reason,
        )

    def create_job_with_capture(
        self, images: Path, *, prompt: str, **job_options: Any
    ) -> tuple[Job, CaptureState]:
        """Create a job and prepare its capture; a capture that cannot be prepared (no readable
        images, say) removes the new job, so no empty job is left to be found later."""
        job = self.create_job(images, prompt=prompt, **job_options)
        try:
            return job, self.prepare_capture(
                job,
                actor=job_options.get("actor", "server"),
                reason=job_options.get("reason") or "every image",
            )
        except BaseException:
            shutil.rmtree(job.paths.root, ignore_errors=True)
            raise

    def open_job(self, job_id: str) -> tuple[Job, Reattachment]:
        """Reopen a job and reattach to any run still in flight (spec test 9)."""
        job = Job.open(self.jobs_root, job_id)
        return job, self.runner.reattach(job)

    # --- capture ---

    def prepare_capture(
        self, job: Job, *, reason: str = "every image", actor: Actor = "server"
    ) -> CaptureState:
        """Inspect the capture, make working copies and record the `all` selection; idempotent.

        A new inspection is recorded only when the images differ from the last one's.
        """
        image_set = load_image_set(Path(job.record.data_path))
        if not image_set.images:
            raise ValueError(f"no readable images in {job.record.data_path}")
        selection = {s.name: s for s in list_selections(job).selections}.get(ALL_IMAGES)
        if selection is not None and set(selection.included) != {f.id for f in image_set.images}:
            raise ValueError(
                f"the '{ALL_IMAGES}' selection no longer matches the images in "
                f"{job.record.data_path}; create a new job for the changed capture"
            )
        inspection = latest_inspection(job)
        if inspection is None or inspection.report.image_set != image_set:
            inspection = record_inspection(
                job, inspect_capture(image_set), actor=actor, reason=reason
            )
        prepare_working_copies(job, image_set, actor=actor, reason=reason)
        if selection is None:
            selection = create_selection(job, image_set, name=ALL_IMAGES, reason=reason)
        return CaptureState(image_set=image_set, inspection=inspection, selection=selection)

    # --- configuring and estimating ---

    def configure(
        self,
        job: Job,
        stage: Stage | str,
        *,
        recipes: Sequence[str] = (),
        overrides: Sequence[Override] = (),
        selection: str = ALL_IMAGES,
        dense_engine: DenseEngine = "meshroom",
        mask_set: MaskSetInput | None = None,
        object_frame: ObjectFrameBounds | None = None,
    ) -> PipelineConfiguration:
        composed = self.library.compose(list(recipes))
        with job.locked():
            return configure_for_job(
                job,
                stage,
                composed,
                selection=selection,
                overrides=overrides,
                dense_engine=dense_engine,
                mask_set=mask_set,
                object_frame=object_frame,
            )

    def cost_model(self, job: Job) -> CostModel:
        """The seed plus every run this job has finished."""
        base = CostModel(seed=self.seed)
        facts = self._image_facts(job)

        def run_facts(experiment: Experiment) -> RunFacts | None:
            assert experiment.result is not None
            try:
                chosen = self._facts_for(job, experiment.record.configuration, facts)
            except (KeyError, ValueError):
                return None
            return RunFacts.for_run(
                experiment.record.configuration,
                experiment.result,
                megapixels=megapixels(chosen),
                image_size=largest_size(chosen),
            )

        return base.with_history(*history_from(base, list_experiments(job), run_facts))

    def node_folders(self, job: Job, configuration: PipelineConfiguration) -> dict[str, Path]:
        """Each node's cache folder, resolved as the engine will for a run of `configuration`."""
        with tempfile.TemporaryDirectory(prefix="ra-resolve-") as scratch:
            prepared = self.prepare(
                configuration, Path(scratch), job.paths.cache_dir, install=self.install
            )
        return dict(prepared.resolved.folders)

    def cached_nodes(self, job: Job, configuration: PipelineConfiguration) -> frozenset[str]:
        """The configuration's node fingerprints already in the job cache with SUCCESS."""
        return cached_fingerprints(configuration, self.node_folders(job, configuration))

    def resolve_queued(self, job: Job, experiment: Experiment) -> tuple[Path, ...]:
        """The cache folders a queued experiment's run will use (`storage.prune`'s
        `resolve_queued`), so a prune need not refuse while a run is queued."""
        return tuple(self.node_folders(job, experiment.record.configuration).values())

    def estimate(self, job: Job, configuration: PipelineConfiguration) -> RunEstimate:
        """What running `configuration` now would cost: only the nodes not cached."""
        chosen = self._facts_for(job, configuration, self._image_facts(job))
        return self.cost_model(job).estimate_run(
            configuration,
            cached_nodes=self.cached_nodes(job, configuration),
            megapixels=megapixels(chosen),
            image_size=largest_size(chosen),
        )

    # --- experiments ---

    def propose(
        self,
        job: Job,
        stage: Stage | str,
        *,
        hypothesis: Hypothesis,
        reason: str,
        recipes: Sequence[str] = (),
        overrides: Sequence[Override] = (),
        parent: int | None = None,
        selection: str = ALL_IMAGES,
        dense_engine: DenseEngine = "meshroom",
        mask_set: MaskSet | None = None,
        object_frame: ObjectFrame | None = None,
        tuning_commit: int | None = None,
    ) -> Proposal:
        """Validate, estimate and record an experiment. Never runs anything (spec 6).

        An Object Frame bounds meshing only in the solve it was derived from (frames are in
        their solve's arbitrary frame), and a Mask Set holds masks only for the views of the
        solve it was projected through, so either is refused for a configuration whose SfM
        differs. Refused (JobEndedError) once the Job has ended: its kept outputs may be
        archived.
        """
        refuse_if_ended(job, "propose an experiment")
        bounds = None if object_frame is None else meshing_bounds(object_frame)
        masks = None if mask_set is None else mask_set.engine_input(job)
        configuration = self.configure(
            job,
            stage,
            recipes=recipes,
            overrides=overrides,
            selection=selection,
            dense_engine=dense_engine,
            mask_set=masks,
            object_frame=bounds,
        )
        if object_frame is not None or mask_set is not None:
            self._check_solve(job, configuration, object_frame, mask_set)
        estimated = self.estimate(job, configuration)
        composed = self.library.compose(list(recipes))

        def configure() -> PipelineConfiguration:
            again = configure_for_job(
                job,
                stage,
                composed,
                selection=selection,
                overrides=overrides,
                dense_engine=dense_engine,
                mask_set=masks,
                object_frame=bounds,
            )
            if again.fingerprint != configuration.fingerprint:
                raise PipelineConfigError(
                    "the job's images or selection changed while the experiment was being "
                    "estimated; propose it again"
                )
            return again

        record = propose_experiment(
            job,
            configure,
            hypothesis=hypothesis,
            parent=parent,
            estimate=estimated.estimate,
            tuning_commit=tuning_commit,
            reason=reason,
        )
        if parent is None:
            changed = configured_stages(configuration)
        else:
            before = get_experiment(job, parent).record.configuration
            changed = invalidated_stages(before, configuration)
        return Proposal(record=record, estimate=estimated, invalidated_stages=changed)

    def _check_solve(
        self,
        job: Job,
        configuration: PipelineConfiguration,
        frame: ObjectFrame | None,
        mask_set: MaskSet | None,
    ) -> None:
        folders = self.node_folders(job, configuration)
        keys = {f"{f.parent.name}/{f.name}" for f in folders.values()}
        solve = ", ".join(
            [f"{f.parent.name}/{f.name}" for n, f in folders.items() if n == SFM_JSON_NODE]
            or sorted(keys)
        )
        if frame is not None and frame.sfm.node not in keys:
            raise PipelineConfigError(
                f"object frame {frame.version} was derived from {frame.derived_from} (SfM "
                f"output {frame.sfm.node or 'outside the job cache'}), not from this "
                f"configuration's solve ({solve}); its axes mean nothing here. Derive a frame "
                "from this solve, or keep the parent's SfM settings so its solve is reused"
            )
        if mask_set is not None and mask_set.sfm.node not in keys:
            raise PipelineConfigError(
                f"mask set {mask_set.version} ('{mask_set.name}') was projected through the SfM "
                f"output {mask_set.sfm.node or 'outside the job cache'}, not this "
                f"configuration's solve ({solve}); it holds masks only for the views that solve "
                "registered. Make a mask set from a frame of this solve, or keep the parent's "
                "SfM settings so its solve is reused"
            )

    def start(
        self,
        job: Job,
        experiment_id: int,
        *,
        reason: str,
        override_reason: str | None = None,
        rerun_reason: str | None = None,
        admission_override_reason: str | None = None,
    ) -> Started:
        """Re-estimate, check the hard rules (with free-VRAM admission), queue and launch.

        Returns at once with the run's first progress; StartRefusedError if a rule refuses. A
        launch the runner refuses (RunnerError) cancels the queued experiment, so its estimate
        stops counting against the budget and disk, and re-raises. Refused (JobEndedError) once
        the Job has ended.
        """
        refuse_if_ended(job, f"start experiment {experiment_id}")
        configuration = get_experiment(job, experiment_id).record.configuration
        estimated = self.estimate(job, configuration)
        experiment = start_experiment(
            job,
            experiment_id,
            estimated.estimate,
            policy=self.policy,
            override_reason=override_reason,
            rerun_reason=rerun_reason,
            reason=reason,
            admission=vram_admission(
                estimated, probe=self.probe, margin_bytes=self.vram_margin_bytes
            ),
            admission_override_reason=admission_override_reason,
        )
        try:
            progress = self.runner.start(job, experiment_id, reason=reason)
        except RunnerError as err:
            if get_experiment(job, experiment_id).state == ExperimentState.QUEUED:
                cancel_queued(job, experiment_id, actor="server", reason=f"launch failed: {err}")
            raise
        return Started(
            experiment=get_experiment(job, experiment.id), estimate=estimated, progress=progress
        )

    def status(self, job: Job, experiment_id: int) -> RunProgress:
        return self.runner.status(job, experiment_id)

    def wait(self, job: Job, experiment_id: int, timeout: float) -> RunProgress:
        return self.runner.wait(job, experiment_id, timeout)

    def cancel(self, job: Job, experiment_id: int, *, reason: str) -> RunProgress:
        """Cancel a queued experiment, or stop a running one through the runner."""
        if get_experiment(job, experiment_id).state == ExperimentState.QUEUED:
            cancel_queued(job, experiment_id, reason=reason)
            return self.runner.status(job, experiment_id)
        return self.runner.cancel(job, experiment_id, reason=reason)

    def stop_orphan(self, job: Job) -> bool:
        """Stop a launch no experiment is recorded as running (`Reattachment.orphan`)."""
        return self.runner.stop_orphan(job)

    def lineage(self, job: Job) -> tuple[LineageNode, ...]:
        return lineage(job)

    # --- image facts ---

    def _image_facts(self, job: Job) -> Mapping[str, ImageFacts]:
        inspection = latest_inspection(job)
        image_set = (
            inspection.report.image_set
            if inspection is not None
            else load_image_set(Path(job.record.data_path))
        )
        return {f.id: f for f in image_set.images}

    @staticmethod
    def _facts_for(
        job: Job, configuration: PipelineConfiguration, facts: Mapping[str, ImageFacts]
    ) -> list[ImageFacts]:
        root = job.paths.images_dir
        return [facts[Path(p).relative_to(root).as_posix()] for p in configuration.images]


def configured_stages(configuration: PipelineConfiguration) -> tuple[Stage, ...]:
    stages = {stage_of(n, configuration.stage) for n in configuration.nodes}
    return tuple(s for s in Stage if s in stages)
