"""The local Meshroom adapter of the Runner port (Spike 2's recipe; spec 3.4, 3.6, tests 9, 11, 14).

**Launch.** Each run gets `experiments/<id>/`: the prepared `graph.mg` and `project.mg`, and
`engine.mg`, the copy handed to the engine (it rewrites the file it is given). The engine runs
as `meshroom_compute engine.mg --cache <job>/cache --toNode <stage leaf>` when the stage graph
has one leaf. `--toNode` takes one node, and every stage of this pipeline also ends on the two
sparse converts, so in practice each runs as the whole stage graph without it (Spike 2). What
it will compute is worked out up front the way the engine does (`nodes_to_process`).

**Supervisor** (`supervisor.py`). The server does not own the engine process: a detached
supervisor does, in a session of its own. It survives the server, keeps the engine's exit code,
watches free space while nobody is waiting, and stops tools the engine orphaned. It never
writes the ledger; the server records a run's end from the files it leaves. If the supervisor
dies, the server's status polls take over the disk check.

**Run lock.** The server takes `<job>/.run.lock` (flock) before preparing a run and hands it to
the supervisor, which hands it to `meshroom_compute`; it is held while either lives. A second
start is refused, and "can the lock be taken" is the liveness test. PIDs are only used to
signal, after their start time and boot are matched (`_procs.py`). After the run lock, a start
takes the machine's GPU lock shared until the engine is launched; a segmenter refining masks
holds it exclusively, and the start is then refused with `GpuHeldError` (`capture/segmenter.py`).

**Progress** comes from the per-node status files in the precomputed node folders (stdout is
block-buffered). A node is reused if it was SUCCESS at launch and its start time is unchanged.

**Cancel** SIGTERMs the AliceVision children of `meshroom_compute`, found by parent PID, or
SIGINTs it between nodes; the run is recorded cancelled (unless it had in fact just finished:
then succeeded) and unfinished node folders are deleted, so the next run starts clean. The
supervisor does the same at the free-space floor (recorded with an out-of-disk failure).

**Reattach** (job open): each running experiment is polled once; a run whose lock is free has
ended and is recorded. With no live run, unfinished node folders (SUBMITTED/RUNNING left by a
dead engine block the next `meshroom_compute`) are deleted. A lock held with no running
experiment is an orphaned launch: reported, and stopped only on request (`stop_orphan`).

Caveats: `status` and `wait` can block for up to `cancel_timeout` when they have to stop a run
at the disk floor themselves (supervisor gone). Liveness probes take the lock for a moment, so
a start racing one can be refused as if a run were live; retrying is safe.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from datetime import timedelta
from pathlib import Path
from typing import Literal

from ..engine.graph_writer import PreparedProject, prepare_project
from ..engine.meshroom_api import MeshroomInstall
from ..engine.pipeline_config import PipelineConfiguration
from ..engine.stages import NODES, Stage, stage_of
from ..job import Job, StaleJobError
from ..storage import StoragePolicy
from ._procs import (
    process_alive,
    run_is_live,
    send_signal,
    try_gpu_lock,
    try_run_lock,
    wait_gone,
)
from .experiment import (
    Experiment,
    ExperimentState,
    Failure,
    InvalidTransitionError,
    RunIdentity,
    RunResult,
    finish_run,
    get_experiment,
    list_experiments,
    mark_running,
)
from .failures import (
    NodeFailure,
    classify_failure,
    disk_floor_failure,
    registration_failure,
    registration_warning,
    remedies,
)
from .node_status import (
    EXCERPT_LINES,
    FAILED_STATES,
    LOG_TAIL_LINES,
    SUCCESS,
    NodeStatus,
    chunk_files,
    clean_unfinished_nodes,
    folder_bytes,
    node_status,
    nodes_to_process,
    peak_vram_bytes,
    stage_leaves,
    tail,
)
from .runner import (
    GpuHeldError,
    OrphanRun,
    Reattachment,
    RunInProgressError,
    RunnerError,
    RunProgress,
)
from .supervisor import (
    CANCEL_FILE,
    COMPUTE_LOG,
    ENGINE_FILE,
    ENGINE_PROJECT,
    MODULE,
    OUTCOME_FILE,
    PLAN_FILE,
    SUPERVISOR_FILE,
    SUPERVISOR_LOG,
    CancelRequest,
    EngineInfo,
    Outcome,
    PlannedNode,
    ProcessInfo,
    RunPlan,
    check_disk_floor,
    free_space_function,
    now,
    read_model,
    request_cancel,
    run_driver,
    stop_run,
    write_model,
)

SFM_NODE = "StructureFromMotion_1"

Prepare = Callable[..., PreparedProject]
GpuMemory = Callable[[], tuple[int, int] | None]


def nvidia_smi_memory() -> tuple[int, int] | None:
    """`(used, free)` bytes on GPU 0, or None if nvidia-smi cannot tell."""
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        used, free = (int(v) * 2**20 for v in completed.stdout.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return used, free


def image_problems(experiment: Experiment) -> list[str]:
    """Images whose content is no longer what the experiment was recorded with."""
    problems = []
    for path, expected in experiment.record.image_sha256:
        try:
            digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        except OSError as err:
            problems.append(f"{path}: {err.strerror or err}")
            continue
        if digest != expected:
            problems.append(f"{path}: content changed since the experiment was recorded")
    return problems


def stage_reached(plan: RunPlan, statuses: Mapping[str, NodeStatus]) -> Stage | None:
    """The last stage, in order, whose nodes all succeeded or were not needed by the engine."""
    by_stage: dict[Stage, list[str]] = {}
    for node in plan.nodes:
        by_stage.setdefault(stage_of(node.name, plan.stage), []).append(node.name)
    reached = None
    for stage in Stage:
        if stage not in by_stage:
            continue
        if not all(
            statuses[n].state == SUCCESS or n not in plan.to_execute for n in by_stage[stage]
        ):
            break
        reached = stage
    return reached


def _sfm_stats(folder: Path) -> dict | None:
    try:
        return json.loads((folder / "stats.json").read_text())
    except (OSError, ValueError):
        return None


def _vram_requirement(status: NodeStatus) -> int | None:
    from .cost_model import first_tile_requirement_bytes

    logs = chunk_files(status.folder, "log")
    if not logs:
        return None
    try:
        return first_tile_requirement_bytes(logs[0].read_text(errors="replace"))
    except OSError:
        return None


CACHE_CLEANED = "cache.cleaned"


class MeshroomRunner:
    """Runs experiments with the local `meshroom_compute`; see the module docstring."""

    def __init__(
        self,
        policy: StoragePolicy,
        *,
        install: MeshroomInstall | None = None,
        prepare: Prepare = prepare_project,
        poll_seconds: float = 1.0,
        launch_timeout: float = 60.0,
        cancel_timeout: float = 120.0,
        engine_env: Mapping[str, str] | None = None,
        hostname: str | None = None,
        gpu_memory: GpuMemory = nvidia_smi_memory,
        free_space_probe: str | None = None,
    ) -> None:
        self.policy = policy
        self.install = install or MeshroomInstall.from_env()
        self.prepare = prepare
        self.poll_seconds = poll_seconds
        self.launch_timeout = launch_timeout
        self.cancel_timeout = cancel_timeout
        self.engine_env = dict(engine_env or {})
        self.hostname = hostname or socket.gethostname()
        self.gpu_memory = gpu_memory
        # "module:function" (Path -> free bytes), importable by the supervisor; tests use it.
        self.free_space_probe = free_space_probe

    # --- starting ---

    def start(self, job: Job, experiment_id: int, *, reason: str = "") -> RunProgress:
        experiment = get_experiment(job, experiment_id)
        if experiment.state != ExperimentState.QUEUED:
            raise RunnerError(
                f"experiment {experiment_id} is {experiment.state}; only a queued experiment can "
                "be started (start_experiment queues it after checking the hard rules)"
            )
        configuration = experiment.record.configuration
        configuration.verify()
        problems = image_problems(experiment)
        if problems:
            raise RunnerError(
                f"experiment {experiment_id} cannot run: its images are not the ones it was "
                f"recorded with ({'; '.join(problems)}). Propose a new experiment over the "
                "current working copies"
            )
        lock_fd = try_run_lock(job.paths.run_lock_file)
        if lock_fd is None:
            orphan = self.orphan(job)
            hint = f" {orphan.message}" if orphan else ""
            raise RunInProgressError(
                f"another engine run of job {job.id} is live; wait for it or cancel it first.{hint}"
            )
        # Held until the engine is launched: a segmenter taking the GPU after that sees this
        # job's run lock held, and one holding it now makes this start wait for it.
        gpu_fd = try_gpu_lock(job.paths.gpu_lock_file, exclusive=False)
        if gpu_fd is None:
            os.close(lock_fd)
            raise GpuHeldError(
                f"a segmenter is using the GPU (a mask set being refined); experiment "
                f"{experiment_id} stays queued: start it again once the mask set is made"
            )
        try:
            job.check_current()
            running = [e.id for e in list_experiments(job) if e.state == ExperimentState.RUNNING]
            if running:
                raise RunInProgressError(
                    f"experiment {running[0]} is recorded as running; reattach to it (open the "
                    "job) and wait for it or cancel it first"
                )
            free = free_space_function(self.free_space_probe)(self.policy.hot_root)
            if free < self.policy.free_space_floor:
                raise RunnerError(
                    f"free space on the hot root is {free:,} bytes, below the "
                    f"{self.policy.free_space_floor:,}-byte floor; free space or prune first"
                )
            left = self._leftovers(job)
            if left:
                raise RunnerError(
                    f"cannot start experiment {experiment_id}: {'; '.join(left)}. Stop them "
                    "first; their folders must not be cleaned or reused under them"
                )
            # Also retries a cleanup that a contended lock skipped when the last run ended.
            clean_unfinished_nodes(job.paths.cache_dir)
            run_dir = job.paths.experiments_dir / str(experiment_id)
            # A run dir for a queued experiment is from a launch that never reached running;
            # with the run lock held, its engine (if any) is gone.
            shutil.rmtree(run_dir, ignore_errors=True)
            run_dir.mkdir(parents=True)
            plan = self._plan(job, experiment_id, configuration, run_dir)
            write_model(run_dir / PLAN_FILE, plan)
            engine = self._launch(run_dir, lock_fd)
        finally:
            os.close(gpu_fd)
            os.close(lock_fd)
        identity = RunIdentity(
            host=self.hostname,
            pid=engine.pid,
            # The supervisor's launch session; tools run in their own (see EngineInfo).
            process_group=engine.process_group,
            run_dir=str(run_dir),
            started_at=engine.started_at,
        )
        try:
            mark_running(job, experiment_id, identity, reason=reason)
        except BaseException:
            self._abandon(job, run_dir, engine)
            raise
        return self.status(job, experiment_id)

    def _plan(
        self,
        job: Job,
        experiment_id: int,
        configuration: PipelineConfiguration,
        run_dir: Path,
    ) -> RunPlan:
        cache_dir = job.paths.cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)
        prepared = self.prepare(configuration, run_dir, cache_dir, install=self.install)
        engine_project = run_dir / ENGINE_PROJECT
        shutil.copyfile(prepared.project_file, engine_project)
        nodes = tuple(
            PlannedNode(name=n, node_type=NODES[n].type, folder=str(prepared.resolved.folders[n]))
            for n in configuration.nodes
        )
        before = {n.name: node_status(n.name, n.node_type, Path(n.folder)) for n in nodes}
        self._check_reused_sfm(configuration, before)
        leaves = stage_leaves(configuration.nodes)
        to_execute = nodes_to_process(
            configuration.nodes, leaves, lambda n: before[n].state == SUCCESS
        )
        meshroom_leaves = stage_leaves(configuration.meshroom_nodes)
        command = [
            str(self.install.engine_root / "meshroom_compute"),
            str(engine_project),
            "--cache",
            str(cache_dir),
        ]
        if len(meshroom_leaves) == 1:
            command += ["--toNode", meshroom_leaves[0]]
        command, driver = self._engine_command(
            job, experiment_id, configuration, run_dir, nodes, to_execute, tuple(command)
        )
        # Measured last, after preparing: as close to launch as the server gets.
        gpu = self.gpu_memory()
        return RunPlan(
            experiment=experiment_id,
            stage=configuration.stage,
            driver=driver,
            command=tuple(command),
            cache_dir=str(cache_dir),
            nodes=nodes,
            to_execute=to_execute,
            cached_starts=tuple((n, s.start) for n, s in before.items() if s.state == SUCCESS),
            hot_root=str(self.policy.hot_root),
            floor_bytes=self.policy.free_space_floor,
            poll_seconds=self.poll_seconds,
            env=tuple(sorted(self.engine_env.items())),
            free_space_probe=self.free_space_probe,
            gpu_used_before_bytes=gpu[0] if gpu else None,
            gpu_free_before_bytes=gpu[1] if gpu else None,
        )

    def _engine_command(
        self,
        job: Job,
        experiment_id: int,
        configuration: PipelineConfiguration,
        run_dir: Path,
        nodes: tuple[PlannedNode, ...],
        to_execute: tuple[str, ...],
        meshroom_command: tuple[str, ...],
    ) -> tuple[tuple[str, ...], Literal["meshroom_compute", "openmvs"]]:
        """The command the supervisor launches; OpenMVS runs need `OpenMVSRunner`."""
        if configuration.dense_engine != "meshroom":
            raise RunnerError(
                f"experiment {experiment_id} uses the {configuration.dense_engine} dense engine; "
                "this runner only runs Meshroom (use OpenMVSRunner)"
            )
        return meshroom_command, "meshroom_compute"

    def _check_reused_sfm(
        self, configuration: PipelineConfiguration, before: Mapping[str, NodeStatus]
    ) -> None:
        """Refuse a dense run over a cached SfM that registered too few cameras."""
        sfm = before.get(SFM_NODE)
        if configuration.stage == Stage.S1 or sfm is None or sfm.state != SUCCESS:
            return
        stats = _sfm_stats(sfm.folder)
        failure = registration_failure(stats, SFM_NODE) if stats else None
        if failure is not None:
            raise RunnerError(
                f"cannot run {configuration.stage}: the cached sparse result it would reuse is "
                f"too thin ({failure.message}). Improve S1 first"
            )

    def _launch(self, run_dir: Path, lock_fd: int) -> EngineInfo:
        with (run_dir / SUPERVISOR_LOG).open("ab") as log:
            launcher = subprocess.Popen(
                [sys.executable, "-m", MODULE, str(run_dir), str(lock_fd)],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                pass_fds=(lock_fd,),
                start_new_session=True,
            )
        try:
            launcher.wait(timeout=self.launch_timeout)
        except subprocess.TimeoutExpired:
            launcher.kill()
            launcher.wait()
            self._stop_launch(run_dir)
            raise RunnerError(f"the run supervisor for {run_dir} did not start") from None
        deadline = time.monotonic() + self.launch_timeout
        while time.monotonic() < deadline:
            engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
            if engine is not None:
                return engine
            if read_model(run_dir / OUTCOME_FILE, Outcome) is not None:
                break
            time.sleep(0.05)
        self._stop_launch(run_dir)
        raise RunnerError(
            f"the engine did not start for {run_dir}:\n{tail(run_dir / SUPERVISOR_LOG, 20)}"
        )

    def _stop_launch(self, run_dir: Path) -> None:
        """Stop whatever a failed launch left running, by the PIDs it recorded."""
        supervisor = read_model(run_dir / SUPERVISOR_FILE, ProcessInfo)
        if supervisor is not None and process_alive(
            supervisor.pid, supervisor.start_ticks, supervisor.boot_id
        ):
            send_signal(supervisor.pid, supervisor.start_ticks, signal.SIGTERM)
            wait_gone(supervisor.pid, supervisor.start_ticks, 10)
        engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
        if engine is not None and process_alive(engine.pid, engine.start_ticks, engine.boot_id):
            stop_run(
                run_dir,
                run_driver(run_dir),
                engine.pid,
                engine.start_ticks,
                timeout=self.cancel_timeout,
            )

    def _abandon(self, job: Job, run_dir: Path, engine: EngineInfo) -> None:
        """Stop a launched engine whose run could not be recorded as running."""
        request_cancel(run_dir, CancelRequest(reason="requested", at=now(), message="abandoned"))
        stop_run(
            run_dir,
            run_driver(run_dir),
            engine.pid,
            engine.start_ticks,
            timeout=self.cancel_timeout,
        )
        self._wait_until_ended(job)
        self._cleanup(job)

    # --- watching ---

    def status(self, job: Job, experiment_id: int) -> RunProgress:
        experiment = get_experiment(job, experiment_id)
        if experiment.state != ExperimentState.RUNNING:
            return self._recorded(experiment)
        live = run_is_live(job.paths.run_lock_file)
        run_dir, plan = self._run_files(experiment)
        if live:
            if plan is None:
                return RunProgress(
                    experiment=experiment_id,
                    state=ExperimentState.RUNNING,
                    log_excerpt=f"the run is live but its plan in {run_dir} is not readable",
                )
            engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
            if engine is not None and not process_alive(
                engine.supervisor_pid, engine.supervisor_start_ticks, engine.boot_id
            ):
                check_disk_floor(run_dir, plan, engine)
            return self._progress(experiment, run_dir, plan, ExperimentState.RUNNING)
        return self._finalize(job, experiment, run_dir, plan)

    def wait(self, job: Job, experiment_id: int, timeout: float) -> RunProgress:
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            progress = self.status(job, experiment_id)
            remaining = deadline - time.monotonic()
            if progress.finished or remaining <= 0:
                return progress
            time.sleep(min(self.poll_seconds, remaining))

    def cancel(self, job: Job, experiment_id: int, *, reason: str) -> RunProgress:
        experiment = get_experiment(job, experiment_id)
        if experiment.state != ExperimentState.RUNNING:
            raise RunnerError(
                f"experiment {experiment_id} is {experiment.state}, not running; a queued "
                "experiment is cancelled with cancel_queued"
            )
        run_dir, plan = self._run_files(experiment)
        if run_is_live(job.paths.run_lock_file):
            request_cancel(run_dir, CancelRequest(reason="requested", at=now(), message=reason))
            engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
            if engine is not None:
                stop_run(
                    run_dir,
                    plan.driver if plan else run_driver(run_dir),
                    engine.pid,
                    engine.start_ticks,
                    timeout=self.cancel_timeout,
                )
            if not self._wait_until_ended(job):
                raise RunnerError(
                    f"experiment {experiment_id}'s engine did not stop within "
                    f"{self.cancel_timeout:.0f} s"
                )
        return self.status(job, experiment_id)

    def reattach(self, job: Job) -> Reattachment:
        runs = tuple(
            self.status(job, e.id)
            for e in list_experiments(job)
            if e.state == ExperimentState.RUNNING
        )
        lock_fd = try_run_lock(job.paths.run_lock_file)
        if lock_fd is not None:
            try:
                removed = (
                    [] if self._leftovers(job) else clean_unfinished_nodes(job.paths.cache_dir)
                )
            finally:
                os.close(lock_fd)
            if removed:
                with job.locked():
                    job.log_event(
                        "server",
                        CACHE_CLEANED,
                        "unfinished node folders left by earlier runs",
                        {"folders": [f.relative_to(job.paths.root).as_posix() for f in removed]},
                    )
        return Reattachment(runs=runs, orphan=None if runs else self.orphan(job))

    def orphan(self, job: Job) -> OrphanRun | None:
        """A live launch no experiment is recorded as running, or None.

        Only a launch that is surely abandoned counts: its experiment is still queued, its
        supervisor or engine is verified alive (start time and boot), and its run files are older
        than `launch_timeout`, so a start in progress in another server is never one.
        """
        if not run_is_live(job.paths.run_lock_file):
            return None
        experiments = {e.id: e for e in list_experiments(job)}
        if any(e.state == ExperimentState.RUNNING for e in experiments.values()):
            return None
        newest: tuple[float, Path] | None = None
        for name in (ENGINE_FILE, SUPERVISOR_FILE):
            for path in job.paths.experiments_dir.glob(f"*/{name}"):
                try:
                    mtime = path.stat().st_mtime
                except FileNotFoundError:
                    continue  # a run dir deleted meanwhile
                if newest is None or mtime > newest[0]:
                    newest = (mtime, path)
        if newest is None or time.time() - newest[0] < self.launch_timeout:
            return None
        run_dir = newest[1].parent
        experiment_id = int(run_dir.name) if run_dir.name.isdigit() else None
        experiment = experiments.get(experiment_id) if experiment_id is not None else None
        if experiment is None or experiment.state != ExperimentState.QUEUED:
            return None
        engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
        supervisor = read_model(run_dir / SUPERVISOR_FILE, ProcessInfo)
        engine_alive = engine is not None and process_alive(
            engine.pid, engine.start_ticks, engine.boot_id
        )
        supervisor_alive = supervisor is not None and process_alive(
            supervisor.pid, supervisor.start_ticks, supervisor.boot_id
        )
        if not (engine_alive or supervisor_alive):
            return None
        pid = engine.pid if engine_alive and engine else supervisor.pid if supervisor else None
        return OrphanRun(
            experiment=experiment_id,
            run_dir=str(run_dir),
            pid=pid,
            message=(
                f"The run lock is held by a launch of experiment {experiment_id} (PID {pid}) "
                "that was never recorded as running; stop it with stop_orphan."
            ),
        )

    def stop_orphan(self, job: Job) -> bool:
        """Stop an orphaned launch (see `orphan`), by the PIDs its run files recorded."""
        orphan = self.orphan(job)
        if orphan is None or orphan.run_dir is None:
            return False
        run_dir = Path(orphan.run_dir)
        request_cancel(run_dir, CancelRequest(reason="requested", at=now(), message="orphan"))
        self._stop_launch(run_dir)
        if not self._wait_until_ended(job):
            raise RunnerError(f"the orphaned run in {run_dir} did not stop")
        self._cleanup(job)
        return True

    def _wait_until_ended(self, job: Job) -> bool:
        deadline = time.monotonic() + self.cancel_timeout
        while run_is_live(job.paths.run_lock_file):
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.1)
        return True

    def _run_files(self, experiment: Experiment) -> tuple[Path, RunPlan | None]:
        run = experiment.run
        assert run is not None
        if run.host != self.hostname:
            raise RunnerError(
                f"experiment {experiment.id} runs on {run.host}, not {self.hostname}; it can "
                "only be watched from there"
            )
        run_dir = Path(run.run_dir)
        return run_dir, read_model(run_dir / PLAN_FILE, RunPlan)

    # --- reading a run ---

    def _statuses(self, plan: RunPlan) -> dict[str, NodeStatus]:
        return {n.name: node_status(n.name, n.node_type, Path(n.folder)) for n in plan.nodes}

    def _progress(
        self,
        experiment: Experiment,
        run_dir: Path,
        plan: RunPlan,
        state: ExperimentState,
        *,
        failure: Failure | None = None,
        result: RunResult | None = None,
    ) -> RunProgress:
        statuses = self._statuses(plan)
        cached_starts = dict(plan.cached_starts)
        computed = [
            n.name
            for n in plan.nodes
            if n.name in plan.to_execute
            or (n.name in cached_starts and statuses[n.name].start != cached_starts[n.name])
        ]
        cached = [n.name for n in plan.nodes if n.name in cached_starts and n.name not in computed]
        current = next((n for n in computed if statuses[n].state == "RUNNING"), None)
        excerpt = ""
        if current is not None:
            excerpt = statuses[current].log_tail(EXCERPT_LINES)
        elif failure is not None and failure.node is not None:
            excerpt = statuses[failure.node].log_tail(EXCERPT_LINES)
        if not excerpt:
            excerpt = tail(run_dir / COMPUTE_LOG, EXCERPT_LINES)
        engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
        if result is not None:
            elapsed = result.wall_clock.total_seconds()
        elif engine is not None:
            elapsed = max(0.0, (now() - engine.started_at).total_seconds())
        else:
            elapsed = 0.0
        return RunProgress(
            experiment=experiment.id,
            state=state,
            nodes_total=len(plan.to_execute),
            nodes_done=sum(statuses[n].state == SUCCESS for n in plan.to_execute),
            current_node=current,
            cached=tuple(cached),
            computed=tuple(computed),
            log_excerpt=excerpt,
            elapsed_seconds=elapsed,
            free_bytes=free_space_function(plan.free_space_probe)(Path(plan.hot_root)),
            failure=failure,
            result=result,
        )

    def _recorded(self, experiment: Experiment) -> RunProgress:
        """A run that has ended, as the ledger recorded it."""
        if experiment.run is not None and experiment.ran:
            run_dir = Path(experiment.run.run_dir)
            plan = read_model(run_dir / PLAN_FILE, RunPlan)
            if plan is not None:
                return self._progress(
                    experiment,
                    run_dir,
                    plan,
                    experiment.state,
                    failure=experiment.failure,
                    result=experiment.result,
                )
        return RunProgress(
            experiment=experiment.id,
            state=experiment.state,
            failure=experiment.failure,
            result=experiment.result,
        )

    # --- ending a run ---

    def _finalize(
        self, job: Job, experiment: Experiment, run_dir: Path, plan: RunPlan | None
    ) -> RunProgress:
        if plan is None:
            failure = Failure(
                failure_class="other",
                message=f"the run's files in {run_dir} are missing or unreadable",
                remedies=remedies("other"),
            )
            assert experiment.run is not None
            wall = max(now() - experiment.run.started_at, timedelta(0))
            result = RunResult(wall_clock=wall, gpu_hours=wall.total_seconds() / 3600)
            return self._record(job, experiment, "failed", result, failure)
        statuses = self._statuses(plan)
        cancel = read_model(run_dir / CANCEL_FILE, CancelRequest)
        outcome = read_model(run_dir / OUTCOME_FILE, Outcome)
        returncode = outcome.returncode if outcome else None
        finished = all(statuses[n].state == SUCCESS for n in plan.to_execute)
        failure: Failure | None
        warnings: tuple[str, ...] = ()
        state: Literal["succeeded", "failed", "cancelled"]
        if cancel is not None and not (finished and returncode == 0):
            state = "cancelled"
            failure = (
                disk_floor_failure(cancel.free_bytes or 0, cancel.floor_bytes or 0)
                if cancel.reason == "out-of-disk"
                else None
            )
        else:
            failure, warnings = self._judge(plan, statuses, run_dir, outcome)
            state = "failed" if failure else "succeeded"
        leftovers = self._after_run(run_dir, plan)
        result = self._result(plan, statuses, run_dir, outcome, (*warnings, *leftovers))
        reason = f"engine exited with {returncode}" if returncode is not None else ""
        progress = self._record(job, experiment, state, result, failure, reason=reason)
        # Skipped while anything may still run over a folder (`_leftovers`); retried later.
        self._cleanup(job)
        return progress

    def _leftovers(self, job: Job) -> tuple[str, ...]:
        """What earlier runs may have left running outside the engine (OpenMVS containers):
        while there is any, no unfinished folder is deleted. Nothing for Meshroom."""
        return ()

    def _after_run(self, run_dir: Path, plan: RunPlan) -> tuple[str, ...]:
        """Stop what a driver leaves behind besides node folders; warnings for whatever may
        still run (its folders are then not cleaned). Nothing for Meshroom."""
        return ()

    def _record(
        self,
        job: Job,
        experiment: Experiment,
        state: Literal["succeeded", "failed", "cancelled"],
        result: RunResult,
        failure: Failure | None,
        *,
        reason: str = "",
    ) -> RunProgress:
        try:
            finish_run(job, experiment.id, state, result, failure=failure, reason=reason)
        except InvalidTransitionError:
            pass  # recorded meanwhile; the ledger has the run's end
        except StaleJobError:
            # Fine only if another handle recorded the end; otherwise the caller must reopen.
            if get_experiment(job, experiment.id).state == ExperimentState.RUNNING:
                raise
        return self._recorded(get_experiment(job, experiment.id))

    def _judge(
        self,
        plan: RunPlan,
        statuses: Mapping[str, NodeStatus],
        run_dir: Path,
        outcome: Outcome | None,
    ) -> tuple[Failure | None, tuple[str, ...]]:
        returncode = outcome.returncode if outcome else None
        not_done = [n for n in plan.to_execute if statuses[n].state != SUCCESS]
        if not not_done and returncode in (0, None):
            sfm = statuses.get(SFM_NODE)
            # Only an SfM this run computed is judged: a reused one was judged by its own run.
            if sfm is None or SFM_NODE not in plan.to_execute:
                return None, ()
            stats = _sfm_stats(sfm.folder)
            if stats is None:
                return None, ()
            warning = registration_warning(stats, SFM_NODE)
            return registration_failure(stats, SFM_NODE), (warning,) if warning else ()
        engine_log = tail(run_dir / COMPUTE_LOG, LOG_TAIL_LINES)
        if outcome is None:
            engine_log += "\n(the engine and its supervisor ended without recording an exit code)"
        elif outcome.error:
            engine_log += "\n" + outcome.error
        failed = [n for n in not_done if statuses[n].state in FAILED_STATES]
        first = statuses[(failed or not_done)[0]] if (failed or not_done) else None
        node_failure = (
            NodeFailure(
                node=first.name,
                node_type=first.node_type,
                status=first.state,
                return_code=first.return_code,
                log_tail=first.log_tail(),
            )
            if first
            else None
        )
        failure = classify_failure(
            node_failure, engine_log=engine_log, engine_returncode=returncode
        )
        return failure, ()

    def _result(
        self,
        plan: RunPlan,
        statuses: Mapping[str, NodeStatus],
        run_dir: Path,
        outcome: Outcome | None,
        warnings: tuple[str, ...],
    ) -> RunResult:
        engine = read_model(run_dir / ENGINE_FILE, EngineInfo)
        ended = outcome.ended_at if outcome else now()
        started = engine.started_at if engine else ended
        wall = max(ended - started, timedelta(0))
        computed = tuple(n for n in plan.to_execute if statuses[n].state == SUCCESS)
        cached_starts = dict(plan.cached_starts)
        reused = tuple(
            n.name
            for n in plan.nodes
            if n.name in cached_starts and statuses[n.name].start == cached_starts[n.name]
        )
        baseline = plan.gpu_used_before_bytes
        vram = {n: v for n in computed if (v := peak_vram_bytes(statuses[n], baseline)) is not None}
        requirement = {
            n: v
            for n in plan.to_execute
            if statuses[n].node_type == "DepthMap" and (v := _vram_requirement(statuses[n]))
        }
        return RunResult(
            stage_reached=stage_reached(plan, statuses),
            wall_clock=wall,
            # v1 has one GPU slot, held for the whole run (CostEstimate.spend).
            gpu_hours=wall.total_seconds() / 3600,
            peak_vram_bytes=max(vram.values()) if vram else None,
            disk_bytes=sum(folder_bytes(statuses[n].folder) for n in plan.to_execute),
            node_seconds={n: statuses[n].elapsed_seconds for n in computed},
            node_peak_vram_bytes=vram,
            computed_nodes=computed,
            reused_nodes=reused,
            vram_free_at_start_bytes=plan.gpu_free_before_bytes,
            vram_requirement_bytes=requirement,
            warnings=warnings,
        )

    def _cleanup(self, job: Job) -> None:
        """Delete unfinished node folders; if a new run holds the lock, its start already did."""
        lock_fd = try_run_lock(job.paths.run_lock_file)
        if lock_fd is None:
            return
        try:
            if not self._leftovers(job):
                clean_unfinished_nodes(job.paths.cache_dir)
        finally:
            os.close(lock_fd)
