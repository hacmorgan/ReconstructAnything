"""The Runner port: runs an experiment's configuration on an engine (spec 3.4).

A runner starts a queued experiment and returns at once; the caller then waits with a timeout,
or asks for status, and gets progress, the current node and a log excerpt. When the run ends the
runner records it (`finish_run`): succeeded, failed with a classified failure, or cancelled. It
never retries. `reattach` is called when a job is opened, so a run that outlived the server is
picked up again rather than restarted (spec test 9).

v1 has one adapter, `MeshroomRunner` (local Meshroom on enzo); a remote one comes later.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, NonNegativeFloat, NonNegativeInt, PositiveInt

from ..job import Job
from .experiment import ExperimentState, Failure, RunResult

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")


class RunnerError(RuntimeError):
    """The runner cannot do what was asked; the message says why and what to do instead."""


class RunInProgressError(RunnerError):
    """Another run of this job is live: one job runs one engine process at a time."""


class GpuHeldError(RunnerError):
    """A segmenter holds the GPU (Masking); the start can be retried once it is done."""


class RunProgress(BaseModel):
    """Where a run stands. `state` is running until the run has been recorded as ended."""

    model_config = _MODEL_CONFIG

    experiment: PositiveInt
    state: ExperimentState
    # The nodes this run computes (not already cached), and how many of them have finished.
    nodes_total: NonNegativeInt = 0
    nodes_done: NonNegativeInt = 0
    current_node: str | None = None
    cached: tuple[str, ...] = ()
    computed: tuple[str, ...] = ()
    log_excerpt: str = ""
    elapsed_seconds: NonNegativeFloat = 0.0
    free_bytes: int | None = None
    failure: Failure | None = None
    result: RunResult | None = None

    @property
    def finished(self) -> bool:
        return self.state != ExperimentState.RUNNING


class OrphanRun(BaseModel):
    """A live engine run of a job that no experiment is recorded as running."""

    model_config = _MODEL_CONFIG

    experiment: PositiveInt | None = None
    run_dir: str | None = None
    pid: PositiveInt | None = None
    message: str


class Reattachment(BaseModel):
    """What opening a job found: its running experiments, and any orphaned run."""

    model_config = _MODEL_CONFIG

    runs: tuple[RunProgress, ...] = ()
    orphan: OrphanRun | None = None


class Runner(Protocol):
    def start(self, job: Job, experiment_id: int, *, reason: str = "") -> RunProgress:
        """Launch a queued experiment, record it as running, and return without waiting."""
        ...

    def status(self, job: Job, experiment_id: int) -> RunProgress:
        """Progress now; records the run's end if it has ended."""
        ...

    def wait(self, job: Job, experiment_id: int, timeout: float) -> RunProgress:
        """Status once the run ends or `timeout` seconds pass, whichever is first."""
        ...

    def cancel(self, job: Job, experiment_id: int, *, reason: str) -> RunProgress:
        """Stop a running experiment and record it as cancelled."""
        ...

    def reattach(self, job: Job) -> Reattachment:
        """On job open: status of every running experiment, and leftovers of dead runs cleaned.

        A run holding the job's engine with no experiment recorded as running is reported as an
        orphan, never stopped here.
        """
        ...

    def stop_orphan(self, job: Job) -> bool:
        """Stop the orphaned run `reattach` reported; False if there is none."""
        ...
