"""What every tool group shares: the services it calls, job lookup, error text and images.

Tools are stateless: each call opens the job from disk afresh (`Services.job`), so a new server
or a fresh agent session picks up where the last one left off, and a change made meanwhile (the
command line pinning an experiment) is never overwritten by a stale handle.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from ..capture import SampleResult, SourceChangedError, WorkingCopyChangedError
from ..capture.segmenter import DevicePolicy, SegmenterChoice, SegmenterError
from ..engine.meshroom_api import MeshroomError
from ..engine.openmvs.runner import OpenMVSImageError
from ..evaluation.outputs import ConversionError
from ..experiments.cost_model import SeedLookupError, VramProbeError
from ..experiments.rules import StartRefusedError
from ..experiments.runner import RunnerError
from ..experiments.service import ExperimentService, job_records
from ..job import Job, JobStateError, NotRecordedError, StaleJobError
from ..render.renderer import SceneRenderer
from ..storage import StoragePolicy
from ..storage.archive import ArchiveError
from ..storage.prune import PruneRefusedError
from ..tuning.session import TuningHost
from ..watch.pane import PaneHost

logger = logging.getLogger(__name__)

SegmenterFactory = Callable[[DevicePolicy], SegmenterChoice]
# A renderer for one call, released when the call is done (the GPU one holds an EGL context).
RendererFactory = Callable[[], AbstractContextManager[SceneRenderer]]

# The domain's own failures, which say what was wrong and what to do instead. Anything else is
# a crash, which the SDK reports to the agent only by the tool's name.
_DOMAIN_ERRORS = (
    JobStateError,
    NotRecordedError,
    SeedLookupError,
    PruneRefusedError,
    RunnerError,
    StartRefusedError,
    SegmenterError,
    SourceChangedError,
    WorkingCopyChangedError,
    MeshroomError,
    ConversionError,
    OpenMVSImageError,
    ArchiveError,
    VramProbeError,
)
_PACKAGE = __name__.split(".", 1)[0] + "."
_LISTED_JOBS = 10


@dataclass(frozen=True)
class Services:
    policy: StoragePolicy
    experiments: ExperimentService
    # Builds the segmenter for refined masks; None when none is installed.
    segmenter: SegmenterFactory | None = None
    # None when the server cannot render (no images from evaluation tools).
    renderer: RendererFactory | None = None
    # Draws without the GPU (llvmpipe, a CPU stand-in), used while an engine run is live; None
    # when the server has none.
    software_renderer: RendererFactory | None = None
    # The tmux pane showing a job's progress; None outside tmux or when switched off.
    progress_pane: PaneHost | None = None
    # The tuning session; `serve` gives it the server's config file for the ssh host.
    tuning: TuningHost = field(default_factory=TuningHost)

    @property
    def jobs_root(self) -> Path:
        return self.experiments.jobs_root

    def show_progress(self, job_id: str) -> None:
        """Show the job's progress pane; never raises, since the pane must not change a tool's
        result."""
        if self.progress_pane is None:
            return
        try:
            self.progress_pane.show(job_id)
        except Exception:
            logger.warning("progress pane for job %s failed", job_id, exc_info=True)

    def job(self, job_id: str, *, read_only: bool = False) -> Job:
        """The job, opened afresh; a ToolError naming the known jobs if there is none.

        `read_only` for calls that change nothing: job.json is then never written.
        """
        if not (self.jobs_root / job_id / "job.json").is_file():
            known = [r.id for r in job_records(self.jobs_root)]
            listed = ", ".join(known[-_LISTED_JOBS:]) or "none"
            more = f" (newest {_LISTED_JOBS} of {len(known)})" if len(known) > _LISTED_JOBS else ""
            raise ToolError(
                f"no job {job_id!r} under {self.jobs_root}; jobs{more}: {listed}. "
                "Use list_jobs to find one, or create_job"
            )
        return Job.open(self.jobs_root, job_id, read_only=read_only)


def validation_text(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _raised_by_domain(err: BaseException) -> bool:
    """Whether the innermost frame that raised `err` is this package's own code."""
    tb = err.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    return str(tb.tb_frame.f_globals.get("__name__", "")).startswith(_PACKAGE)


def tool_errors[F: Callable[..., Any]](fn: F) -> F:
    """Report the domain's failures to the agent as tool errors, in their own words (which name
    what was wrong and the valid alternatives), never as a stack trace; each is also logged with
    its traceback on the server's stderr.

    A bare ValueError counts as the domain's only when this package raised it: refusing input
    with ValueError is the domain's convention, but one from a library (numpy, int()) is a bug.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except ValidationError as err:
            text = validation_text(err)
        except StaleJobError as err:
            text = (
                f"{err}: another change to the job was recorded while this call ran; call the "
                "tool again"
            )
        except _DOMAIN_ERRORS as err:
            text = str(err)
        except ValueError as err:
            if not _raised_by_domain(err):
                raise
            text = str(err)
        logger.warning("tool %s refused: %s", fn.__name__, text, exc_info=True)
        raise ToolError(text)

    return wrapper  # type: ignore[return-value]


def known(what: str, keys: Iterable[object]) -> str:
    listed = ", ".join(str(k) for k in keys) or "none"
    return f"recorded {what}: {listed}"


def image_budget(sample: SampleResult) -> dict[str, Any]:
    """The budget lines every image-returning tool reports beside its image."""
    return {
        "images_used": sample.images_used,
        "image_budget": sample.image_budget,
        "images_remaining": sample.images_remaining,
        "over_budget": sample.over_budget,
    }


def image_result(sample: SampleResult, details: dict[str, Any]) -> list[Any]:
    """A tool result of the details (with the image budget) and then the image itself."""
    text = {**details, "image": sample.path.name, "shows": list(sample.images)}
    return [{**text, **image_budget(sample)}, Image(path=sample.path)]
