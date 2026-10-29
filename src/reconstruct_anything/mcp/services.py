"""What every tool group shares: the services it calls, job lookup, error text and images.

Tools are stateless: each call opens the job from disk afresh (`Services.job`), so a new server
or a fresh agent session picks up where the last one left off, and a change made meanwhile (the
command line pinning an experiment) is never overwritten by a stale handle.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Image
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import ValidationError

from ..capture import SampleResult, SourceChangedError, WorkingCopyChangedError
from ..capture.segmenter import DevicePolicy, SegmenterChoice, SegmenterError
from ..experiments.runner import RunnerError
from ..experiments.service import ExperimentService
from ..job import Job, JobRecord, JobStateError, StaleJobError
from ..storage import StoragePolicy
from ..storage.prune import PruneRefusedError

SegmenterFactory = Callable[[DevicePolicy], SegmenterChoice]

# Failures an agent can act on; anything else is a crash, which the SDK reports only by name.
_ANTICIPATED = (
    ValueError,
    LookupError,
    JobStateError,
    PruneRefusedError,
    RunnerError,
    SegmenterError,
    SourceChangedError,
    WorkingCopyChangedError,
    OSError,
)
_LISTED_JOBS = 10


@dataclass(frozen=True)
class Services:
    policy: StoragePolicy
    experiments: ExperimentService
    # Builds the segmenter for refined masks; None when none is installed.
    segmenter: SegmenterFactory | None = None

    @property
    def jobs_root(self) -> Path:
        return self.experiments.jobs_root

    def job(self, job_id: str) -> Job:
        """The job, opened afresh; a ToolError naming the known jobs if there is none."""
        if not (self.jobs_root / job_id / "job.json").is_file():
            known = job_ids(self.jobs_root)
            listed = ", ".join(known[-_LISTED_JOBS:]) or "none"
            more = f" (newest {_LISTED_JOBS} of {len(known)})" if len(known) > _LISTED_JOBS else ""
            raise ToolError(
                f"no job {job_id!r} under {self.jobs_root}; jobs{more}: {listed}. "
                "Use list_jobs to find one, or create_job"
            )
        return Job.open(self.jobs_root, job_id)


def job_ids(jobs_root: Path) -> list[str]:
    """Job ids under `jobs_root`, oldest first (ids start with their creation time)."""
    return sorted(p.parent.name for p in jobs_root.expanduser().glob("*/job.json"))


def job_records(jobs_root: Path) -> list[JobRecord]:
    records = []
    for job_id in job_ids(jobs_root):
        try:
            text = (jobs_root / job_id / "job.json").read_text(encoding="utf-8")
            records.append(JobRecord.model_validate_json(text))
        except (OSError, ValueError):
            continue
    return records


def validation_text(err: ValidationError) -> str:
    parts = []
    for e in err.errors():
        loc = ".".join(str(p) for p in e["loc"])
        msg = e["msg"].removeprefix("Value error, ")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def tool_errors[F: Callable[..., Any]](fn: F) -> F:
    """Report the domain's anticipated failures to the agent as tool errors, in their own words
    (which name what was wrong and the valid alternatives), never as a stack trace."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return fn(*args, **kwargs)
        except ToolError:
            raise
        except ValidationError as err:
            raise ToolError(validation_text(err)) from None
        except StaleJobError as err:
            raise ToolError(
                f"{err}: another change to the job was recorded while this call ran; call the "
                "tool again"
            ) from None
        except KeyError as err:
            raise ToolError(str(err.args[0]) if err.args else "unknown key") from None
        except _ANTICIPATED as err:
            raise ToolError(str(err)) from None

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
