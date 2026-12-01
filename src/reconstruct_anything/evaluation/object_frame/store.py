"""The Job's Object Frames: versions, adjustments, acceptance and proposals."""

from collections.abc import Sequence

from pydantic import BaseModel

from ...alicevision import PointCloud
from ...capture.sampling import SampleResult
from ...job import DocumentStore, Job
from ...job.ledger import Actor
from ...render.renderer import SceneRenderer
from .dense_check import FrameCheck
from .derive import adjust_geometry, derive_object_frame
from .model import (
    MODEL_CONFIG,
    Adjustment,
    CameraRays,
    FrameGeometry,
    FrameParams,
    Note,
    ObjectFrame,
    SfmIdentity,
)
from .sheet import object_frame_sheet

ACCEPTED_ACTION = "object_frame.accepted"

OBJECT_FRAMES = DocumentStore.versioned(
    kind="object frame",
    model=ObjectFrame,
    folder=lambda paths: paths.evidence_dir / "object-frames",
    action="object_frame.recorded",
)


def record_object_frame(
    job: Job,
    geometry: FrameGeometry,
    *,
    sfm: SfmIdentity,
    derived_from: str,
    actor: Actor,
    reason: str,
    parent: int | None = None,
    adjustments: Sequence[Adjustment] = (),
) -> ObjectFrame:
    return OBJECT_FRAMES.create_next(
        job,
        lambda v: ObjectFrame(
            **geometry.model_dump(),
            version=v,
            sfm=sfm,
            derived_from=derived_from,
            parent=parent,
            adjustments=tuple(adjustments),
        ),
        actor=actor,
        reason=reason,
        details={
            "parent": parent,
            "sfm": sfm.model_dump(),
            "notes": [n.text for n in geometry.notes()],
        },
    )


def adjust_object_frame(
    job: Job,
    version: int,
    adjustments: Sequence[Adjustment],
    *,
    actor: Actor = "agent",
    reason: str,
) -> ObjectFrame:
    """Record a new version: `version` with the adjustments applied. Show it with
    `object_frame_sheet` when the agent should see it."""
    base = OBJECT_FRAMES.load(job, version)
    geometry = adjust_geometry(base, adjustments)
    return record_object_frame(
        job,
        geometry,
        sfm=base.sfm,
        derived_from=base.derived_from,
        actor=actor,
        reason=reason,
        parent=version,
        adjustments=adjustments,
    )


def propose_grown_frame(
    job: Job, base: ObjectFrame, check: FrameCheck, *, reason: str
) -> ObjectFrame | None:
    """Record the check's flagged faces as one new version of `base`, or None when none are
    flagged. A version that already makes these adjustments to `base` is reused, so repeated
    collections do not pile up versions. It is never accepted."""
    if not check.grown:
        return None
    adjustments = check.adjustments()
    for frame in OBJECT_FRAMES.list(job).documents:
        if frame.parent == base.version and frame.adjustments == adjustments:
            return frame
    return adjust_object_frame(job, base.version, adjustments, actor="server", reason=reason)


def accept_object_frame(
    job: Job, version: int, *, actor: Actor = "agent", reason: str
) -> ObjectFrame:
    frame = OBJECT_FRAMES.load(job, version)
    with job.locked():
        job.check_current()
        job.log_event(actor, ACCEPTED_ACTION, reason, {"version": version})
    return frame


def accepted_object_frame(job: Job) -> ObjectFrame | None:
    """The most recently accepted version, or None when none has been accepted."""
    versions = [
        e.details.get("version") for e in job.ledger.entries() if e.action == ACCEPTED_ACTION
    ]
    if not versions:
        return None
    return OBJECT_FRAMES.load(job, versions[-1])


def accepted_frame_for(job: Job, sfm: SfmIdentity) -> ObjectFrame | None:
    """The accepted frame when it was derived from this same SfM output, else None: another
    solve's frame is in another arbitrary frame, so its axes mean nothing here."""
    accepted = accepted_object_frame(job)
    return accepted if accepted is not None and accepted.sfm == sfm else None


class ObjectFrameProposal(BaseModel):
    model_config = MODEL_CONFIG

    frame: ObjectFrame
    sheet: SampleResult
    notes: tuple[Note, ...]


def propose_object_frame(
    job: Job,
    renderer: SceneRenderer,
    points: PointCloud,
    rays: CameraRays,
    *,
    sfm: SfmIdentity,
    derived_from: str,
    params: FrameParams | None = None,
    reason: str = "",
    actor: Actor = "agent",
) -> ObjectFrameProposal:
    """Derive, record and show a frame: one annotated sheet, one image off the budget.

    The Job's accepted frame keeps the front and an ambiguous yaw where they were, when it
    comes from the same SfM output (`sfm`). The frame is recorded before it is rendered, so a
    failed render leaves a recorded version that `object_frame_sheet` can show later, and no
    image is charged for it.
    """
    geometry = derive_object_frame(
        points.points, rays, params, previous=accepted_frame_for(job, sfm)
    )
    frame = record_object_frame(
        job,
        geometry,
        sfm=sfm,
        derived_from=derived_from,
        actor=actor,
        reason=reason or f"proposed from {derived_from}",
    )
    sheet = object_frame_sheet(job, renderer, frame, points)
    return ObjectFrameProposal(frame=frame, sheet=sheet, notes=frame.notes())
