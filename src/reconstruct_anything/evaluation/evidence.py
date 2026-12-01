"""Evidence: one bundle per experiment, tiered, and diffs between experiments (spec 5.1, 5.6).

A bundle holds what evaluation found for an experiment, in the tiers the agent sees it:

1. **Numbers** (always): stage metrics and deltas from the parent, reprojection scores when they
   were computed, the failure and its log excerpt. Computed over all the data; nothing sampled.
2. **Fixed-view render sheets**, attached only on request (`attach_views`).
3. **Targeted images**, only on request: reprojection overlay sheets (`attach_reprojection`),
   close-ups, source photos and mask spot-checks (`attach_image`).

Every image record says what it shows, how it was chosen (`selection`) and why the agent asked
for it (`reason`), so a decision can be traced to the images actually shown. Images and engine
outputs are referenced by path and sha256, never re-rendered on read; `check_references` reports
any that changed or went away (pruning leaves evidence without its outputs).

Bundles are recorded documents, versioned across the Job. Adding to an experiment's evidence
records a new version that carries everything the previous one held (`supersedes`), so the
latest version is the experiment's bundle and an older version, once cited by a goal verdict,
still reads as it did.

`compare_evidence` diffs two experiments' latest bundles: metric deltas, same-view render pairs
(only between sheets with the same cameras and the same Object Frame version; anything else is
named in `notes`, never paired), and reprojection score changes against the same mask set and
target.
"""

import hashlib
import math
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Literal, Self

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, NonNegativeInt, PositiveInt, model_validator

from ..capture.sampling import DEFAULT_MAX_SIDE, DEFAULT_QUALITY, SampleResult, deliver_sample
from ..engine.stages import Stage
from ..experiments.experiment import (
    Experiment,
    ExperimentState,
    Failure,
    ancestors,
    get_experiment,
    list_experiments,
)
from ..job import Actor, DocumentStore, Job, NotRecordedError
from ..storage.retention import retention
from .metrics import ExperimentMetrics, MetricDeltas, metric_deltas
from .object_frame import OBJECT_FRAMES, FrameCheck, SfmIdentity, Target
from .outputs import RunOutputs
from .reprojection import MaskSetRef, Reprojection
from .views import FrameSource, RenderKind, ViewFrame, ViewSheet, ViewTile

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

Tier = Literal[1, 2, 3]
ArtefactRole = Literal["sfm", "dense_cloud", "fused_dense_cloud", "mesh", "textured_mesh"]
# How a stands to b.
Relation = Literal[
    "same", "parent", "ancestor", "child", "descendant", "siblings", "related", "unrelated"
]

DEFAULT_ENGINE = "meshroom"
_HASH_CHUNK = 1 << 20


class EvidenceError(ValueError):
    """Evidence cannot be recorded or compared as asked; the message says why."""


# --- references -----------------------------------------------------------------------------


# Hashes by (path, device, inode, size, mtime): `check_references` runs on every read of a
# bundle, and meshes and clouds run to hundreds of MB. A rewrite that kept all five (same size,
# mtime restored) would go unnoticed.
_HASHES: dict[tuple[str, int, int, int, int], str] = {}
_HASHES_KEPT = 4096


def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    known = _HASHES.get(key)
    if known is None:
        known = _hash_file(path)
        if len(_HASHES) >= _HASHES_KEPT:
            _HASHES.clear()
        _HASHES[key] = known
    return known


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _stored_path(job: Job, path: Path) -> str:
    """Job-relative when under the Job (so a moved Job still resolves), else absolute."""
    path = path.resolve()
    root = job.paths.root.resolve()
    return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)


class FileRef(BaseModel):
    """A stored file by path and content hash."""

    model_config = _MODEL_CONFIG

    path: str
    sha256: str

    def resolve(self, job: Job) -> Path:
        path = Path(self.path)
        return path if path.is_absolute() else job.paths.root / path

    def problem(self, job: Job) -> str | None:
        path = self.resolve(job)
        try:
            if not path.is_file():
                return f"{self.path} is missing"
            if _sha256(path) != self.sha256:
                return f"{self.path} changed since it was recorded"
        except OSError as err:
            return f"{self.path} is unreadable: {err}"
        return None


class ImageRef(FileRef):
    width: PositiveInt
    height: PositiveInt

    @classmethod
    def of(cls, job: Job, sample: SampleResult) -> Self:
        """The sample's image; it must be one `deliver_sample` published and ledgered."""
        stored = _stored_path(job, sample.path)
        if not any(e.details.get("sample") == stored for e in job.ledger.entries()):
            raise EvidenceError(
                f"{sample.path} is not a delivered sample: only images the agent was shown "
                "(through deliver_sample) can be evidence"
            )
        return cls(
            path=_stored_path(job, sample.path),
            sha256=_sha256(sample.path),
            width=sample.width,
            height=sample.height,
        )


class Artefact(FileRef):
    """An engine output an experiment produced, or a cut of one to a single target."""

    role: ArtefactRole
    engine: str = DEFAULT_ENGINE
    # The Object Frame target a per-object cut holds; None for the whole reconstruction.
    target: Target | None = None
    bytes: NonNegativeInt

    @property
    def key(self) -> str:
        key = f"{self.role}:{self.engine}"
        return key if self.target is None else f"{key}:{self.target}"

    @classmethod
    def of(
        cls,
        job: Job,
        role: ArtefactRole,
        path: Path,
        *,
        engine: str = DEFAULT_ENGINE,
        target: Target | None = None,
    ) -> Self:
        return cls(
            path=_stored_path(job, path),
            sha256=_sha256(path),
            role=role,
            engine=engine,
            target=target,
            bytes=path.stat().st_size,
        )


_OUTPUT_ROLES: tuple[tuple[str, ArtefactRole], ...] = (
    ("sfm_json", "sfm"),
    ("dense_cloud_abc", "dense_cloud"),
    ("dense_cloud_ply", "dense_cloud"),
    ("mesh", "mesh"),
    ("textured_mesh", "textured_mesh"),
)


def artefacts_from_outputs(
    job: Job, outputs: RunOutputs, *, engine: str | None = None
) -> tuple[Artefact, ...]:
    """The located outputs of a run, hashed; the dense ones under the engine that made them
    (`outputs.engine` unless given), the SfM under Meshroom, which solved it."""
    found = []
    for attribute, role in _OUTPUT_ROLES:
        path = getattr(outputs, attribute)
        if path is not None:
            made_by = DEFAULT_ENGINE if role == "sfm" else (engine or outputs.engine)
            found.append(Artefact.of(job, role, path, engine=made_by))
    return tuple(found)


# --- records --------------------------------------------------------------------------------


class RenderRecord(BaseModel):
    """A fixed-view sheet (tier 2): which cameras, which geometry, and the stored image."""

    model_config = _MODEL_CONFIG

    id: str
    sheet: ImageRef
    frame: ViewFrame
    frame_source: FrameSource
    # The Object Frame version the views were framed on; None for the Job's fallback frame.
    frame_version: PositiveInt | None
    # The solve whose coordinates the frame is in: views of different solves never compare.
    sfm: SfmIdentity
    # Equal digests mean the same cameras.
    views_digest: str
    kinds: tuple[RenderKind, ...]
    # Keys of the artefacts drawn (`mesh:meshroom`), so engines' renders stay apart.
    sources: tuple[str, ...]
    tiles: tuple[ViewTile, ...]
    selection: str
    reason: str

    @model_validator(mode="after")
    def _framed(self) -> Self:
        if (self.frame_source == "object_frame") != (self.frame_version is not None):
            raise ValueError("a render names its Object Frame version exactly when framed on one")
        return self

    @property
    def empty_views(self) -> tuple[str, ...]:
        return tuple(f"{t.kind}:{t.view}" for t in self.tiles if not t.coverage)


class ReprojectionRecord(BaseModel):
    """A reprojection: its scores are tier 1; its overlay sheet, when sampled, tier 3."""

    model_config = _MODEL_CONFIG

    id: str
    # Stored without its sample: the sheet is referenced by `sheet`.
    report: Reprojection
    source: str
    sheet: ImageRef | None = None
    reason: str

    @model_validator(mode="after")
    def _no_inline_sample(self) -> Self:
        if self.report.sample is not None:
            raise ValueError("store the reprojection's sheet as `sheet`, not inline")
        return self

    @property
    def selection(self) -> str:
        picks = ", ".join(f"{p.view_id} ({p.reason})" for p in self.report.picks)
        kind = "scored" if self.report.scored else "overlays only"
        return f"{kind}; cameras {picks}" if picks else kind


class ImageRecord(BaseModel):
    """Any other targeted image (tier 3): a close-up, source photos, a mask spot-check."""

    model_config = _MODEL_CONFIG

    id: str
    kind: str
    image: ImageRef
    shows: tuple[str, ...]
    selection: str
    reason: str


class Sampled(BaseModel):
    """One image the agent was shown, flattened for tracing."""

    model_config = _MODEL_CONFIG

    item: str
    tier: Tier
    kind: str
    image: ImageRef
    shows: tuple[str, ...]
    selection: str
    reason: str


class Evidence(BaseModel):
    """What evaluation found for one experiment; the latest version is its bundle."""

    model_config = _MODEL_CONFIG

    version: PositiveInt
    experiment: PositiveInt
    # The bundle for this experiment this version extends.
    supersedes: PositiveInt | None = None
    parent: PositiveInt | None = None
    state: ExperimentState
    stage_reached: Stage | None = None
    failure: Failure | None = None
    metrics: ExperimentMetrics | None = None
    # What the numbers were measured against: the Object Frame and the solve.
    frame_version: PositiveInt | None = None
    sfm: SfmIdentity | None = None
    frame_check: FrameCheck | None = None
    artefacts: tuple[Artefact, ...] = ()
    renders: tuple[RenderRecord, ...] = ()
    reprojections: tuple[ReprojectionRecord, ...] = ()
    images: tuple[ImageRecord, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.metrics is not None and self.metrics.experiment != self.experiment:
            raise ValueError(
                f"metrics are for experiment {self.metrics.experiment}, not {self.experiment}"
            )
        keys = [a.key for a in self.artefacts]
        if len(set(keys)) != len(keys):
            raise ValueError(f"artefact keys must be unique: {keys}")
        ids = [r.id for r in (*self.renders, *self.reprojections, *self.images)]
        if len(set(ids)) != len(ids):
            raise ValueError(f"evidence item ids must be unique: {ids}")
        return self

    @property
    def tier(self) -> Tier:
        """The highest tier of image the bundle holds; 1 when it holds numbers only."""
        if self.images or any(r.sheet is not None for r in self.reprojections):
            return 3
        return 2 if self.renders else 1

    @property
    def items(self) -> frozenset[str]:
        """Ids a goal verdict may cite."""
        ids = {r.id for r in (*self.renders, *self.reprojections, *self.images)}
        return frozenset(ids | ({"metrics"} if self.metrics is not None else set()))

    @property
    def image_items(self) -> frozenset[str]:
        return frozenset(s.item for s in self.sampled())

    def headline(self) -> dict[str, float]:
        return dict(self.metrics.metrics.headline()) if self.metrics is not None else {}

    def sampled(self) -> tuple[Sampled, ...]:
        """Every image in the bundle: what it shows, how it was chosen and why it was asked for."""
        rows = [
            Sampled(
                item=r.id,
                tier=2,
                kind="views",
                image=r.sheet,
                shows=tuple(f"{t.kind}:{t.view}" for t in r.tiles),
                selection=r.selection,
                reason=r.reason,
            )
            for r in self.renders
        ]
        rows += [
            Sampled(
                item=r.id,
                tier=3,
                kind="reprojection",
                image=r.sheet,
                shows=tuple(p.view_id for p in r.report.picks),
                selection=r.selection,
                reason=r.reason,
            )
            for r in self.reprojections
            if r.sheet is not None
        ]
        rows += [
            Sampled(
                item=r.id,
                tier=3,
                kind=r.kind,
                image=r.image,
                shows=r.shows,
                selection=r.selection,
                reason=r.reason,
            )
            for r in self.images
        ]
        return tuple(rows)

    def sampling_note(self) -> str:
        sampled = self.sampled()
        if not sampled:
            return "numbers only (tier 1): computed over all the data, no images sampled"
        return f"tier {self.tier}: " + "; ".join(
            f"{s.item} ({s.kind}) {s.selection}, because {s.reason}" for s in sampled
        )

    def at_tier(self, tier: Tier) -> Self:
        """The bundle as the agent sees it at `tier`: images above it left out, numbers kept."""
        update: dict[str, object] = {}
        if tier < 2:
            update["renders"] = ()
        if tier < 3:
            update["images"] = ()
            update["reprojections"] = tuple(
                r.model_copy(update={"sheet": None}) for r in self.reprojections
            )
        return self.model_copy(update=update)

    def render(self, item: str) -> RenderRecord:
        return _by_id(self.renders, item, "render", self)

    def reprojection(self, item: str) -> ReprojectionRecord:
        return _by_id(self.reprojections, item, "reprojection", self)


def _by_id[R: RenderRecord | ReprojectionRecord](
    records: Sequence[R], item: str, kind: str, evidence: Evidence
) -> R:
    for record in records:
        if record.id == item:
            return record
    known = ", ".join(r.id for r in records) or "none"
    raise NotRecordedError(
        f"evidence {evidence.version} (experiment {evidence.experiment}) has no {kind} "
        f"{item!r}; it has: {known}"
    )


EVIDENCE = DocumentStore.versioned(
    kind="evidence",
    model=Evidence,
    folder=lambda paths: paths.evidence_dir / "bundles",
    action="evidence.recorded",
)


# --- reading --------------------------------------------------------------------------------


def evidence_versions(job: Job, experiment: int) -> tuple[int, ...]:
    """The recorded bundle versions for an experiment, oldest first."""
    recorded = EVIDENCE.recorded(job)
    versions: dict[int, None] = {}
    for entry in job.ledger.entries():
        if entry.action != EVIDENCE.action or entry.details.get("experiment") != experiment:
            continue
        version = entry.details.get("version")
        # `type is`: True is an int and equal to 1, but no version.
        if type(version) is int and version in recorded:
            versions[version] = None
    return tuple(versions)


def latest_evidence(job: Job, experiment: int, *, as_of: int | None = None) -> Evidence | None:
    """The experiment's newest bundle, or with `as_of` its newest no later than that version
    (bundle versions count across the Job, so this is the bundle as it stood then)."""
    versions = [v for v in evidence_versions(job, experiment) if as_of is None or v <= as_of]
    return EVIDENCE.load(job, versions[-1]) if versions else None


def get_evidence(job: Job, experiment: int, *, tier: Tier = 1) -> Evidence:
    """An experiment's bundle at `tier` (numbers only by default)."""
    evidence = latest_evidence(job, experiment)
    if evidence is None:
        raise NotRecordedError(f"experiment {experiment} has no evidence yet; collect it first")
    return evidence.at_tier(tier)


def load_evidence(job: Job, version: int) -> Evidence:
    return EVIDENCE.load(job, version)


def check_references(job: Job, evidence: Evidence) -> tuple[str, ...]:
    """What the bundle references that is missing or changed since it was recorded.

    A file that is missing because pruning or archiving deleted its folder is reported as such
    (with how to get it back), not as lost.
    """
    refs: list[tuple[str, FileRef]] = [(a.key, a) for a in evidence.artefacts]
    refs += [(s.item, s.image) for s in evidence.sampled()]
    state = retention(job)
    problems = []
    for label, ref in refs:
        problem = ref.problem(job)
        if problem is None:
            continue
        note = None if ref.resolve(job).exists() else state.removed_note(ref.path)
        problems.append(f"{label}: {ref.path} was {note}" if note else f"{label}: {problem}")
    return tuple(problems)


# --- recording ------------------------------------------------------------------------------


Builder = Callable[[int, Evidence | None], Evidence]


def _record(
    job: Job,
    experiment: int,
    build: Builder,
    *,
    actor: Actor,
    reason: str,
    added: str,
    need_previous: bool,
) -> Evidence:
    with job.locked():
        job.check_current()
        previous = latest_evidence(job, experiment)
        if need_previous and previous is None:
            raise EvidenceError(
                f"experiment {experiment} has no evidence yet; collect its numbers (tier 1) first"
            )
        evidence = EVIDENCE.record_next(
            job,
            lambda version: build(version, previous),
            actor=actor,
            reason=reason,
            details={"experiment": experiment, "added": added},
        )
    return evidence


def collect_evidence(
    job: Job,
    experiment_id: int,
    *,
    metrics: ExperimentMetrics | None,
    frame_version: int | None = None,
    sfm: SfmIdentity | None = None,
    frame_check: FrameCheck | None = None,
    artefacts: Iterable[Artefact] = (),
    actor: Actor = "agent",
    reason: str,
) -> Evidence:
    """Record an experiment's numbers (tier 1): no rendering, no image budget.

    Images already in its bundle are kept: each says which frame and solve it was made with.
    """
    experiment = get_experiment(job, experiment_id)
    artefacts = tuple(artefacts)

    def build(version: int, previous: Evidence | None) -> Evidence:
        return Evidence(
            version=version,
            experiment=experiment_id,
            supersedes=None if previous is None else previous.version,
            parent=experiment.parent,
            state=experiment.state,
            stage_reached=experiment.result.stage_reached if experiment.result else None,
            failure=experiment.failure,
            metrics=metrics,
            frame_version=frame_version,
            sfm=sfm,
            frame_check=frame_check,
            artefacts=artefacts,
            renders=previous.renders if previous else (),
            reprojections=previous.reprojections if previous else (),
            images=previous.images if previous else (),
        )

    return _record(
        job, experiment_id, build, actor=actor, reason=reason, added="numbers", need_previous=False
    )


def _next_id(records: Sequence[RenderRecord | ReprojectionRecord | ImageRecord], kind: str) -> str:
    return f"{kind}-{len(records) + 1}"


def _extend(previous: Evidence | None, version: int, **update: object) -> Evidence:
    assert previous is not None
    return previous.model_copy(
        update={"version": version, "supersedes": previous.version, **update}
    )


def attach_views(
    job: Job,
    experiment_id: int,
    sheet: ViewSheet,
    *,
    frame_version: int | None,
    sources: Sequence[str],
    actor: Actor = "agent",
    reason: str,
) -> Evidence:
    """Add a fixed-view sheet (tier 2), rendered on request by `views.render_view_sheet`.

    A sheet framed on an Object Frame must name that version, its frame must be it, and the
    frame must be of the experiment's solve. The Job's fallback frame is in the coordinates of
    the solve it was first used with, so it is refused for an experiment of another solve.
    """
    frame_sfm: SfmIdentity | None = None
    if sheet.frame.source == "object_frame":
        if frame_version is None:
            raise EvidenceError("a sheet framed on an Object Frame must name its version")
        recorded = OBJECT_FRAMES.load(job, frame_version)
        if ViewFrame.from_box(recorded) != sheet.frame:
            raise EvidenceError(f"the sheet was not framed on object frame {frame_version}")
        frame_sfm = recorded.sfm
    elif frame_version is not None:
        raise EvidenceError("the sheet was framed on the fallback frame, not an Object Frame")
    image = ImageRef.of(job, sheet.sample)
    kinds = tuple(dict.fromkeys(t.kind for t in sheet.tiles))
    where = f"object frame {frame_version}" if frame_version else "the Job's fallback frame"
    selection = f"the fixed views ({len(sheet.tiles) // len(kinds)} per geometry) on {where}"

    def build(version: int, previous: Evidence | None) -> Evidence:
        assert previous is not None
        sfm = frame_sfm if frame_sfm is not None else _fallback_solve(job, previous)
        if previous.sfm is not None and previous.sfm != sfm:
            raise EvidenceError(
                f"object frame {frame_version} is of another solve than the experiment's "
                "evidence; its views do not apply"
            )
        record = RenderRecord(
            id=_next_id(previous.renders, "render"),
            sheet=image,
            frame=sheet.frame,
            frame_source=sheet.frame.source,
            frame_version=frame_version,
            sfm=sfm,
            views_digest=sheet.views_digest,
            kinds=kinds,
            sources=tuple(sources),
            tiles=sheet.tiles,
            selection=selection,
            reason=reason,
        )
        return _extend(previous, version, renders=(*previous.renders, record))

    return _record(
        job, experiment_id, build, actor=actor, reason=reason, added="views", need_previous=True
    )


def _fallback_solve(job: Job, previous: Evidence) -> SfmIdentity:
    """The experiment's solve, if it is the one the Job's fallback frame is in."""
    if previous.sfm is None:
        raise EvidenceError(
            "a sheet on the fallback frame needs the experiment's solve: collect its evidence "
            "with sfm= first"
        )
    for bundle in EVIDENCE.list(job).documents:
        for render in bundle.renders:
            if render.frame_source != "object_frame" and render.sfm != previous.sfm:
                raise EvidenceError(
                    "the Job's fallback frame is in the coordinates of another solve (used by "
                    f"experiment {bundle.experiment}); frame this experiment on an Object Frame"
                )
    return previous.sfm


def attach_reprojection(
    job: Job,
    experiment_id: int,
    report: Reprojection,
    *,
    source: str = f"mesh:{DEFAULT_ENGINE}",
    actor: Actor = "agent",
    reason: str,
) -> Evidence:
    """Add a reprojection: its scores as numbers, its sheet (when sampled) as tier 3."""
    if report.experiment is not None and report.experiment != experiment_id:
        raise EvidenceError(
            f"the reprojection is of experiment {report.experiment}, not {experiment_id}"
        )
    image = None if report.sample is None else ImageRef.of(job, report.sample)
    stored = report.model_copy(update={"sample": None, "experiment": experiment_id})

    def build(version: int, previous: Evidence | None) -> Evidence:
        assert previous is not None
        if previous.sfm is not None and previous.sfm != report.sfm:
            raise EvidenceError(
                "the reprojection used another solve than the experiment's evidence; its "
                "cameras and masks do not apply"
            )
        record = ReprojectionRecord(
            id=_next_id(previous.reprojections, "reprojection"),
            report=stored,
            source=source,
            sheet=image,
            reason=reason,
        )
        return _extend(previous, version, reprojections=(*previous.reprojections, record))

    added = "reprojection" if image is None else "reprojection sheet"
    return _record(
        job, experiment_id, build, actor=actor, reason=reason, added=added, need_previous=True
    )


def attach_image(
    job: Job,
    experiment_id: int,
    sample: SampleResult,
    *,
    kind: str,
    selection: str,
    actor: Actor = "agent",
    reason: str,
) -> Evidence:
    """Add a targeted image (tier 3) already delivered to the agent."""
    if not selection.strip():
        raise EvidenceError("say how the image's contents were chosen (selection)")
    image = ImageRef.of(job, sample)

    def build(version: int, previous: Evidence | None) -> Evidence:
        assert previous is not None
        record = ImageRecord(
            id=_next_id(previous.images, "image"),
            kind=kind,
            image=image,
            shows=sample.images,
            selection=selection,
            reason=reason,
        )
        return _extend(previous, version, images=(*previous.images, record))

    return _record(
        job, experiment_id, build, actor=actor, reason=reason, added=kind, need_previous=True
    )


# --- comparison -----------------------------------------------------------------------------


class RenderPair(BaseModel):
    """The same views of two experiments: same cameras, same Object Frame version."""

    model_config = _MODEL_CONFIG

    views_digest: str
    frame_version: PositiveInt | None
    kinds: tuple[RenderKind, ...]
    views: tuple[str, ...]
    a: str
    b: str
    a_sheet: ImageRef
    b_sheet: ImageRef
    a_sources: tuple[str, ...]
    b_sources: tuple[str, ...]


class ReprojectionChange(BaseModel):
    """Scores of two experiments against one mask set and target, over the cameras both
    scored."""

    model_config = _MODEL_CONFIG

    mask_set: MaskSetRef
    targets: tuple[str, ...]
    # The artefact drawn on both sides (`mesh:meshroom`).
    source: str
    a: str
    b: str
    cameras: NonNegativeInt
    missing_a: float | None
    missing_b: float | None
    agreement_a: float | None
    agreement_b: float | None
    # Cameras whose `missing` rose most from a to b, worst first.
    worse: tuple[str, ...] = ()
    # Projection masks: `missing` has a floor from the box's empty corners, so only the change
    # means anything.
    relative_only: bool


class EvidenceComparison(BaseModel):
    model_config = _MODEL_CONFIG

    a: PositiveInt
    b: PositiveInt
    evidence_a: PositiveInt
    evidence_b: PositiveInt
    relation: Relation
    common_ancestor: PositiveInt | None
    # b's metrics against a's: `deltas.parent` is the baseline, a.
    deltas: MetricDeltas | None
    render_pairs: tuple[RenderPair, ...] = ()
    reprojections: tuple[ReprojectionChange, ...] = ()
    notes: tuple[str, ...] = ()


def _relation(experiments: Sequence[Experiment], a: int, b: int) -> tuple[Relation, int | None]:
    by_id = {e.id: e for e in experiments}
    if a == b:
        return "same", a
    chain_a = [a, *(e.id for e in ancestors(experiments, by_id[a]))]
    chain_b = [b, *(e.id for e in ancestors(experiments, by_id[b]))]
    common = next((x for x in chain_a if x in chain_b), None)
    if common is None:
        return "unrelated", None
    if common == a:
        return ("parent" if by_id[b].parent == a else "ancestor"), a
    if common == b:
        return ("child" if by_id[a].parent == b else "descendant"), b
    if by_id[a].parent == by_id[b].parent == common:
        return "siblings", common
    return "related", common


def _pair_renders(a: Evidence, b: Evidence) -> tuple[tuple[RenderPair, ...], list[str]]:
    pairs, notes = [], []
    if not a.renders or not b.renders:
        missing = [str(e.experiment) for e in (a, b) if not e.renders]
        notes.append(
            f"no render pairs: experiment {' and '.join(missing)} has no fixed-view sheet; "
            "request tier 2 on the same frame"
        )
        return (), notes
    paired_b: set[str] = set()
    for ra in a.renders:
        match = next(
            (
                rb
                for rb in reversed(b.renders)
                if rb.views_digest == ra.views_digest
                and rb.frame_version == ra.frame_version
                and rb.sfm == ra.sfm
                and set(rb.kinds) & set(ra.kinds)
            ),
            None,
        )
        if match is None:
            continue
        paired_b.add(match.id)
        kinds = tuple(k for k in ra.kinds if k in match.kinds)
        pairs.append(
            RenderPair(
                views_digest=ra.views_digest,
                frame_version=ra.frame_version,
                kinds=kinds,
                views=tuple(t.view for t in ra.tiles if t.kind == kinds[0]),
                a=ra.id,
                b=match.id,
                a_sheet=ra.sheet,
                b_sheet=match.sheet,
                a_sources=ra.sources,
                b_sources=match.sources,
            )
        )
    if not pairs:
        notes.append(
            "no render pairs: the sheets differ in "
            + _framing_difference(a.renders[-1], b.renders[-1])
            + "; render both on the same frame to compare"
        )
    else:
        # Same cameras but different geometry kinds (mesh against points) is not a pair.
        for ra in a.renders:
            if all(p.a != ra.id for p in pairs):
                notes.append(f"{ra.id} of experiment {a.experiment} has no matching sheet")
        for rb in b.renders:
            if rb.id not in paired_b:
                notes.append(f"{rb.id} of experiment {b.experiment} has no matching sheet")
    return tuple(pairs), notes


def _framing_difference(ra: RenderRecord, rb: RenderRecord) -> str:
    def frame(r: RenderRecord) -> str:
        return f"object frame {r.frame_version}" if r.frame_version else "the fallback frame"

    if ra.sfm != rb.sfm:
        return "solve (the frames are in different solves' coordinates)"
    if ra.frame_version != rb.frame_version or ra.frame_source != rb.frame_source:
        return f"framing ({frame(ra)} against {frame(rb)})"
    if ra.views_digest != rb.views_digest:
        return "cameras (same frame version, different views)"
    return f"geometry ({'+'.join(ra.kinds)} against {'+'.join(rb.kinds)})"


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def _latest_scored(
    evidence: Evidence,
) -> dict[tuple[str, tuple[str, ...], str], ReprojectionRecord]:
    """Each scored reprojection by mask set, targets and mesh drawn; the latest one wins."""
    latest = {}
    for record in evidence.reprojections:
        if record.report.mask_set is not None:
            latest[(record.report.mask_set.digest, record.report.targets, record.source)] = record
    return latest


def _reprojection_changes(a: Evidence, b: Evidence) -> tuple[ReprojectionChange, ...]:
    changes = []
    in_b = _latest_scored(b)
    for key, ra in _latest_scored(a).items():
        rb = in_b.get(key)
        if rb is None:
            continue
        assert ra.report.mask_set is not None
        sa, sb = ra.report.scores, rb.report.scores
        shared = sorted(sa.keys() & sb.keys())
        rises = sorted(shared, key=lambda v: sa[v].missing - sb[v].missing)
        changes.append(
            ReprojectionChange(
                mask_set=ra.report.mask_set,
                targets=ra.report.targets,
                source=ra.source,
                a=ra.id,
                b=rb.id,
                cameras=len(shared),
                missing_a=_mean(sa[v].missing for v in shared),
                missing_b=_mean(sb[v].missing for v in shared),
                agreement_a=_mean(sa[v].agreement for v in shared),
                agreement_b=_mean(sb[v].agreement for v in shared),
                worse=tuple(v for v in rises[:3] if sb[v].missing > sa[v].missing),
                relative_only=ra.report.mask_set.method == "projection",
            )
        )
    return tuple(changes)


def compare_evidence(job: Job, a: int, b: int) -> EvidenceComparison:
    """Diff b against a (the baseline), from each experiment's latest bundle."""
    ea, eb = latest_evidence(job, a), latest_evidence(job, b)
    for experiment, evidence in ((a, ea), (b, eb)):
        if evidence is None:
            raise EvidenceError(f"experiment {experiment} has no evidence yet; collect it first")
    assert ea is not None and eb is not None
    relation, common = _relation(list_experiments(job), a, b)
    notes: list[str] = []
    deltas = None
    if ea.metrics is not None and eb.metrics is not None:
        deltas = metric_deltas(eb.headline().items(), ea.headline().items(), parent=a)
        ra, rb = ea.metrics.metrics.region_version, eb.metrics.metrics.region_version
        if ra != rb:
            notes.append(
                f"on-object shares were measured against different regions ({ra} against "
                f"{rb}), so they are not compared"
            )
    else:
        missing = [str(e.experiment) for e in (ea, eb) if e.metrics is None]
        notes.append(f"no metric deltas: experiment {' and '.join(missing)} has no metrics")
    if ea.sfm is not None and eb.sfm is not None and ea.sfm != eb.sfm:
        notes.append("the experiments have different solves: frames and cameras differ")
    pairs, render_notes = _pair_renders(ea, eb)
    notes += render_notes
    return EvidenceComparison(
        a=a,
        b=b,
        evidence_a=ea.version,
        evidence_b=eb.version,
        relation=relation,
        common_ancestor=common,
        deltas=deltas,
        render_pairs=pairs,
        reprojections=_reprojection_changes(ea, eb),
        notes=tuple(notes),
    )


_GUTTER = 4
_LINE = 14
_BACKGROUND = (24, 24, 24)
_TEXT = (235, 235, 235)


def render_pair_sheet(
    job: Job,
    comparison: EvidenceComparison,
    pair: int = 0,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_QUALITY,
    reason: str = "",
) -> SampleResult:
    """The two stored sheets of a render pair, one above the other, as one budgeted image.

    Composited from the stored JPEGs, which must be unchanged; nothing is re-rendered.
    """
    if not 0 <= pair < len(comparison.render_pairs):
        raise EvidenceError(
            f"no render pair {pair}; the comparison has {len(comparison.render_pairs)}"
        )
    chosen = comparison.render_pairs[pair]
    images = []
    for ref in (chosen.a_sheet, chosen.b_sheet):
        problem = ref.problem(job)
        if problem is not None:
            raise EvidenceError(f"cannot show the pair: {problem}")
        with Image.open(ref.resolve(job)) as img:
            images.append(img.convert("RGB"))
    width = max(i.width for i in images)
    scale = min(1.0, (max_side - 2 * _GUTTER) / width)
    height_room = max_side - 3 * _GUTTER - 2 * _LINE
    total = sum(i.height for i in images)
    scale = min(scale, height_room / total)
    scaled = [
        i.resize((max(1, math.floor(i.width * scale)), max(1, math.floor(i.height * scale))))
        for i in images
    ]
    sheet_w = 2 * _GUTTER + max(i.width for i in scaled)
    sheet_h = 3 * _GUTTER + 2 * _LINE + sum(i.height for i in scaled)
    sheet = Image.new("RGB", (sheet_w, sheet_h), _BACKGROUND)
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    y = _GUTTER
    for label, image in (
        (f"A: experiment {comparison.a} {chosen.a} ({', '.join(chosen.a_sources)})", scaled[0]),
        (f"B: experiment {comparison.b} {chosen.b} ({', '.join(chosen.b_sources)})", scaled[1]),
    ):
        draw.text((_GUTTER, y), label, fill=_TEXT, font=font)
        y += _LINE
        sheet.paste(image, (_GUTTER, y))
        y += image.height + _GUTTER
    return deliver_sample(
        job,
        sheet,
        "comparison",
        (f"{comparison.a}:{chosen.a}", f"{comparison.b}:{chosen.b}"),
        quality,
        reason or f"same-view pair of experiments {comparison.a} and {comparison.b}",
        {
            "experiments": [comparison.a, comparison.b],
            "evidence": [comparison.evidence_a, comparison.evidence_b],
            "renders": [chosen.a, chosen.b],
            "views_digest": chosen.views_digest,
            "frame_version": chosen.frame_version,
        },
    )


__all__ = [
    "EVIDENCE",
    "Artefact",
    "ArtefactRole",
    "Evidence",
    "EvidenceComparison",
    "EvidenceError",
    "FileRef",
    "ImageRecord",
    "ImageRef",
    "Relation",
    "RenderPair",
    "RenderRecord",
    "ReprojectionChange",
    "ReprojectionRecord",
    "Sampled",
    "Tier",
    "artefacts_from_outputs",
    "attach_image",
    "attach_reprojection",
    "attach_views",
    "check_references",
    "collect_evidence",
    "compare_evidence",
    "evidence_versions",
    "get_evidence",
    "latest_evidence",
    "load_evidence",
    "render_pair_sheet",
]
