"""Per-object deliverables: the chosen clouds and meshes cut to each Object Frame target.

A **target** is the frame's object or one of its neighbours (`object_frame.Target`). Each has a
box in the frame's axes: the object's is the frame's own box; a neighbour's is its cluster's
bounds, padded as the frame pads the object. Every box reaches down to the floor, and the floor
itself is removed with the frame's floor model: a point is kept only when it is higher above the
floor than `max(floor band, min_floor_cut)`.

**Separating close targets.** Two targets whose boxes do not overlap in plan view are cut with
their boxes. When they do overlap, the cut is a plane along the floor normal, which is a line in
plan view, through the gap between their footprints:

- Every point of every source that is above the floor and inside either box is placed on a plan
  grid (`cells_across` cells across the pair's boxes). A cell counts only with at least
  `min_cell_points` points and `min_cell_share` of the median occupied cell's: dense clouds
  have floaters in the gaps. Counted cells that touch form components, and each component goes
  whole to the target it is evidently part of: one whose sparse cluster's sample points are in
  it, or with a real share of its cells inside only that target's box. Components with
  evidence for both or neither stay unclaimed. So a neighbour whose box sits inside the
  object's (tucked under an overhang) still has a footprint of its own points.
- For each line direction (every `angle_step_deg`, then refined around the best), the line must
  have one footprint wholly on each side; among the unclaimed cells between the two footprints
  it goes through the widest empty strip. The direction with the widest strip wins (the lowest
  angle on a tie), so the choice depends only on the sources and the frame, and it is recorded.
- A strip narrower than `min_gap_cells` cells is no clear gap: the targets touch. Two requested
  targets that touch are delivered together as one combined cut, which says which targets it
  holds. A target that was not requested and touches a requested one gets no line: what of it
  is inside the requested target's box stays in that cut, and a note says so.

The same lines apply to every source, so a cloud and a mesh of one target are cut alike.

**Outputs** are written once under the job (`deliverables/<version>/<label>/`), in the SfM frame
(Meshroom's OBJ meshes are flipped back), and recorded as a versioned document. Clouds are
binary PLY. Meshes are OBJ with only the faces whose three corners are kept, their UVs and
materials. With `max_cloud_distance` (a tuning commit's cut setting) a face is also kept only
when its centroid is within that distance of the mesh's reference cloud: the fused cloud for a
Meshroom mesh, OpenMVS's dense cloud for an OpenMVS one. Clouds are not filtered by it. A
textured mesh gets its own folder with an opaque MTL (`d 1.0`: OpenMVS writes
`Tr 1`, which some viewers read as fully transparent) and the textures its kept materials use,
hard-linked where the filesystem allows. A source whose MTL or textures cannot be used is cut
untextured, with a note.
Each file has a plan-view and a side-view preview, its dimensions along the frame axes and its
top's height above the floor, in model units (there is no scale). Pruning experiments never
deletes them: they are copies, so they outlive the experiments they were cut from.
`prune_deliverables` deletes superseded sets (all but the latest and those a report cites),
and a cut is refused when its upper-bound size would break the disk floor or quota.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import time
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageDraw
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt

from .alicevision import Mesh, MeshFrame, OutputFormatError, read_obj, read_ply_points
from .evaluation.dense_cloud import write_ply
from .evaluation.evidence import Artefact, FileRef
from .evaluation.object_frame import ObjectFrame, SfmIdentity, Target, voxel_components
from .evaluation.outputs import read_texture
from .job import Actor, DocumentStore, Job, JobPaths
from .render.cameras import Vec3, as_vec3
from .storage.policy import StoragePolicy, check_disk, format_bytes
from .storage.retention import retention
from .storage.usage import job_usage
from .tuning.scores import cloud_distance

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

SourceRole = Literal["fused_dense_cloud", "dense_cloud", "mesh", "textured_mesh"]
CLOUD_ROLES: tuple[SourceRole, ...] = ("fused_dense_cloud", "dense_cloud")
Method = Literal["box", "line", "combined"]

DELIVERABLES_DIR = "deliverables"
_STAGING = ".staging"
_STAGING_MAX_AGE_S = 24 * 3600
_ANGLE_CHUNK = 32
_GREY = np.array([170, 170, 170], dtype=np.uint8)
_BACKGROUND = (30, 30, 30)
_TINTS = ((70, 110, 230), (60, 200, 90), (230, 160, 40), (200, 70, 200), (60, 200, 210))


class DeliverableError(ValueError):
    """The deliverables cannot be cut as asked; the message says why."""


class CutParams(BaseModel):
    """How targets are cut. Lengths are model units."""

    model_config = _MODEL_CONFIG

    # The floor goes up to the higher of the frame's floor band and this.
    min_floor_cut: float = Field(default=0.01, ge=0)
    # Each target box grows by this share of its extent on every side.
    margin: float = Field(default=0.0, ge=0, le=1)
    # Plan grid: this many cells across the larger side of the two targets' boxes.
    cells_across: int = Field(default=400, ge=16, le=4096)
    # A cell counts when it holds at least this many points and this share of the median
    # occupied cell's: dense clouds have floaters in the gaps, meshes few points per cell.
    min_cell_points: PositiveInt = 3
    min_cell_share: float = Field(default=0.1, ge=0, le=1)
    # Narrowest strip between two footprints that counts as a gap, in cells.
    min_gap_cells: float = Field(default=2.0, gt=0)
    angle_step_deg: float = Field(default=1.0, gt=0, le=15)
    refine_step_deg: float = Field(default=0.05, gt=0, le=1)
    preview_side: int = Field(default=768, ge=128, le=2048)
    # A mesh face is kept only within this distance of its reference cloud (centroid to
    # nearest point); None keeps every face.
    max_cloud_distance: float | None = Field(default=None, gt=0)


# --- records --------------------------------------------------------------------------------


class SourceRef(BaseModel):
    """A source the cut read: an engine output of an experiment, by path and hash."""

    model_config = _MODEL_CONFIG

    experiment: PositiveInt
    artefact: Artefact
    # The cloud a mesh's faces were measured against, when the cut had a max_cloud_distance.
    reference: Artefact | None = None

    @property
    def stem(self) -> str:
        return f"{self.artefact.role}-{self.artefact.engine}-e{self.experiment}"


class SeparatingLine(BaseModel):
    """A plan-view line between two units of targets, in the frame's plan coordinates
    (`p · x-axis`, `p · y-axis`): `first` keeps `normal · q < offset`, `second` the rest."""

    model_config = _MODEL_CONFIG

    first: str
    second: str
    normal: tuple[float, float]
    offset: float
    angle_deg: float
    # Width of the empty strip the line runs through, model units.
    gap: float


class CutFile(FileRef):
    """One cut file, job-relative, with what it holds."""

    role: SourceRole
    engine: str
    experiment: PositiveInt
    source: str
    points: NonNegativeInt
    faces: NonNegativeInt | None = None
    # A textured mesh's MTL and texture images.
    companions: tuple[FileRef, ...] = ()
    # Along the frame's x (depth), y (width) and z (height), less the outermost few points.
    dimensions: Vec3
    top_above_floor: float
    plan_preview: FileRef
    side_preview: FileRef


class Deliverable(BaseModel):
    """One target's cut (or, where targets touch, their combined cut) from every source."""

    model_config = _MODEL_CONFIG

    label: str
    targets: tuple[Target, ...]
    method: Method
    lines: tuple[SeparatingLine, ...] = ()
    files: tuple[CutFile, ...] = ()
    notes: tuple[str, ...] = ()


class DeliverableSet(BaseModel):
    model_config = _MODEL_CONFIG

    version: PositiveInt
    folder: str
    frame_version: PositiveInt
    sfm: SfmIdentity
    requested: tuple[Target, ...]
    floor_cut: float
    params: CutParams
    sources: tuple[SourceRef, ...]
    deliverables: tuple[Deliverable, ...]
    # Plan view of every source's points by unit, with the separating lines.
    overview: FileRef
    notes: tuple[str, ...] = ()
    # The `tuning.committed` ledger entry this cut follows.
    tuning_commit: PositiveInt | None = None


DELIVERABLES = DocumentStore.versioned(
    kind="deliverable set",
    model=DeliverableSet,
    folder=lambda paths: deliverables_dir(paths) / "records",
    action="deliverables.recorded",
)


def deliverables_dir(paths: JobPaths) -> Path:
    return paths.root / DELIVERABLES_DIR


def latest_deliverables(job: Job) -> DeliverableSet | None:
    return DELIVERABLES.latest(job)


def check_deliverables(job: Job, recorded: DeliverableSet) -> tuple[str, ...]:
    """Cut files that are missing or changed, and sources that went since (pruned or
    archived sources are fine: the cuts are copies)."""
    pruned = pruned_deliverables(job)
    if recorded.version in pruned:
        return (f"deliverables {recorded.version} were {pruned[recorded.version]}",)
    problems = []
    for deliverable in recorded.deliverables:
        for cut in deliverable.files:
            for ref in (cut, *cut.companions, cut.plan_preview, cut.side_preview):
                problem = ref.problem(job)
                if problem:
                    problems.append(f"{deliverable.label}: {problem}")
    state = retention(job)
    read = [s.artefact for s in recorded.sources]
    read += [s.reference for s in recorded.sources if s.reference is not None]
    for artefact in dict.fromkeys(read):
        problem = artefact.problem(job)
        if problem is None:
            continue
        note = state.removed_note(artefact.path)
        if note:
            problems.append(f"source {artefact.path} was {note} (the cuts are kept)")
        else:
            problems.append(f"source {problem}")
    return tuple(problems)


def target_label(target: Target) -> str:
    return "object" if target == "object" else f"neighbour-{target}"


def unit_label(targets: Iterable[Target]) -> str:
    return "+".join(target_label(t) for t in _ordered(targets))


def _rank(target: Target) -> int:
    return -1 if target == "object" else int(target)


def _ordered(targets: Iterable[Target]) -> list[Target]:
    return sorted(set(targets), key=_rank)


# --- geometry -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    """Bounds along the frame axes, in absolute axis coordinates (`p @ axes.T`)."""

    low: np.ndarray
    high: np.ndarray

    def contains(self, local: np.ndarray) -> np.ndarray:
        return np.all((local >= self.low) & (local <= self.high), axis=1)

    def plan_overlaps(self, other: Box) -> bool:
        return bool(
            np.all(self.low[:2] <= other.high[:2]) and np.all(other.low[:2] <= self.high[:2])
        )


def frame_targets(frame: ObjectFrame) -> tuple[Target, ...]:
    return ("object", *(n.id for n in frame.neighbours))


def target_boxes(frame: ObjectFrame, params: CutParams) -> dict[Target, Box]:
    """Each target's box, down to the floor, grown by `params.margin`."""
    axes = np.array(frame.axes)
    centre = axes @ np.array(frame.centre)
    half = np.array(frame.half_extents)
    raw: dict[Target, tuple[np.ndarray, np.ndarray]] = {"object": (centre - half, centre + half)}
    for n in frame.neighbours:
        low, high = np.array(n.low), np.array(n.high)
        pad = frame.params.padding * (high - low)
        raw[n.id] = (low - pad, high + pad)
    floor = frame.floor.level - frame.floor.band
    boxes = {}
    for target, (low, high) in raw.items():
        grow = params.margin * (high - low)
        low, high = low - grow, high + grow
        low[2] = min(low[2], floor)
        boxes[target] = Box(low, high)
    return boxes


def floor_cut(frame: ObjectFrame, params: CutParams) -> float:
    return max(frame.floor.band, params.min_floor_cut)


@dataclass(frozen=True)
class _Side:
    normal: np.ndarray
    offset: float
    below: bool

    def keeps(self, plan: np.ndarray) -> np.ndarray:
        s = plan @ self.normal
        return s < self.offset if self.below else s >= self.offset


@dataclass(frozen=True)
class Region:
    """What one unit keeps: inside any of its boxes, above the floor, on its side of each line."""

    boxes: tuple[Box, ...]
    sides: tuple[_Side, ...] = ()

    def keeps(self, local: np.ndarray, heights: np.ndarray, cut: float) -> np.ndarray:
        inside = np.zeros(len(local), dtype=bool)
        for box in self.boxes:
            inside |= box.contains(local)
        inside &= heights > cut
        for side in self.sides:
            inside &= side.keeps(local[:, :2])
        return inside

    @property
    def low(self) -> np.ndarray:
        return np.min([b.low for b in self.boxes], axis=0)

    @property
    def high(self) -> np.ndarray:
        return np.max([b.high for b in self.boxes], axis=0)


@dataclass(frozen=True)
class Gap:
    normal: np.ndarray
    offset: float
    angle_deg: float
    width: float


# A component is a target's when that target's seeds are in it, or this share of its cells
# holds points inside only that target's box, and the other target has neither.
_REGION_SHARE = 0.1
_TIE = 1e-9


def _codes(cells: np.ndarray) -> np.ndarray:
    return cells[:, 0].astype(np.int64) * (1 << 32) + cells[:, 1].astype(np.int64)


def _seed_codes(seeds: np.ndarray | None, origin: np.ndarray, cell: float) -> np.ndarray:
    """The plan cells of `seeds`, and their eight neighbours (a seed may sit beside the
    densely seen cells)."""
    if seeds is None or not len(seeds):
        return np.empty(0, dtype=np.int64)
    index = np.floor((seeds - origin) / cell).astype(np.int64)
    rings = [index + np.array([dx, dy]) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
    return np.unique(_codes(np.concatenate(rings)))


def footprints(
    plan_a: np.ndarray,
    plan_b: np.ndarray,
    plan_shared: np.ndarray,
    *,
    cell: float,
    params: CutParams,
    seeds_a: np.ndarray | None = None,
    seeds_b: np.ndarray | None = None,
    inner: tuple[int, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plan cell centres of a's footprint, b's, and the unclaimed cells.

    `plan_a` and `plan_b` are points inside only a's or only b's box, `plan_shared` points
    inside both. Cells with too few points are dropped; the rest form connected components
    (touching cells, diagonals included), and each component goes whole to the target it is
    evidently part of: one whose seeds (its sparse cluster's sample) are in it, or with a
    real share of its cells inside only that target's box. A component with evidence for
    both stays unclaimed. One with evidence for neither stays unclaimed too, unless one
    target's box sits inside the other's (`inner`: which, and its plan low and high) and the
    component lies wholly in that inner box: then it is the inner target's. So a target whose
    box sits inside the other's still has a footprint, from its own points.
    """
    empty = np.empty((0, 2))
    points = np.concatenate([p.reshape(-1, 2) for p in (plan_a, plan_b, plan_shared)])
    if not len(points):
        return empty, empty, empty
    kind = np.repeat([0, 1, 2], [len(plan_a), len(plan_b), len(plan_shared)])
    origin = points.min(axis=0)
    index = np.floor((points - origin) / cell).astype(np.int64)
    cells, inverse, counts = np.unique(index, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    minimum = max(params.min_cell_points, params.min_cell_share * float(np.median(counts)))
    keep = counts >= minimum
    only_a = np.bincount(inverse[kind == 0], minlength=len(cells)) > 0
    only_b = np.bincount(inverse[kind == 1], minlength=len(cells)) > 0
    kept = np.flatnonzero(keep)
    if not len(kept):
        return empty, empty, empty
    labels = voxel_components(
        np.column_stack([cells[kept] + 0.5, np.zeros(len(kept))]).astype(np.float64), 1.0
    )
    codes = _codes(cells[kept])
    hit_a = np.isin(codes, _seed_codes(seeds_a, origin, cell))
    hit_b = np.isin(codes, _seed_codes(seeds_b, origin, cell))
    owner = np.full(len(kept), 2)
    for label in range(int(labels.max()) + 1):
        members = labels == label
        evidence_a = hit_a[members].any() or only_a[kept[members]].mean() >= _REGION_SHARE
        evidence_b = hit_b[members].any() or only_b[kept[members]].mean() >= _REGION_SHARE
        if evidence_a != evidence_b:
            owner[members] = 0 if evidence_a else 1
        elif not evidence_a and inner is not None:
            which, low, high = inner
            centre = origin + (cells[kept[members]] + 0.5) * cell
            if ((centre >= low) & (centre <= high)).all():
                owner[members] = which
    centres = origin + (cells[kept] + 0.5) * cell
    return centres[owner == 0], centres[owner == 1], centres[owner == 2]


def _widest(
    a: np.ndarray, b: np.ndarray, shared: np.ndarray, angles_deg: np.ndarray
) -> tuple[float, float, float] | None:
    """(width, offset, angle) of the widest empty strip between footprints `a` (below the
    line) and `b`, over `angles_deg` (ascending, so a tie goes to the lowest angle); None
    when no direction has them apart."""
    best = None
    for start in range(0, len(angles_deg), _ANGLE_CHUNK):
        chunk = angles_deg[start : start + _ANGLE_CHUNK]
        theta = np.radians(chunk)
        normals = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        top_a = (a @ normals.T).max(axis=0)
        bottom_b = (b @ normals.T).min(axis=0)
        apart = np.flatnonzero(top_a < bottom_b)
        if not len(apart):
            continue
        projected = shared @ normals[apart].T
        for column, k in enumerate(apart):
            s = projected[:, column]
            inner = np.sort(s[(s > top_a[k]) & (s < bottom_b[k])])
            stops = np.concatenate([[top_a[k]], inner, [bottom_b[k]]])
            widths = np.diff(stops)
            j = int(np.argmax(widths))
            # Widths equal to within rounding are a tie, which the lower angle keeps.
            if best is None or widths[j] > best[0] + _TIE:
                best = (float(widths[j]), float((stops[j] + stops[j + 1]) / 2), float(chunk[k]))
    return best


def find_gap(
    plan_a: np.ndarray,
    plan_b: np.ndarray,
    plan_shared: np.ndarray,
    *,
    cell: float,
    params: CutParams,
    seeds_a: np.ndarray | None = None,
    seeds_b: np.ndarray | None = None,
    inner: tuple[int, np.ndarray, np.ndarray] | None = None,
) -> Gap | None:
    """The plan-view line through the widest strip between a's footprint (kept below it) and
    b's (`footprints`), among the unclaimed cells; None when the footprints cannot be put on
    opposite sides of any line (an empty footprint included)."""
    a, b, shared = footprints(
        plan_a,
        plan_b,
        plan_shared,
        cell=cell,
        params=params,
        seeds_a=seeds_a,
        seeds_b=seeds_b,
        inner=inner,
    )
    if not len(a) or not len(b):
        return None
    coarse = _widest(a, b, shared, np.arange(0.0, 360.0, params.angle_step_deg))
    if coarse is None:
        return None
    step = params.angle_step_deg
    fine_angles = coarse[2] + np.arange(-step, step + 1e-9, params.refine_step_deg)
    fine = _widest(a, b, shared, np.unique(np.mod(np.round(fine_angles, 9), 360.0)))
    candidates = [coarse] if fine is None else [coarse, fine]
    widest = max(c[0] for c in candidates)
    width, offset, angle = min((c for c in candidates if c[0] >= widest - _TIE), key=lambda c: c[2])
    theta = np.radians(angle)
    # Cell centres stand for points up to half a cell either side, along both grid axes.
    slack = cell * (abs(np.cos(theta)) + abs(np.sin(theta)))
    return Gap(np.array([np.cos(theta), np.sin(theta)]), offset, angle, max(0.0, width - slack))


@dataclass
class Unit:
    """Targets cut together: one, or several that touch."""

    targets: frozenset[Target]
    boxes: tuple[Box, ...]
    lines: list[tuple[SeparatingLine, _Side]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return unit_label(self.targets)

    def contains(self, local: np.ndarray) -> np.ndarray:
        inside = np.zeros(len(local), dtype=bool)
        for box in self.boxes:
            inside |= box.contains(local)
        return inside

    def overlaps(self, other: Unit) -> bool:
        return any(a.plan_overlaps(b) for a in self.boxes for b in other.boxes)

    def region(self) -> Region:
        return Region(self.boxes, tuple(side for _, side in self.lines))

    @property
    def method(self) -> Method:
        if len(self.targets) > 1:
            return "combined"
        return "line" if self.lines else "box"


def _inner(u: Unit, v: Unit) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Which of two one-box units has its plan box inside the other's (0 for u, 1 for v)."""
    if len(u.boxes) != 1 or len(v.boxes) != 1:
        return None
    (a,), (b,) = u.boxes, v.boxes
    for which, inside, outside in ((0, a, b), (1, b, a)):
        if (inside.low[:2] >= outside.low[:2]).all() and (
            inside.high[:2] <= outside.high[:2]
        ).all():
            return which, inside.low[:2], inside.high[:2]
    return None


def _merge(a: Unit, b: Unit) -> Unit:
    return Unit(a.targets | b.targets, a.boxes + b.boxes)


def plan_units(
    frame: ObjectFrame,
    requested: Sequence[Target],
    local: np.ndarray,
    heights: np.ndarray,
    params: CutParams,
) -> list[Unit]:
    """Every target as a unit, with requested targets that touch merged, and the lines
    between overlapping units that a requested unit needs. `local` is the reference points in
    axis coordinates.

    An unrequested target that touches a requested one gets no line: what of it is inside the
    requested target's box stays with that target, and a note says so.
    """
    boxes = target_boxes(frame, params)
    above = heights > floor_cut(frame, params)
    wanted = set(requested)
    units = [Unit(frozenset({t}), (boxes[t],)) for t in frame_targets(frame)]
    gaps: dict[tuple[frozenset[Target], frozenset[Target]], tuple[Gap | None, float]] = {}
    axes = np.array(frame.axes)
    samples = {n.id: np.array(n.sample).reshape(-1, 3) @ axes.T for n in frame.neighbours}

    def seeds(unit: Unit) -> np.ndarray:
        found = [samples[t][:, :2] for t in unit.targets if t in samples]
        return np.concatenate(found) if found else np.empty((0, 2))

    def gap_between(u: Unit, v: Unit) -> tuple[Gap | None, float]:
        key = (u.targets, v.targets)
        if key not in gaps:
            low = np.minimum(u.region().low, v.region().low)[:2]
            high = np.maximum(u.region().high, v.region().high)[:2]
            cell = float((high - low).max()) / params.cells_across
            in_u, in_v = u.contains(local) & above, v.contains(local) & above
            plan = local[:, :2]
            found = find_gap(
                plan[in_u & ~in_v],
                plan[in_v & ~in_u],
                plan[in_u & in_v],
                cell=cell,
                params=params,
                seeds_a=seeds(u),
                seeds_b=seeds(v),
                inner=_inner(u, v),
            )
            gaps[key] = (found, cell)
        return gaps[key]

    def clear(gap: Gap | None, cell: float) -> bool:
        return gap is not None and gap.width >= params.min_gap_cells * cell

    def touch_note(u: Unit, v: Unit, gap: Gap | None, cell: float, after: str) -> str:
        width = "no gap" if gap is None else f"a gap of only {gap.width:.3g}"
        return (
            f"{u.label} and {v.label} touch ({width} between their plan-view footprints, "
            f"under {params.min_gap_cells:g} cells of {cell:.3g}): {after}"
        )

    merged = True
    while merged:
        merged = False
        for i, u in enumerate(units):
            for v in units[i + 1 :]:
                if not (u.targets & wanted and v.targets & wanted) or not u.overlaps(v):
                    continue
                gap, cell = gap_between(u, v)
                if clear(gap, cell):
                    continue
                combined = _merge(u, v)
                combined.notes.extend(
                    [*u.notes, *v.notes, touch_note(u, v, gap, cell, "cut together")]
                )
                units = [w for w in units if w is not u and w is not v] + [combined]
                merged = True
                break
            if merged:
                break
    units.sort(key=lambda w: _rank(_ordered(w.targets)[0]))
    for i, u in enumerate(units):
        for v in units[i + 1 :]:
            if not (u.targets & wanted or v.targets & wanted) or not u.overlaps(v):
                continue
            gap, cell = gap_between(u, v)
            if not clear(gap, cell):
                # Only one of them is requested (requested pairs that touch were merged).
                inside = u if u.targets & wanted else v
                other = v if inside is u else u
                inside.notes.append(
                    touch_note(
                        u,
                        v,
                        gap,
                        cell,
                        f"what of {other.label} is inside {inside.label}'s box stays in its cut",
                    )
                )
                continue
            assert gap is not None
            line = SeparatingLine(
                first=u.label,
                second=v.label,
                normal=(float(gap.normal[0]), float(gap.normal[1])),
                offset=gap.offset,
                angle_deg=gap.angle_deg,
                gap=gap.width,
            )
            u_side = _Side(gap.normal, gap.offset, below=True)
            v_side = _Side(gap.normal, gap.offset, below=False)
            u.lines.append((line, u_side))
            v.lines.append((line, v_side))
            in_u, in_v = u.contains(local) & above, v.contains(local) & above
            plan = local[:, :2]
            for unit, side, own, other in ((u, u_side, in_u, in_v), (v, v_side, in_v, in_u)):
                alone = own & ~other
                wrong = int((alone & ~side.keeps(plan)).sum())
                unit.notes.append(
                    f"line {line.first} | {line.second}: {wrong} of {int(alone.sum())} points "
                    f"inside only {unit.label}'s box fall on the other side and are cut away"
                )
    return units


# --- sources --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Source:
    """A source to cut, as the caller located it."""

    experiment: int
    role: SourceRole
    engine: str
    path: Path
    # A mesh's reference cloud for `CutParams.max_cloud_distance`, in the SfM frame.
    reference: Path | None = None

    @property
    def mesh_frame(self) -> MeshFrame:
        return "sfm" if self.engine == "openmvs" else "meshroom_obj"


@dataclass(frozen=True)
class _Loaded:
    ref: SourceRef
    path: Path
    points: np.ndarray
    colors: np.ndarray | None = None
    mesh: Mesh | None = None
    # Per face: within max_cloud_distance of the reference cloud; None when not filtered.
    near: np.ndarray | None = None


def _missing(job: Job, path: Path) -> str | None:
    root = job.paths.root.resolve()
    resolved = path.resolve()
    return retention(job).removed_note(
        resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else str(path)
    )


def _load(job: Job, source: Source, max_cloud_distance: float | None = None) -> _Loaded:
    if not source.path.is_file():
        note = _missing(job, source.path)
        raise DeliverableError(
            f"experiment {source.experiment}'s {source.role} {source.path} "
            + (f"was {note}" if note else "is missing")
        )
    ref = SourceRef(
        experiment=source.experiment,
        artefact=Artefact.of(job, source.role, source.path, engine=source.engine),
    )
    try:
        if source.role in CLOUD_ROLES:
            cloud = read_ply_points(source.path)
            return _Loaded(ref, source.path, cloud.points, cloud.colors)
        mesh = read_obj(
            source.path, texture_coords=source.role == "textured_mesh", frame=source.mesh_frame
        )
    except OutputFormatError as err:
        raise DeliverableError(str(err)) from None
    if max_cloud_distance is None:
        return _Loaded(ref, source.path, mesh.vertices, mesh=mesh)
    reference, cloud = _reference(job, source)
    if len(mesh.faces) == 0:
        near = np.zeros(0, dtype=bool)
    else:
        near = cloud_distance(mesh.vertices, mesh.faces, cloud) <= max_cloud_distance
    ref = ref.model_copy(update={"reference": reference})
    return _Loaded(ref, source.path, mesh.vertices, mesh=mesh, near=near)


def _reference(job: Job, source: Source) -> tuple[Artefact, np.ndarray]:
    what = "fused cloud" if source.engine == "meshroom" else "dense cloud"
    path = source.reference
    if path is None:
        raise DeliverableError(
            f"experiment {source.experiment}'s {source.role} has no reference cloud (its "
            f"{what}) to measure max_cloud_distance against"
        )
    if not path.is_file():
        note = _missing(job, path)
        raise DeliverableError(
            f"experiment {source.experiment}'s reference cloud {path} "
            + (f"was {note}" if note else "is missing")
        )
    role: SourceRole = "fused_dense_cloud" if source.engine == "meshroom" else "dense_cloud"
    try:
        points = read_ply_points(path).points
    except OutputFormatError as err:
        raise DeliverableError(str(err)) from None
    if len(points) == 0:
        raise DeliverableError(f"experiment {source.experiment}'s reference cloud {path} is empty")
    return Artefact.of(job, role, path, engine=source.engine), points


# --- writing --------------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _trimmed(values: np.ndarray, trim: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(trim, (len(values) - 1) // 2)
    ordered = np.sort(values, axis=0)
    return ordered[k], ordered[len(values) - 1 - k]


def write_obj(
    path: Path, mesh: Mesh, keep_faces: np.ndarray, *, mtllib: str | None = None
) -> tuple[int, int, np.ndarray]:
    """The kept faces as a compact OBJ in the mesh's (SfM) frame, with their UVs and
    materials when `mtllib` is given; returns (vertices, faces, kept vertex indices)."""
    faces = mesh.faces[keep_faces]
    used, remapped = np.unique(faces, return_inverse=True)
    remapped = remapped.reshape(-1, 3) + 1
    textured = mtllib is not None and mesh.uvs is not None and mesh.face_uvs is not None
    with path.open("w", encoding="ascii") as f:
        f.write("# SfM frame (reconstruct-anything deliverable)\n")
        if textured:
            f.write(f"mtllib {mtllib}\n")
        np.savetxt(f, mesh.vertices[used], fmt="v %.6f %.6f %.6f")
        if textured:
            assert mesh.uvs is not None and mesh.face_uvs is not None
            uv_faces = mesh.face_uvs[keep_faces]
            used_uv, uv_remapped = np.unique(uv_faces, return_inverse=True)
            uv_remapped = uv_remapped.reshape(-1, 3) + 1
            np.savetxt(f, mesh.uvs[used_uv], fmt="vt %.6f %.6f")
            corners = np.stack([remapped, uv_remapped], axis=2).reshape(-1, 6)
            materials = (
                mesh.face_materials[keep_faces]
                if mesh.face_materials is not None
                else np.full(len(faces), -1)
            )
            starts = np.flatnonzero(np.diff(materials, prepend=-2))
            for i, start in enumerate(starts):
                end = starts[i + 1] if i + 1 < len(starts) else len(faces)
                if materials[start] >= 0:
                    f.write(f"usemtl {mesh.materials[materials[start]]}\n")
                np.savetxt(f, corners[start:end], fmt="f %d/%d %d/%d %d/%d")
        else:
            np.savetxt(f, remapped, fmt="f %d %d %d")
    return len(used), len(faces), used


# Texture-map statements whose last token is an image file.
_MAP_HEADS = ("bump", "disp", "decal", "refl")
# Transparency in any form: the cut MTL is opaque (`d 1.0`).
_DROPPED = ("Tr", "d", "map_d", "map_Tr")


@dataclass(frozen=True)
class Material:
    """One MTL material: its statements, with each texture map resolved to its image."""

    name: str
    # (statement, its options, the image) per map, and every other kept statement as is.
    maps: tuple[tuple[str, tuple[str, ...], Path], ...]
    other: tuple[str, ...]

    @property
    def colour_texture(self) -> Path | None:
        return next((path for head, _, path in self.maps if head == "map_Kd"), None)


def read_materials(mtl: Path) -> dict[str, Material]:
    """The materials of an MTL; DeliverableError if it cannot be read or a texture path
    leaves its folder (a cut copies each texture beside its own MTL)."""
    try:
        text = mtl.read_text(encoding="utf-8", errors="replace")
    except OSError as err:
        raise DeliverableError(f"{mtl} cannot be read: {err}") from None
    folder = mtl.parent.resolve()
    found: dict[str, tuple[list, list]] = {}
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        head, _, rest = line.partition(" ")
        if head == "newmtl":
            current = found.setdefault(rest.strip(), ([], []))
            continue
        if current is None or not line or line.startswith("#") or head in _DROPPED:
            continue
        if head.startswith("map_") or head in _MAP_HEADS:
            tokens = rest.split()
            if not tokens:
                continue
            path = (folder / tokens[-1]).resolve()
            if not path.is_relative_to(folder):
                raise DeliverableError(f"{mtl}: texture {tokens[-1]} is outside its folder")
            current[0].append((head, tuple(tokens[:-1]), path))
        else:
            current[1].append(line)
    return {name: Material(name, tuple(m), tuple(o)) for name, (m, o) in found.items()}


def _link_or_copy(source: Path, target: Path) -> None:
    """Hard-link where the filesystem allows (textures run to hundreds of MB), else copy.
    Safe for a write-once cut: nothing ever writes to either path again."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def write_opaque_mtl(
    materials: dict[str, Material], wanted: Iterable[str], mtl: Path
) -> list[Path]:
    """The `wanted` materials as an opaque MTL at `mtl`, with their textures beside it;
    returns the files written (the MTL first)."""
    wanted = set(wanted)
    missing = sorted(wanted - set(materials))
    if missing:
        raise DeliverableError(f"the MTL has no material(s) {missing}")
    written: list[Path] = []
    placed: dict[str, Path] = {}
    lines: list[str] = []
    for name in sorted(wanted):
        material = materials[name]
        lines.append(f"newmtl {name}")
        lines.extend(material.other)
        for head, options, path in material.maps:
            if placed.get(path.name, path) != path:
                raise DeliverableError(f"two textures named {path.name} in different folders")
            if path.name not in placed:
                if not path.is_file():
                    raise DeliverableError(f"texture {path} is missing")
                try:
                    _link_or_copy(path, mtl.parent / path.name)
                except OSError as err:
                    raise DeliverableError(f"texture {path} cannot be read: {err}") from None
                placed[path.name] = path
                written.append(mtl.parent / path.name)
            lines.append(" ".join([head, *options, path.name]))
        lines += ["d 1.0", ""]
    mtl.write_text("\n".join(lines))
    return [mtl, *written]


# --- previews -------------------------------------------------------------------------------


def _face_colours(mesh: Mesh, keep: np.ndarray, materials: dict[str, Material]) -> np.ndarray:
    """A colour per kept face: its texture at the face's mean UV, else Lambert shading."""
    faces = mesh.faces[keep]
    tri = mesh.vertices[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.divide(normal, length, out=np.zeros_like(normal), where=length > 0)
    light = np.array([0.4, 0.3, 0.87])
    shade = 60 + 180 * np.abs(normal @ (light / np.linalg.norm(light)))
    colours = np.repeat(shade[:, None], 3, axis=1).astype(np.uint8)
    if not materials or mesh.uvs is None or mesh.face_uvs is None:
        return colours
    textures = {n: m.colour_texture for n, m in materials.items() if m.colour_texture}
    uv = mesh.uvs[mesh.face_uvs[keep]].mean(axis=1)
    materials = (
        mesh.face_materials[keep] if mesh.face_materials is not None else np.zeros(len(faces), int)
    )
    for index, name in enumerate(mesh.materials):
        chosen = materials == index
        if not chosen.any() or name not in textures:
            continue
        try:
            image = read_texture(textures[name])
        # OpenMVS writes one texture of up to 16k x 16k, past Pillow's decompression-bomb
        # limit: such a face keeps its shading in the preview.
        except (OSError, OutputFormatError, Image.DecompressionBombError):
            continue
        h, w = image.shape[:2]
        cols = np.clip((uv[chosen, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
        rows = np.clip((1 - uv[chosen, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
        texels = image[rows, cols]
        colours[chosen] = texels[:, :3] if texels.shape[1] >= 3 else np.repeat(texels, 3, 1)
    return colours


@dataclass(frozen=True)
class _View:
    """A raster over plan coordinates (u = frame y, v = frame x) or a side view."""

    u0: float
    v0: float
    pixel: float
    width: int
    height: int


def _view(u_range: tuple[float, float], v_range: tuple[float, float], side: int) -> _View:
    span = max(u_range[1] - u_range[0], v_range[1] - v_range[0], 1e-9)
    pixel = span / (side - 1)
    width = int((u_range[1] - u_range[0]) / pixel) + 1
    height = int((v_range[1] - v_range[0]) / pixel) + 1
    return _View(u_range[0], v_range[0], pixel, max(width, 1), max(height, 1))


def _splat(view: _View, u: np.ndarray, v: np.ndarray, order: np.ndarray, colours: np.ndarray):
    image = np.empty((view.height, view.width, 3), np.uint8)
    image[:] = _BACKGROUND
    cols = ((u - view.u0) / view.pixel).astype(np.int64)
    rows = ((v - view.v0) / view.pixel).astype(np.int64)
    ok = (cols >= 0) & (cols < view.width) & (rows >= 0) & (rows < view.height)
    sequence = order[ok[order]]
    image[rows[sequence], cols[sequence]] = colours[sequence]
    drawn = np.zeros((view.height, view.width), dtype=bool)
    drawn[rows[sequence], cols[sequence]] = True
    _fill(image, drawn, passes=2)
    return Image.fromarray(image)


def _fill(image: np.ndarray, drawn: np.ndarray, passes: int) -> None:
    """Give empty pixels a drawn neighbour's colour, so sparse points read as surfaces."""
    for _ in range(passes):
        grown = drawn.copy()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            src = (
                slice(max(-dr, 0), image.shape[0] - max(dr, 0)),
                slice(max(-dc, 0), image.shape[1] - max(dc, 0)),
            )
            dst = (
                slice(max(dr, 0), image.shape[0] - max(-dr, 0)),
                slice(max(dc, 0), image.shape[1] - max(-dc, 0)),
            )
            take = drawn[src] & ~grown[dst]
            image[dst][take] = image[src][take]
            grown[dst] |= take
        drawn = grown


def previews(
    local: np.ndarray, heights: np.ndarray, colours: np.ndarray, region: Region, side: int
) -> tuple[Image.Image, Image.Image]:
    """Plan view (looking down, front at the bottom, right to the right) and side view
    (from the front) of points in axis coordinates, framed on the region's boxes."""
    low, high = region.low, region.high
    plan = _view((low[1], high[1]), (low[0], high[0]), side)
    plan_image = _splat(plan, local[:, 1], local[:, 0], np.argsort(heights, kind="stable"), colours)
    top = float(max(heights.max(initial=0.0), high[2] - low[2]))
    elevation = _view((low[1], high[1]), (-top, 0.0), side)
    side_image = _splat(
        elevation, local[:, 1], -heights, np.argsort(local[:, 0], kind="stable"), colours
    )
    return plan_image, side_image


def _overview(
    local: np.ndarray,
    colours: np.ndarray,
    heights: np.ndarray,
    units: Sequence[Unit],
    labels: np.ndarray,
    side: int,
) -> Image.Image:
    low = np.min([u.region().low for u in units], axis=0)
    high = np.max([u.region().high for u in units], axis=0)
    view = _view((low[1], high[1]), (low[0], high[0]), side)
    tinted = (colours.astype(np.float64) * 0.35).astype(np.uint8)
    for k in range(len(units)):
        chosen = labels == k
        tint = np.array(_TINTS[k % len(_TINTS)], dtype=np.float64)
        tinted[chosen] = np.clip(colours[chosen] * 0.5 + tint * 0.5, 0, 255).astype(np.uint8)
    image = _splat(view, local[:, 1], local[:, 0], np.argsort(heights, kind="stable"), tinted)
    draw = ImageDraw.Draw(image)
    drawn = set()
    for unit in units:
        for line, _ in unit.lines:
            key = (line.first, line.second)
            if key in drawn:
                continue
            drawn.add(key)
            n = np.array(line.normal)
            base = n * line.offset
            along = np.array([-n[1], n[0]])
            reach = (high[:2] - low[:2]).max() * 2
            ends = [base - along * reach, base + along * reach]
            pixels = [
                ((x_y[1] - view.u0) / view.pixel, (x_y[0] - view.v0) / view.pixel) for x_y in ends
            ]
            draw.line(pixels, fill=(255, 60, 60), width=2)
    for k, unit in enumerate(units):
        for box in unit.boxes:
            draw.rectangle(
                (
                    (box.low[1] - view.u0) / view.pixel,
                    (box.low[0] - view.v0) / view.pixel,
                    (box.high[1] - view.u0) / view.pixel,
                    (box.high[0] - view.v0) / view.pixel,
                ),
                outline=_TINTS[k % len(_TINTS)],
            )
        draw.text((4, 4 + 12 * k), unit.label, fill=_TINTS[k % len(_TINTS)])
    return image


# --- cutting --------------------------------------------------------------------------------


@dataclass(frozen=True)
class _CutFile:
    relative: str
    sha256: str
    role: SourceRole
    engine: str
    experiment: int
    source: str
    points: int
    faces: int | None
    companions: tuple[tuple[str, str], ...]
    dimensions: Vec3
    top_above_floor: float
    plan: tuple[str, str]
    side: tuple[str, str]


@dataclass(frozen=True)
class _Planned:
    label: str
    targets: tuple[Target, ...]
    method: Method
    lines: tuple[SeparatingLine, ...]
    files: tuple[_CutFile, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class PreparedCut:
    """Cut files written to a staging folder, not yet recorded (`record_cut`)."""

    staging: Path
    frame: ObjectFrame
    requested: tuple[Target, ...]
    floor_cut: float
    params: CutParams
    sources: tuple[SourceRef, ...]
    deliverables: tuple[_Planned, ...]
    overview: tuple[str, str]
    notes: tuple[str, ...]
    tuning_commit: int | None = None


_PREVIEW_BYTES = 8 << 20


def _upper_bytes(source: _Loaded) -> int:
    """Most one cut of a source can write: the source's size (a cut holds a subset, at no
    more precision), and for a textured mesh its textures, should they have to be copied."""
    size = source.ref.artefact.bytes
    if source.mesh is not None and source.mesh.mtllib:
        try:
            materials = read_materials(source.path.parent / source.mesh.mtllib)
        except DeliverableError:
            return size
        textures = {path for m in materials.values() for _, _, path in m.maps}
        size += sum(p.stat().st_size for p in textures if p.is_file())
    return size


def _sweep_staging(root: Path) -> None:
    staging = root / _STAGING
    if not staging.is_dir():
        return
    cutoff = time.time() - _STAGING_MAX_AGE_S
    for entry in staging.iterdir():
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def _relative(staging: Path, path: Path) -> tuple[str, str]:
    return path.relative_to(staging).as_posix(), _sha256(path)


def prepare_cut(
    job: Job,
    frame: ObjectFrame,
    sources: Sequence[Source],
    requested: Sequence[Target] = ("object",),
    params: CutParams | None = None,
    *,
    policy: StoragePolicy | None = None,
    tuning_commit: int | None = None,
) -> PreparedCut:
    """Cut every source to each requested target (or touching group) into a staging folder.

    Sources must be of the frame's solve: the caller checks that (by experiment), and that
    `tuning_commit` is a commit of the job. With a `policy`, refused when the cut's upper-bound
    size would break the disk floor or quota."""
    params = params or CutParams()
    known = frame_targets(frame)
    unknown = [t for t in requested if t not in known]
    if unknown or not requested:
        raise DeliverableError(
            f"targets {unknown or 'none given'} are not in object frame {frame.version}; its "
            f"targets: {', '.join(map(str, known))}"
        )
    if not sources:
        raise DeliverableError("no sources to cut: name experiments with clouds or meshes")
    try:
        loaded = [_load(job, s, params.max_cloud_distance) for s in sources]
    except FileNotFoundError as err:
        raise DeliverableError(
            f"a source went while it was read ({err.filename}); it may have been pruned "
            "meanwhile: call again"
        ) from None
    axes = np.array(frame.axes)
    cut = floor_cut(frame, params)
    reference = np.concatenate([s.points for s in loaded])
    ref_colours = np.concatenate(
        [s.colors if s.colors is not None else np.tile(_GREY, (len(s.points), 1)) for s in loaded]
    )
    ref_local = reference @ axes.T
    ref_heights = frame.floor.heights(reference)
    units = plan_units(frame, requested, ref_local, ref_heights, params)
    wanted = [u for u in units if u.targets & set(requested)]
    if policy is not None:
        estimate = len(wanted) * (sum(_upper_bytes(s) for s in loaded) + _PREVIEW_BYTES)
        disk = check_disk(policy, estimate, job_bytes=job_usage(job.paths).total)
        if not disk.allowed:
            raise DeliverableError(
                f"cutting {len(wanted)} deliverable(s) may write up to "
                f"{format_bytes(estimate)}: {disk.reason}. Free space (prune, or "
                "prune_deliverables), or cut fewer sources"
            )

    root = deliverables_dir(job.paths)
    _sweep_staging(root)
    staging = root / _STAGING / uuid.uuid4().hex
    staging.mkdir(parents=True)
    try:
        planned = [_cut_unit(staging, frame, unit, loaded, cut, params) for unit in wanted]
        labels = np.full(len(reference), -1)
        for k, unit in enumerate(units):
            labels[unit.region().keeps(ref_local, ref_heights, cut) & (labels < 0)] = k
        shown = ref_heights > cut
        overview = _overview(
            ref_local[shown],
            ref_colours[shown],
            ref_heights[shown],
            units,
            labels[shown],
            params.preview_side,
        )
        overview_path = staging / "overview-plan.png"
        overview.save(overview_path)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    notes = [f"floor removed up to {cut:.4g} above the floor"]
    for source in loaded:
        if source.near is not None:
            notes.append(
                f"{source.ref.stem}: {int((~source.near).sum())} of {len(source.near)} faces "
                f"farther than {params.max_cloud_distance:g} from its reference cloud dropped"
            )
    return PreparedCut(
        staging=staging,
        frame=frame,
        requested=tuple(requested),
        floor_cut=cut,
        params=params,
        sources=tuple(s.ref for s in loaded),
        deliverables=tuple(planned),
        overview=_relative(staging, overview_path),
        notes=tuple(notes),
        tuning_commit=tuning_commit,
    )


def _cut_unit(
    staging: Path,
    frame: ObjectFrame,
    unit: Unit,
    loaded: Sequence[_Loaded],
    cut: float,
    params: CutParams,
) -> _Planned:
    axes = np.array(frame.axes)
    region = unit.region()
    folder = staging / unit.label
    (folder / "previews").mkdir(parents=True)
    files = []
    notes = list(unit.notes)
    for source in loaded:
        local = source.points @ axes.T
        heights = frame.floor.heights(source.points)
        keep = region.keeps(local, heights, cut)
        artefact = source.ref.artefact
        stem = source.ref.stem
        if source.mesh is None:
            if not keep.any():
                notes.append(f"{stem}: no points inside the cut")
                continue
            colours = source.colors[keep] if source.colors is not None else None
            out = folder / f"{stem}.ply"
            write_ply(
                out,
                source.points[keep],
                colours if colours is not None else np.tile(_GREY, (int(keep.sum()), 1)),
            )
            kept_local, kept_heights = local[keep], heights[keep]
            preview_colours = (
                colours if colours is not None else np.tile(_GREY, (int(keep.sum()), 1))
            )
            companions: list[Path] = []
            count, faces = int(keep.sum()), None
        else:
            mesh = source.mesh
            keep_faces = keep[mesh.faces].all(axis=1)
            if source.near is not None:
                keep_faces &= source.near
            if not keep_faces.any():
                notes.append(f"{stem}: no faces inside the cut")
                continue
            materials, companions = {}, []
            if artefact.role == "textured_mesh" and mesh.mtllib is not None:
                used_materials = (
                    {
                        mesh.materials[i]
                        for i in np.unique(mesh.face_materials[keep_faces])
                        if i >= 0
                    }
                    if mesh.face_materials is not None
                    else set()
                )
                mesh_folder = folder / stem
                mesh_folder.mkdir()
                try:
                    materials = read_materials(source.path.parent / mesh.mtllib)
                    companions = write_opaque_mtl(
                        materials, used_materials, mesh_folder / Path(mesh.mtllib).name
                    )
                except DeliverableError as err:
                    shutil.rmtree(mesh_folder)
                    materials, companions = {}, []
                    notes.append(f"{stem}: cut untextured, its materials are unusable: {err}")
            if companions:
                out = mesh_folder / "mesh.obj"
                count, faces, used = write_obj(out, mesh, keep_faces, mtllib=companions[0].name)
            else:
                out = folder / f"{stem}.obj"
                count, faces, used = write_obj(out, mesh, keep_faces)
            kept_faces = mesh.faces[keep_faces]
            centroids = mesh.vertices[kept_faces].mean(axis=1)
            kept_local = centroids @ axes.T
            kept_heights = frame.floor.heights(centroids)
            preview_colours = _face_colours(mesh, keep_faces, materials)
            dims_local, dims_heights = local[used], heights[used]
        if source.mesh is None:
            dims_local, dims_heights = kept_local, kept_heights
        low, high = _trimmed(dims_local, frame.params.trim_points)
        top = float(_trimmed(dims_heights[:, None], frame.params.trim_points)[1][0])
        plan, side = previews(
            kept_local, kept_heights, preview_colours, region, params.preview_side
        )
        plan_path = folder / "previews" / f"{stem}-plan.png"
        side_path = folder / "previews" / f"{stem}-side.png"
        plan.save(plan_path)
        side.save(side_path)
        relative, sha = _relative(staging, out)
        files.append(
            _CutFile(
                relative=relative,
                sha256=sha,
                role=artefact.role,  # type: ignore[arg-type]
                engine=artefact.engine,
                experiment=source.ref.experiment,
                source=artefact.path,
                points=count,
                faces=faces,
                companions=tuple(_relative(staging, p) for p in companions),
                dimensions=as_vec3(high - low),
                top_above_floor=top,
                plan=_relative(staging, plan_path),
                side=_relative(staging, side_path),
            )
        )
    return _Planned(
        label=unit.label,
        targets=tuple(_ordered(unit.targets)),
        method=unit.method,
        lines=tuple(line for line, _ in unit.lines),
        files=tuple(files),
        notes=tuple(notes),
    )


def _ref(folder: str, pair: tuple[str, str]) -> FileRef:
    return FileRef(path=f"{folder}/{pair[0]}", sha256=pair[1])


def record_cut(job: Job, prepared: PreparedCut, *, actor: Actor, reason: str) -> DeliverableSet:
    """Move the staged cut to `deliverables/<version>` and record it; the staging folder is
    gone afterwards either way."""
    root = deliverables_dir(job.paths)

    def build(version: int) -> DeliverableSet:
        target = root / str(version)
        if target.exists():  # left by a record interrupted after the move: never recorded
            shutil.rmtree(target)
        os.rename(prepared.staging, target)
        folder = target.relative_to(job.paths.root).as_posix()
        deliverables = tuple(
            Deliverable(
                label=p.label,
                targets=p.targets,
                method=p.method,
                lines=p.lines,
                files=tuple(
                    CutFile(
                        path=f"{folder}/{f.relative}",
                        sha256=f.sha256,
                        role=f.role,
                        engine=f.engine,
                        experiment=f.experiment,
                        source=f.source,
                        points=f.points,
                        faces=f.faces,
                        companions=tuple(_ref(folder, c) for c in f.companions),
                        dimensions=f.dimensions,
                        top_above_floor=f.top_above_floor,
                        plan_preview=_ref(folder, f.plan),
                        side_preview=_ref(folder, f.side),
                    )
                    for f in p.files
                ),
                notes=p.notes,
            )
            for p in prepared.deliverables
        )
        return DeliverableSet(
            version=version,
            folder=folder,
            frame_version=prepared.frame.version,
            sfm=prepared.frame.sfm,
            requested=prepared.requested,
            floor_cut=prepared.floor_cut,
            params=prepared.params,
            sources=prepared.sources,
            deliverables=deliverables,
            overview=_ref(folder, prepared.overview),
            notes=prepared.notes,
            tuning_commit=prepared.tuning_commit,
        )

    try:
        return DELIVERABLES.create_next(
            job,
            build,
            actor=actor,
            reason=reason,
            details={
                "frame_version": prepared.frame.version,
                "targets": [target_label(t) for t in prepared.requested],
                "experiments": sorted({s.experiment for s in prepared.sources}),
                "tuning_commit": prepared.tuning_commit,
            },
        )
    finally:
        shutil.rmtree(prepared.staging, ignore_errors=True)


def cut_deliverables(
    job: Job,
    frame: ObjectFrame,
    sources: Sequence[Source],
    requested: Sequence[Target] = ("object",),
    params: CutParams | None = None,
    *,
    actor: Actor = "agent",
    reason: str,
    tuning_commit: int | None = None,
) -> DeliverableSet:
    """`prepare_cut` then `record_cut` with the same handle."""
    prepared = prepare_cut(job, frame, sources, requested, params, tuning_commit=tuning_commit)
    return record_cut(job, prepared, actor=actor, reason=reason)


_SHEET_GUTTER = 4
_SHEET_LINE = 14


def deliverables_sheet(job: Job, recorded: DeliverableSet, *, max_side: int) -> Image.Image:
    """One image for the agent: the overview, then each deliverable's first file in plan and
    side view, labelled."""
    tile = (max_side - 3 * _SHEET_GUTTER) // 2
    rows: list[tuple[str, list[Path]]] = [
        ("overview: every cut and line", [recorded.overview.resolve(job)])
    ]
    for deliverable in recorded.deliverables:
        if deliverable.files:
            first = deliverable.files[0]
            name = f"{deliverable.label}: {Path(first.path).name}"
            rows.append((name, [first.plan_preview.resolve(job), first.side_preview.resolve(job)]))
        else:
            rows.append((f"{deliverable.label}: nothing inside the cut", []))
    images: list[tuple[str, list[Image.Image]]] = []
    for label, paths in rows:
        loaded = []
        for path in paths:
            with Image.open(path) as image:
                thumb = image.convert("RGB")
            span = tile * 2 + _SHEET_GUTTER if len(paths) == 1 else tile
            thumb.thumbnail((span, tile))
            loaded.append(thumb)
        images.append((label, loaded))
    height = (
        sum(
            _SHEET_LINE + max((i.height for i in row), default=0) + _SHEET_GUTTER
            for _, row in images
        )
        + _SHEET_GUTTER
    )
    sheet = Image.new("RGB", (max_side, height), (24, 24, 24))
    draw = ImageDraw.Draw(sheet)
    y = _SHEET_GUTTER
    for label, row in images:
        draw.text((_SHEET_GUTTER, y), label, fill=(235, 235, 235))
        y += _SHEET_LINE
        x = _SHEET_GUTTER
        for image in row:
            sheet.paste(image, (x, y))
            x += image.width + _SHEET_GUTTER
        y += max((i.height for i in row), default=0) + _SHEET_GUTTER
    sheet.thumbnail((max_side, max_side))
    return sheet


# --- pruning superseded cuts ----------------------------------------------------------------

DELIVERABLES_PRUNED = "deliverables.pruned"
# `report.written` (report.py) names the deliverable set the report lists under this key.
REPORT_CITES = "deliverables"


def pruned_deliverables(job: Job) -> dict[int, str]:
    """Each pruned deliverable set's version, and when and why it went."""
    pruned = {}
    for entry in job.ledger.entries():
        if entry.action == DELIVERABLES_PRUNED:
            for version in entry.details["versions"]:
                pruned[version] = f"pruned on {entry.timestamp:%Y-%m-%d} (ledger entry {entry.seq})"
    return pruned


@dataclass(frozen=True)
class DeliverablesPrune:
    versions: tuple[int, ...]
    kept: tuple[int, ...]
    bytes: int


def _folder_bytes(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())


def plan_deliverables_prune(job: Job) -> DeliverablesPrune:
    """Superseded deliverable sets: all but the latest and any a written report cites."""
    recorded = sorted(int(v) for v in DELIVERABLES.recorded(job))
    cited = {
        e.details.get(REPORT_CITES) for e in job.ledger.entries() if e.action == "report.written"
    }
    kept = {recorded[-1], *cited} & set(recorded) if recorded else set()
    gone = pruned_deliverables(job)
    versions = [v for v in recorded if v not in kept and v not in gone]
    size = sum(_folder_bytes(deliverables_dir(job.paths) / str(v)) for v in versions)
    return DeliverablesPrune(tuple(versions), tuple(sorted(kept)), size)


def prune_deliverables(job: Job, *, actor: Actor, reason: str) -> DeliverablesPrune:
    """Delete superseded deliverable sets' files (their records stay): ledgered first, then
    each folder is renamed into `.trash` and deleted from there."""
    with job.locked():
        job.check_current()
        plan = plan_deliverables_prune(job)
        if not plan.versions:
            return plan
        job.log_event(
            actor,
            DELIVERABLES_PRUNED,
            reason,
            {"versions": list(plan.versions), "bytes": plan.bytes},
        )
        trash = job.paths.trash_dir
        trash.mkdir(exist_ok=True)
        for version in plan.versions:
            folder = deliverables_dir(job.paths) / str(version)
            if folder.exists():
                moved = trash / f"deliverables-{version}-{uuid.uuid4().hex}"
                os.rename(folder, moved)
                shutil.rmtree(moved, ignore_errors=True)
    return plan
