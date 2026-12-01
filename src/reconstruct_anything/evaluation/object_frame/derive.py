"""Deriving and adjusting the Object Frame's geometry (spec 3.5.1); pure, no Job, no GPU.

Derived in 3D, deterministically (seeded), with no per-image segmentation. SfM units are
arbitrary, so every threshold is a share of the camera ring radius.

1. **Centre**: the least-squares point nearest every camera's optical axis, refitted without
   the axes that miss it by far (a camera aimed elsewhere). The median camera distance from it
   is the ring radius.
2. **Floor**: the dominant plane near the centre, by RANSAC over local triples, among planes the
   cameras are above, the centre is above, and not much of the scene is below (which rules out
   a table top or a key bed). Refitted to its inliers; its normal points towards the cameras.
   The floor band (points that are floor) is as thick as the floor's noise reaches below the
   plane, tails and all, since nothing real is below it; a band of 3σ leaves a carpet of floor
   noise that links everything standing on it into one cluster. Points stacked below the floor
   (a reflection of the legs) are structure, not noise, and do not thicken it.
3. **Clusters**: points above the floor band, inside the camera ring and below a generous
   ceiling, linked through a voxel grid. The object is the cluster most cameras' optical axes
   pass nearest: what the photos centre on. Clusters under the object's footprint and no
   higher than its bottom (legs and a stand the sparse cloud broke into pieces) are supports
   and join it, lowering its bottom only: its other faces come from its own points. Other
   sizeable clusters are neighbours, reported with their distance from the box, for the agent
   to take in (a second instrument) or leave out; one inside the box is under the object's
   overhang. A cluster too small to be sizeable (`aim_points` points or more), mostly in the
   object's footprint and within one link of its box, is a loose part: a fragment of the object
   (a shiny part's top). It joins the object's own points, so it can move any face.
4. **Near-floor parts** (casters, feet): points just below the band, inside the footprint, are
   re-admitted when they link to the object; like supports, they only lower its bottom.
5. **Box**: up is the floor normal; yaw from the footprint's minimum-area rectangle, `x` along
   its short side (out of the front, towards the cameras). It spans the object's points (less
   a few outermost ones), padded. When the object's lowest points are near the floor the box
   reaches it; when not (no sparse points on the legs), it stops short and says so.

The RANSAC samples by index, so the same points in another order can give a different, equally
supported plane; the inlier refit makes such planes agree closely, but not bit for bit.
"""

import math
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from ...render.cameras import as_mat3, as_vec3
from ..views import OrientedBox
from .model import (
    FACES,
    NEIGHBOUR_SAMPLE,
    Adjustment,
    CameraRays,
    Cluster,
    Convergence,
    Face,
    FaceAdjustment,
    FloorPlane,
    FrameGeometry,
    FrameParams,
    IncludeNeighbour,
    Neighbour,
    ObjectFrameError,
)

# --- centre ---------------------------------------------------------------------------------


def converge(rays: CameraRays, *, outlier_factor: float = 3.0) -> Convergence:
    """The point nearest all optical axes, refitted without axes that miss it by far."""
    centres = np.array(rays.centres, dtype=np.float64).reshape(-1, 3)
    forwards = np.array(rays.forwards, dtype=np.float64).reshape(-1, 3)
    if len(centres) < 2:
        raise ObjectFrameError("an Object Frame needs at least two solved cameras")
    forwards /= np.linalg.norm(forwards, axis=1, keepdims=True)
    use = np.ones(len(centres), dtype=bool)
    for _ in range(3):
        point = _nearest_point(centres[use], forwards[use])
        misses = _misses(point, centres, forwards)
        limit = outlier_factor * max(float(np.median(misses[use])), 1e-12)
        keep = misses <= limit
        if keep.sum() < 2 or np.array_equal(keep, use):
            break
        use = keep
    point = _nearest_point(centres[use], forwards[use])
    ahead = float(np.median(((point - centres[use]) * forwards[use]).sum(axis=1)))
    if ahead <= 0:
        raise ObjectFrameError("the cameras' axes meet behind them: not an object-centric capture")
    return Convergence(
        centre=as_vec3(point),
        ring_radius=float(np.median(np.linalg.norm(centres - point, axis=1))),
        rays_used=int(use.sum()),
        rays_total=len(centres),
        median_miss=float(np.median(_misses(point, centres[use], forwards[use]))),
    )


def _nearest_point(centres: np.ndarray, forwards: np.ndarray) -> np.ndarray:
    projectors = np.eye(3) - forwards[:, :, None] * forwards[:, None, :]
    a = projectors.sum(axis=0)
    b = (projectors @ centres[:, :, None]).sum(axis=0)[:, 0]
    if np.linalg.eigvalsh(a)[0] < 1e-6 * len(centres):
        raise ObjectFrameError("the cameras' axes are parallel: they converge on no point")
    return np.linalg.solve(a, b)


def _misses(point: np.ndarray, centres: np.ndarray, forwards: np.ndarray) -> np.ndarray:
    offset = point - centres
    along = (offset * forwards).sum(axis=1)
    return np.linalg.norm(offset - along[:, None] * forwards, axis=1)


def _ring_axis(rays: CameraRays) -> np.ndarray | None:
    """The camera ring's axis, unsigned; None when the cameras form no ring."""
    centres = np.array(rays.centres, dtype=np.float64).reshape(-1, 3)
    if len(centres) < 3:
        return None
    _, singular, vt = np.linalg.svd(centres - centres.mean(axis=0))
    if singular[1] < 0.2 * singular[0] or singular[2] >= singular[1]:
        return None
    return vt[2]


# --- floor ----------------------------------------------------------------------------------


def fit_floor(
    points: np.ndarray, rays: CameraRays, convergence: Convergence, params: FrameParams
) -> FloorPlane:
    """The floor plane by seeded RANSAC; see the module docstring for which planes qualify."""
    centre = np.array(convergence.centre)
    radius = convergence.ring_radius
    region = points[np.linalg.norm(points - centre, axis=1) <= params.floor_region * radius]
    if len(region) < 3:
        raise ObjectFrameError("too few points near where the cameras converge to fit a floor")
    threshold = params.floor_threshold * radius
    cams = np.array(rays.centres, dtype=np.float64).reshape(-1, 3)
    prior = _ring_axis(rays)

    rng = np.random.default_rng(params.seed)
    p0, p1, p2 = _local_triples(region, params.ransac_cell * radius, params.ransac_iterations, rng)
    normals = np.cross(p1 - p0, p2 - p0)
    lengths = np.linalg.norm(normals, axis=1)
    usable = lengths > 1e-12
    normals[usable] /= lengths[usable, None]
    offsets = (normals * p0).sum(axis=1)
    # Normals towards the cameras.
    sign = np.sign(np.median(cams @ normals.T - offsets, axis=0))
    sign[sign == 0] = 1
    normals *= sign[:, None]
    offsets *= sign

    scores = np.full(len(normals), -1, dtype=np.int64)
    for start in range(0, len(normals), 64):
        chunk = slice(start, start + 64)
        heights = region @ normals[chunk].T - offsets[chunk]
        inliers = (np.abs(heights) <= threshold).sum(axis=0)
        below = (heights < -params.below_margin * threshold).sum(axis=0)
        cam_heights = cams @ normals[chunk].T - offsets[chunk]
        centre_height = centre @ normals[chunk].T - offsets[chunk]
        ok = (
            usable[chunk]
            & ((cam_heights > threshold).mean(axis=0) >= 0.8)
            & (centre_height > threshold)
            & (below <= params.max_below_share * inliers)
        )
        if prior is not None:
            # Unsigned: the normals already point at the cameras, and the rig may look level
            # or up as well as down.
            lean = np.abs(normals[chunk] @ prior)
            ok &= lean >= math.cos(math.radians(params.max_floor_tilt_deg))
        scores[chunk] = np.where(ok, inliers, -1)
    best = int(np.argmax(scores))
    if scores[best] < 3:
        raise ObjectFrameError(
            "no floor plane found: no plane near the centre has the cameras and the centre "
            "above it and little of the scene below it"
        )

    normal, offset = normals[best], offsets[best]
    for _ in range(3):
        inlier_points = region[np.abs(region @ normal - offset) <= threshold]
        if len(inlier_points) < 3:
            raise ObjectFrameError("the floor plane lost its inliers when refitted")
        mean = inlier_points.mean(axis=0)
        _, _, vt = np.linalg.svd(inlier_points - mean, full_matrices=False)
        refined = vt[2] if vt[2] @ normal > 0 else -vt[2]
        normal, offset = refined, float(refined @ mean)
    residuals = region @ normal - offset
    inside = np.abs(residuals) <= threshold
    noise = float(1.4826 * np.median(np.abs(residuals[inside] - np.median(residuals[inside]))))
    depths = _noise_depths(region, residuals, normal, noise, params, radius)
    tail = int(params.floor_tail_share * inside.sum())
    mirrored = float(np.sort(depths)[::-1][tail]) if tail < len(depths) else 0.0
    band = float(np.clip(max(3 * noise, mirrored), 0.2 * threshold, params.max_floor_band * radius))
    foot = centre - (centre @ normal - offset) * normal
    return FloorPlane(
        normal=as_vec3(normal),
        point=as_vec3(foot),
        inliers=int(inside.sum()),
        band=band,
        noise=noise,
    )


def _noise_depths(
    region: np.ndarray,
    residuals: np.ndarray,
    normal: np.ndarray,
    noise: float,
    params: FrameParams,
    radius: float,
) -> np.ndarray:
    """Depths below the floor of the points that are floor noise, not structure.

    Noise scatters thinly over the whole floor; a reflection of the legs in a shiny floor (or
    anything else below it) stacks its points over a few spots. Deep points sharing a grid cell
    of the link size with others are structure and do not count.
    """
    cap = params.max_floor_band * radius
    below = (residuals < 0) & (residuals >= -cap)
    deep = below & (residuals < -3 * noise)
    if deep.any():
        seed = np.eye(3)[int(np.argmin(np.abs(normal)))]
        u = np.cross(normal, seed)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        flat = np.stack([region[deep] @ u, region[deep] @ v], axis=1)
        keys = np.floor(flat / (params.link * radius)).astype(np.int64)
        _, cells, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        structure = np.zeros(len(region), dtype=bool)
        structure[np.flatnonzero(deep)] = counts[cells.reshape(-1)] >= params.reflection_points
        below &= ~structure
    return -residuals[below]


def _local_triples(
    points: np.ndarray, cell: float, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`count` triples: a random first point, the other two from its grid cell."""
    keys = np.floor(points / cell).astype(np.int64)
    _, cells = np.unique(keys, axis=0, return_inverse=True)
    cells = cells.reshape(-1)
    order = np.argsort(cells, kind="stable")
    starts = np.searchsorted(cells[order], cells, side="left")
    sizes = np.searchsorted(cells[order], cells, side="right") - starts
    first = rng.integers(0, len(points), size=count)
    picks = [first]
    for _ in range(2):
        offset = np.floor(rng.random(count) * sizes[first]).astype(np.int64)
        picks.append(order[starts[first] + offset])
    return points[picks[0]], points[picks[1]], points[picks[2]]


# --- clusters -------------------------------------------------------------------------------

# Half of the 26-neighbourhood: each voxel pair is linked once.
_NEIGHBOUR_OFFSETS = np.array(
    [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if (dx, dy, dz) > (0, 0, 0)
    ],
    dtype=np.int64,
)


def voxel_components(points: np.ndarray, size: float) -> np.ndarray:
    """A component label per point: points in touching voxels (26-neighbourhood) connect.

    Labels are 0, 1, ... in decreasing component size (ties by first point).
    """
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(points / size).astype(np.int64)
    voxels, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    low = voxels.min(axis=0) - 1
    span = voxels.max(axis=0) - low + 2

    def code(k: np.ndarray) -> np.ndarray:
        k = k - low
        return (k[:, 0] * span[1] + k[:, 1]) * span[2] + k[:, 2]

    codes = code(voxels)
    order = np.argsort(codes)
    sorted_codes = codes[order]
    left, right = [], []
    for offset in _NEIGHBOUR_OFFSETS:
        wanted = code(voxels + offset)
        at = np.minimum(np.searchsorted(sorted_codes, wanted), len(sorted_codes) - 1)
        hit = sorted_codes[at] == wanted
        left.append(np.flatnonzero(hit))
        right.append(order[at[hit]])
    a, b = np.concatenate(left), np.concatenate(right)

    # Label propagation with pointer jumping: every voxel ends on its component's lowest index.
    labels = np.arange(len(voxels))
    while True:
        updated = labels.copy()
        np.minimum.at(updated, a, labels[b])
        np.minimum.at(updated, b, labels[a])
        updated = updated[updated]
        if np.array_equal(updated, labels):
            break
        labels = updated
    point_labels = labels[inverse]
    roots, first, counts = np.unique(point_labels, return_index=True, return_counts=True)
    rank = np.lexsort((first, -counts))
    relabel = np.empty(len(roots), dtype=np.int64)
    relabel[rank] = np.arange(len(roots))
    return relabel[np.searchsorted(roots, point_labels)]


def _trimmed_bounds(local: np.ndarray, trim: int) -> tuple[np.ndarray, np.ndarray]:
    k = min(trim, (len(local) - 1) // 2)
    ordered = np.sort(local, axis=0)
    return ordered[k], ordered[len(local) - 1 - k]


def _cluster(points: np.ndarray, axes: np.ndarray, trim: int) -> Cluster:
    low, high = _trimmed_bounds(points @ axes.T, trim)
    return Cluster(
        points=len(points),
        centre=as_vec3(points.mean(axis=0)),
        low=as_vec3(low),
        high=as_vec3(high),
    )


def _neighbour(cluster: Cluster, cid: int, points: np.ndarray) -> Neighbour:
    count = min(NEIGHBOUR_SAMPLE, len(points))
    pick = np.unique(np.linspace(0, len(points) - 1, count).astype(int))
    return Neighbour(
        **cluster.model_dump(),
        id=cid,
        sample=tuple(as_vec3(p) for p in points[pick]),
        gap=0.0,
        inside_share=0.0,
        side="front",
    )


def _place(
    n: Neighbour,
    centre: np.ndarray,
    axes: np.ndarray,
    half: tuple[float, float, float],
    points: np.ndarray | None = None,
) -> Neighbour:
    """`n` with its gap, overlap and side measured against the box: from all its points when
    given (at derivation), else from its sample (after an adjustment)."""
    local = ((np.array(n.sample) if points is None else points) - centre) @ axes.T
    outside = np.maximum(np.abs(local) - np.array(half), 0.0)
    distances = np.linalg.norm(outside, axis=1)
    box_centre = axes @ centre
    mid = ((np.array(n.low) + np.array(n.high)) / 2 - box_centre) / np.array(half)
    axis = int(np.argmax(np.abs(mid)))
    sign = 1 if mid[axis] > 0 else -1
    side = next(f for f, (ax, s) in FACES.items() if ax == axis and s == sign)
    return n.model_copy(
        update={
            "gap": float(distances.min()),
            "inside_share": float((distances == 0).mean()),
            "side": side,
        }
    )


# --- derivation -----------------------------------------------------------------------------


def derive_object_frame(
    points: np.ndarray,
    rays: CameraRays,
    params: FrameParams | None = None,
    *,
    previous: OrientedBox | None = None,
) -> FrameGeometry:
    """Derive the frame from sparse points (N, 3) and the solved cameras, all in the SfM frame.

    `previous`, the Job's accepted frame when re-deriving, keeps the front where it was and
    lends its yaw to a footprint too square to have its own.
    """
    params = params or FrameParams()
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    convergence = converge(rays, outlier_factor=params.ray_outlier_factor)
    floor = fit_floor(points, rays, convergence, params)
    radius = convergence.ring_radius
    up = np.array(floor.normal)
    centre = np.array(convergence.centre)
    link = params.link * radius

    heights = floor.heights(points)
    flat = points - centre - np.outer((points - centre) @ up, up)
    horizontal = np.linalg.norm(flat, axis=1)
    # Generous: an object taller than the cameras must not lose its top.
    ceiling = float(floor.heights(np.array(rays.centres)).max()) + params.ceiling * radius
    in_ring = (horizontal <= params.cluster_radius * radius) & (heights <= ceiling)
    candidates = np.flatnonzero(in_ring & (heights > floor.band))
    labels = voxel_components(points[candidates], link)
    counts = np.bincount(labels, minlength=labels.max(initial=-1) + 1)
    sizeable = counts >= params.min_cluster_points
    votes = _aim_votes(points[candidates], labels, sizeable, rays, params)
    if not votes.any():
        raise ObjectFrameError(
            "no cluster of points above the floor near the cameras' optical axes; the sparse "
            "reconstruction may not cover the object"
        )
    # Most votes; a tie goes to the larger cluster.
    object_label = int(np.lexsort((-np.arange(len(votes)), votes))[-1])
    members = candidates[labels == object_label]

    axes = _floor_axes(points[members], up, rays, centre, radius, params, previous)
    support_labels = _supports(
        points[candidates], labels, sizeable, object_label, axes, link, params
    )
    supports = tuple(
        _cluster(points[candidates[labels == s]], axes, params.trim_points) for s in support_labels
    )
    joined = np.isin(labels, [object_label, *support_labels])
    members = _with_near_floor_parts(
        points, heights, in_ring, candidates[joined], axes, floor, params, link
    )

    own_idx = candidates[labels == object_label]
    provisional = _fit_box(points, own_idx, members, axes, floor, params)
    local = points @ axes.T
    loose_labels = _loose_parts(
        local[candidates],
        labels,
        counts,
        [object_label, *support_labels],
        _trimmed_bounds(local[own_idx], params.trim_points),
        link,
        params,
        provisional,
    )
    loose_parts = tuple(
        _cluster(points[candidates[labels == s]], axes, params.trim_points) for s in loose_labels
    )
    box = provisional
    loose_faces: tuple[Face, ...] = ()
    if loose_labels:
        loose_idx = candidates[np.isin(labels, loose_labels)]
        members = np.union1d(members, loose_idx)
        box = _fit_box(points, np.union1d(own_idx, loose_idx), members, axes, floor, params)
        loose_faces = tuple(
            face
            for face, (axis, side) in FACES.items()
            if (
                box.high[axis] > provisional.high[axis] + 1e-9
                if side > 0
                else box.low[axis] < provisional.low[axis] - 1e-9
            )
        )
    obj, low, high = box.obj, box.low, box.high
    points_gap, reaches = box.points_gap, box.reaches
    half = as_vec3((high - low) / 2)
    box_centre = ((low + high) / 2) @ axes

    reach = np.sort(horizontal[members])[max(0, len(members) - 1 - params.trim_points)]
    fills_ring = bool(reach >= params.fills_ring_share * params.cluster_radius * radius)

    neighbours = []
    for label in range(len(counts)):
        if (
            label == object_label
            or label in support_labels
            or label in loose_labels
            or not sizeable[label]
        ):
            continue
        member_points = points[candidates[labels == label]]
        cluster = _cluster(member_points, axes, params.trim_points)
        neighbour = _neighbour(cluster, len(neighbours) + 1, member_points)
        neighbours.append(_place(neighbour, box_centre, axes, half, member_points))
        if len(neighbours) == params.max_neighbours:
            break
    return FrameGeometry(
        centre=as_vec3(box_centre),
        axes=as_mat3(axes),
        half_extents=half,
        convergence=convergence,
        floor=floor,
        object=obj,
        supports=supports,
        loose_parts=loose_parts,
        loose_faces=loose_faces,
        neighbours=tuple(neighbours),
        points_floor_gap=points_gap,
        points_reach_floor=bool(reaches),
        fills_ring=fills_ring,
        params=params,
    )


class _Box(NamedTuple):
    obj: Cluster
    low: np.ndarray
    high: np.ndarray
    points_gap: float
    reaches: bool


def _fit_box(
    points: np.ndarray,
    own: np.ndarray,
    members: np.ndarray,
    axes: np.ndarray,
    floor: FloorPlane,
    params: FrameParams,
) -> _Box:
    """The padded box, in the frame's axes, from the object's own points `own` (indices).

    Supports and near-floor parts (the rest of `members`) may only lower the bottom: a shelf
    sticking out of the legs must not move the object's faces.
    """
    mine = _cluster(points[own], axes, params.trim_points)
    everything = _cluster(points[members], axes, params.trim_points)
    low, high = np.array(mine.low), np.array(mine.high)
    low[2] = min(low[2], everything.low[2])
    obj = Cluster(
        points=everything.points, centre=everything.centre, low=as_vec3(low), high=as_vec3(high)
    )
    points_gap = max(0.0, float(low[2] - floor.level))
    height = high[2] - min(low[2], floor.level)
    reaches = points_gap <= max(2 * floor.band, params.reach_share * height)
    pad = params.padding * (high - low)
    low, high = low - pad, high + pad
    low[2] = floor.level - floor.band if reaches else low[2]
    return _Box(obj, low, high, points_gap, bool(reaches))


def _aim_votes(
    points: np.ndarray,
    labels: np.ndarray,
    sizeable: np.ndarray,
    rays: CameraRays,
    params: FrameParams,
) -> np.ndarray:
    """Per cluster label, the cameras whose optical axis passes nearer it than any other.

    Nearness is the angle off the axis within which the cluster has `aim_points` points, so a
    stray point does not count, and a textured cluster's many points do not outvote a shiny
    one that the photos centre on (aluminium keys give few sparse points). The convergence
    point alone is not enough either: it can sit between two objects, or under a key bed.
    """
    votes = np.zeros(len(sizeable), dtype=np.int64)
    use = sizeable[labels]
    points, labels = points[use], labels[use]
    if not len(points):
        return votes
    k = params.aim_points
    every = np.arange(len(sizeable))
    for centre, forward in zip(rays.centres, rays.forwards, strict=True):
        offset = points - np.array(centre)
        depth = offset @ np.array(forward)
        miss = np.linalg.norm(offset - np.outer(depth, forward), axis=1)
        angle = np.arctan2(miss, depth)
        order = np.lexsort((angle, labels))
        ranked_labels, ranked = labels[order], angle[order]
        starts = np.searchsorted(ranked_labels, every)
        ends = np.searchsorted(ranked_labels, every, side="right")
        nearness = np.full(len(sizeable), np.inf)
        enough = ends - starts >= k
        nearness[enough] = ranked[starts[enough] + k - 1]
        if np.isfinite(nearness).any():
            votes[int(np.argmin(nearness))] += 1
    return votes


def _supports(
    points: np.ndarray,
    labels: np.ndarray,
    sizeable: np.ndarray,
    object_label: int,
    axes: np.ndarray,
    link: float,
    params: FrameParams,
) -> list[int]:
    """Labels of the sizeable clusters standing under the object: mostly inside its footprint
    and topping out below its mass (legs or a stand broken into pieces, a shelf between legs)."""
    local = points @ axes.T
    own = local[labels == object_label]
    low, high = _trimmed_bounds(own, params.trim_points)
    # The bottom of the object's mass, not of its lowest points: legs that reach the floor
    # would otherwise leave no room for a shelf or stand between them.
    mass_bottom = float(np.quantile(own[:, 2], params.support_below))
    supports = []
    for label in np.flatnonzero(sizeable):
        if label == object_label:
            continue
        mine = local[labels == label]
        under = np.all((mine[:, :2] >= low[:2] - link) & (mine[:, :2] <= high[:2] + link), axis=1)
        _, top = _trimmed_bounds(mine, params.trim_points)
        if under.mean() >= params.support_share and top[2] <= mass_bottom + link:
            supports.append(int(label))
    return supports


def _loose_parts(
    local: np.ndarray,
    labels: np.ndarray,
    counts: np.ndarray,
    taken: list[int],
    footprint: tuple[np.ndarray, np.ndarray],
    link: float,
    params: FrameParams,
    box: _Box,
) -> list[int]:
    """Labels of the small clusters that belong to the object: too small to be sizeable, with
    at least `aim_points` points, mostly in its footprint (grown by one link), and within one
    link of its box. A shiny part may survive in the sparse cloud only as such fragments.

    `local` holds the clustered points in the frame's axes; `footprint` is the object's trimmed
    bounds in them.
    """
    low, high = footprint
    loose = []
    for label in np.flatnonzero(
        (counts < params.min_cluster_points) & (counts >= params.aim_points)
    ):
        if label in taken:
            continue
        mine = local[labels == label]
        inside = np.all((mine[:, :2] >= low[:2] - link) & (mine[:, :2] <= high[:2] + link), axis=1)
        outside = np.maximum(np.maximum(box.low - mine, mine - box.high), 0.0)
        near = float(np.linalg.norm(outside, axis=1).min()) <= link
        if inside.mean() >= params.support_share and near:
            loose.append(int(label))
    return loose


def _floor_axes(
    points: np.ndarray,
    up: np.ndarray,
    rays: CameraRays,
    centre: np.ndarray,
    radius: float,
    params: FrameParams,
    previous: OrientedBox | None,
) -> np.ndarray:
    """x the footprint's short side, out of the front; z up; y = z × x.

    The front is kept from `previous` when it is near either way; otherwise it faces where the
    cameras stood on average, or for a full ring the camera with the lowest view id.
    """
    seed = np.eye(3)[int(np.argmin(np.abs(up)))]
    u = np.cross(up, seed)
    u /= np.linalg.norm(u)
    v = np.cross(up, u)
    flat = np.stack([points @ u, points @ v], axis=1)
    short, aspect = _min_area_rectangle(flat)
    x = short[0] * u + short[1] * v

    previous_x = None
    if previous is not None:
        px = np.array(previous.axes[0], dtype=np.float64)
        px -= (px @ up) * up
        if np.linalg.norm(px) > 1e-6:
            previous_x = px / np.linalg.norm(px)
    if previous_x is not None and aspect < params.min_yaw_aspect:
        x = previous_x
    if previous_x is not None and abs(x @ previous_x) >= 0.5:
        towards = previous_x
    else:
        cams = np.array(rays.centres, dtype=np.float64).reshape(-1, 3)
        towards = cams.mean(axis=0) - centre
        towards -= (towards @ up) * up
        if np.linalg.norm(towards) <= 0.25 * radius:
            first = min(range(len(rays.names)), key=lambda i: _view_order(rays.names[i]))
            towards = cams[first] - centre
    if towards @ x < 0:
        x = -x
    return np.stack([x, np.cross(up, x), up])


def _min_area_rectangle(flat: np.ndarray) -> tuple[np.ndarray, float]:
    """The unit direction of the smallest enclosing rectangle's short side, and long / short.

    The rectangle has a side along a hull edge, so only hull-edge angles are tried.
    """
    # The outermost 1% (by distance from the median) do not shape the rectangle: one stray
    # point on the hull can turn it.
    spread = np.linalg.norm(flat - np.median(flat, axis=0), axis=1)
    if len(flat) >= 100:
        flat = flat[spread <= np.percentile(spread, 99)]
    hull = _convex_hull(flat)
    if len(hull) < 3:
        return np.array([1.0, 0.0]), 1.0
    edges = np.roll(hull, -1, axis=0) - hull
    angles = np.unique(np.mod(np.arctan2(edges[:, 1], edges[:, 0]), np.pi / 2))
    directions = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    normals = np.stack([-directions[:, 1], directions[:, 0]], axis=1)
    along = hull @ directions.T
    across = hull @ normals.T
    a = along.max(axis=0) - along.min(axis=0)
    b = across.max(axis=0) - across.min(axis=0)
    best = int(np.argmin(a * b))
    if a[best] <= b[best]:
        short, sides = directions[best], (a[best], b[best])
    else:
        short, sides = normals[best], (b[best], a[best])
    return short, float(sides[1] / max(sides[0], 1e-12))


def _convex_hull(flat: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain, counter-clockwise, without repeated end points."""
    pts = np.unique(flat, axis=0)
    if len(pts) < 3:
        return pts

    def half(sequence: np.ndarray) -> list[np.ndarray]:
        chain: list[np.ndarray] = []
        for p in sequence:
            while len(chain) >= 2:
                o, a = chain[-2], chain[-1]
                if (a[0] - o[0]) * (p[1] - o[1]) - (a[1] - o[1]) * (p[0] - o[0]) > 0:
                    break
                chain.pop()
            chain.append(p)
        return chain

    lower, upper = half(pts), half(pts[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _view_order(name: str) -> tuple[int, int | str]:
    return (0, int(name)) if name.isdecimal() else (1, name)


def _with_near_floor_parts(
    points: np.ndarray,
    heights: np.ndarray,
    in_ring: np.ndarray,
    members: np.ndarray,
    axes: np.ndarray,
    floor: FloorPlane,
    params: FrameParams,
    link: float,
) -> np.ndarray:
    """The object's points plus near-floor ones in its footprint that link to them."""
    local = points @ axes.T
    low, high = _trimmed_bounds(local[members], params.trim_points)
    in_footprint = np.all(
        (local[:, :2] >= low[:2] - link) & (local[:, :2] <= high[:2] + link), axis=1
    )
    near = in_ring & in_footprint & (heights > params.near_floor_share * floor.band)
    near &= heights <= floor.band
    extra = np.flatnonzero(near)
    if not len(extra):
        return members
    pool = np.concatenate([members, extra])
    labels = voxel_components(points[pool], link)
    keep = np.isin(labels, np.unique(labels[: len(members)]))
    return np.unique(pool[keep])


# --- adjustments ----------------------------------------------------------------------------


def adjust_geometry(frame: FrameGeometry, adjustments: Sequence[Adjustment]) -> FrameGeometry:
    """The frame with each adjustment applied in turn. Axes never change, so neither does the
    views' orientation nor the reported clusters' bounds."""
    if not adjustments:
        raise ValueError("no adjustments given")
    axes = np.array(frame.axes)
    centre = axes @ np.array(frame.centre)
    low = centre - frame.half_extents
    high = centre + frame.half_extents
    by_id = {n.id: n for n in frame.neighbours}
    bottom_fixed = frame.bottom_fixed
    for adjustment in adjustments:
        if isinstance(adjustment, FaceAdjustment):
            bottom_fixed |= adjustment.face == "bottom"
            axis, side = FACES[adjustment.face]
            move = adjustment.fraction * (high[axis] - low[axis])
            if side > 0:
                high[axis] += move
            else:
                low[axis] -= move
        elif isinstance(adjustment, IncludeNeighbour):
            if adjustment.neighbour not in by_id:
                known = sorted(by_id) or "none"
                raise ValueError(f"no neighbour #{adjustment.neighbour}; neighbours: {known}")
            n = by_id[adjustment.neighbour]
            pad = frame.params.padding * (np.array(n.high) - np.array(n.low))
            low = np.minimum(low, np.array(n.low) - pad)
            high = np.maximum(high, np.array(n.high) + pad)
        else:
            low[2] = frame.floor.level - frame.floor.band
        if np.any(high - low <= 0):
            raise ValueError(f"adjustment {adjustment.model_dump()} would leave the box empty")
    half = as_vec3((high - low) / 2)
    box_centre = ((low + high) / 2) @ axes
    neighbours = tuple(
        _place(n, box_centre, axes, half) for n in frame.neighbours if not _taken_in(n, low, high)
    )
    return FrameGeometry(
        **frame.model_dump(
            include=set(FrameGeometry.model_fields)
            - {"centre", "half_extents", "neighbours", "bottom_fixed"}
        ),
        centre=as_vec3(box_centre),
        half_extents=half,
        neighbours=neighbours,
        bottom_fixed=bottom_fixed,
    )


def _taken_in(n: Neighbour, low: np.ndarray, high: np.ndarray) -> bool:
    return bool(np.all(np.array(n.low) >= low) and np.all(np.array(n.high) <= high))
