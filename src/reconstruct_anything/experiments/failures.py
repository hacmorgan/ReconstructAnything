"""Failure classification for engine runs (spec 4.2, 3.6, test scenario 14).

A failed run is classified from what the engine left behind: the first node in pipeline order
that did not end in SUCCESS, its return code and the tail of its log, plus the tail of the
engine's own log. Rules are tried in order and the first match wins; nothing matches, it is
`other`. Every class carries *suggested* remedies, labelled as such: the server never retries
or changes a configuration on its own.

Two classes do not come from a failed node:

- `out-of-disk` is also what the runner records when free space reaches the floor mid-run and it
  cancels the run itself (`disk_floor_failure`).
- `too-few-cameras` is also given to an SfM node computed in the run that the engine finished
  but that posed fewer than MIN_REGISTERED_CAMERAS cameras (`registration_failure`, from its
  `stats.json`). A low share of views registered is only a warning (`registration_warning`).

The patterns are AliceVision's own messages; `tests/fixtures/failure_logs/` holds the logs they
were taken from, with provenance.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from .experiment import Failure, FailureClass

# A sparse result with fewer posed cameras than this is too thin to densify (two cameras are a
# single stereo pair): a failure, and a dense start over it is refused.
MIN_REGISTERED_CAMERAS = 3
# Under this share of views registered is only a warning on the result: evaluation decides.
MIN_REGISTERED_SHARE = 0.5

SUGGESTION = "Suggested, not applied:"

REMEDIES: Mapping[FailureClass, tuple[str, ...]] = MappingProxyType(
    {
        "out-of-gpu-memory": (
            "Apply the low-vram recipe (smaller depth-map tiles, fewer cameras per tile).",
            "Raise DepthMap.downscale (for example 2 to 4): a quarter of the pixels per depth map.",
            "Lower DepthMap.tiling.tileBufferWidth and DepthMap.tiling.tileBufferHeight "
            "(for example to 512).",
            "Lower DepthMap.maxTCams, the neighbour cameras per depth map.",
            "If it failed in FeatureExtraction, set FeatureExtraction.forceCpuExtraction to true.",
            "Check that no other program is holding GPU memory (nvidia-smi).",
            "With the OpenMVS dense engine: raise DensifyPointCloud.resolution-level, or lower "
            "DensifyPointCloud.max-resolution or number-views.",
        ),
        "sfm-not-converged": (
            "Extract more features: FeatureExtraction.describerPreset 'high', or add 'akaze' to "
            "FeatureExtraction.describerTypes.",
            "Lower StructureFromMotion.minAngleInitialPair, or name a good pair with "
            "StructureFromMotion.initialPairA and initialPairB.",
            "Check the images' focal length: without EXIF the engine guesses one; images from "
            "mixed lenses need separate intrinsics.",
            "Look at the capture: low texture, reflections or too little overlap stop SfM; "
            "reshooting may be the remedy.",
        ),
        "too-few-cameras": (
            "Look at which cameras failed to register: excluding outliers (a lens switch, a "
            "blurred or unrelated frame) may let the rest register.",
            "Extract more features: FeatureExtraction.describerPreset 'high', or add 'akaze' to "
            "FeatureExtraction.describerTypes.",
            "Enable FeatureMatching.guidedMatching for more matches between hard pairs.",
            "If too few images overlap, the capture is the limit: reshoot with more overlap "
            "between neighbouring photos.",
        ),
        "empty-dense-cloud": (
            "Check the sparse result first: few cameras or points make empty depth maps.",
            "Relax depth-map filtering: lower DepthMapFilter.minNumOfConsistentCams and "
            "minNumOfConsistentCamsWithLowSimilarity.",
            "If a bounding box or mask set is used, check it covers the object (disable "
            "Meshing.useBoundingBox or widen Meshing.boundingBox.bboxScale).",
            "Lower DepthMap.downscale only if depth maps were very coarse.",
            "With the OpenMVS dense engine: lower DensifyPointCloud.number-views-fuse, or set "
            "DensifyPointCloud.crop-to-roi to 0 if its estimated region of interest misses the "
            "object.",
        ),
        "out-of-disk": (
            "Free space on the hot root: prune failed and superseded experiments (dry run first).",
            "Archive finished jobs to the archive root.",
            "Run a cheaper stage, or fewer images, so the run's outputs fit above the floor.",
        ),
        "other": (
            "Read the log excerpt: the failing node's own message says what went wrong.",
            "If the cause is unclear, re-run once deliberately (nothing is retried automatically).",
        ),
    }
)


@dataclass(frozen=True)
class NodeFailure:
    """The first node of a run that did not end in SUCCESS, with what it left behind."""

    node: str
    node_type: str
    status: str
    return_code: int | None
    log_tail: str


@dataclass(frozen=True)
class _Rule:
    failure_class: FailureClass
    pattern: re.Pattern[str]
    # Node types the rule applies to; empty means any node (or no node at all).
    node_types: frozenset[str] = frozenset()


def _rule(failure_class: FailureClass, pattern: str, *node_types: str) -> _Rule:
    return _Rule(failure_class, re.compile(pattern, re.IGNORECASE), frozenset(node_types))


_DENSE = (
    "PrepareDenseScene",
    "DepthMap",
    "DepthMapFilter",
    "Meshing",
    "MeshFiltering",
    "OpenMVSExport",
    "DensifyPointCloud",
    "ReconstructMesh",
)

# In order: a disk-full error explains whatever failed after it, and a GPU allocation error
# explains an empty depth map.
RULES: tuple[_Rule, ...] = (
    _rule("out-of-disk", r"No space left on device|ENOSPC|Disk quota exceeded"),
    _rule(
        "out-of-gpu-memory",
        r"Not enough GPU memory|CUDA error.*out of memory|cudaErrorMemoryAllocation"
        r"|out of memory.*\b(cuda|gpu|device)\b|\b(cuda|gpu|device)\b.*out of memory"
        r"|Failed to allocate .*(device|GPU)|Device memory allocation",
    ),
    _rule(
        "empty-dense-cloud",
        r"Depth map fusion gives an empty result|Empty depth map"
        r"|space bounding box is too small|No valid point|No camera to make the reconstruction"
        # OpenMVS (2.4): an empty cloud reaches ReconstructMesh, or fusion keeps nothing.
        r"|empty point.?cloud|no points? (to|in)|completed: 0 points",
        *_DENSE,
    ),
    _rule("too-few-cameras", r"No image pair to match|not enough (images|views|cameras)"),
    _rule(
        "sfm-not-converged",
        r"No valid tracks|No valid initial pair|Failed to find an initial pair"
        r"|initial pair .*fail"
        r"|bundle adjustment.*fail|no view with valid intrinsics",
        "StructureFromMotion",
    ),
)

_MESSAGES: Mapping[FailureClass, str] = MappingProxyType(
    {
        "out-of-gpu-memory": "ran out of GPU memory",
        "sfm-not-converged": "structure from motion did not converge",
        "too-few-cameras": "too few cameras could be matched or registered",
        "empty-dense-cloud": "produced an empty dense reconstruction",
        "out-of-disk": "ran out of disk space",
        "other": "failed",
    }
)


def remedies(failure_class: FailureClass) -> tuple[str, ...]:
    return tuple(f"{SUGGESTION} {r}" for r in REMEDIES[failure_class])


def _matching_line(pattern: re.Pattern[str], text: str) -> str | None:
    for line in text.splitlines():
        if pattern.search(line):
            return line.strip()
    return None


def classify_failure(
    failed: NodeFailure | None,
    *,
    engine_log: str = "",
    engine_returncode: int | None = None,
) -> Failure:
    """Classify a run that did not succeed, from its first non-SUCCESS node and the engine log.

    The node's log is searched first, then the engine's; a rule restricted to node types only
    applies when the failing node is one of them.
    """
    texts = [failed.log_tail] if failed else []
    texts.append(engine_log)
    for rule in RULES:
        if rule.node_types and (failed is None or failed.node_type not in rule.node_types):
            continue
        for text in texts:
            line = _matching_line(rule.pattern, text)
            if line is not None:
                return _failure(rule.failure_class, failed, engine_returncode, line)
    return _failure("other", failed, engine_returncode, None)


def _failure(
    failure_class: FailureClass,
    failed: NodeFailure | None,
    engine_returncode: int | None,
    evidence: str | None,
) -> Failure:
    if failed is not None:
        code = (
            "no return code" if failed.return_code is None else f"return code {failed.return_code}"
        )
        what = f"{failed.node} {_MESSAGES[failure_class]} ({failed.status}, {code})"
    else:
        code = "unknown" if engine_returncode is None else str(engine_returncode)
        what = f"The engine {_MESSAGES[failure_class]} (exit code {code}, no failing node found)"
    message = f"{what}: {evidence}" if evidence else what
    killed = (failed.return_code if failed else None) == -9 or engine_returncode == -9
    if killed:
        message += " (killed by SIGKILL: possibly the kernel OOM killer, out of RAM)"
    return Failure(
        failure_class=failure_class,
        message=message,
        node=failed.node if failed else None,
        remedies=remedies(failure_class),
    )


def disk_floor_failure(free_bytes: int, floor_bytes: int) -> Failure:
    """The failure recorded with a run the runner cancelled at the free-space floor (spec 3.6)."""
    return Failure(
        failure_class="out-of-disk",
        message=(
            f"Free space on the hot root fell to {free_bytes:,} bytes, below the "
            f"{floor_bytes:,}-byte floor, so the run was cancelled"
        ),
        remedies=remedies("out-of-disk"),
    )


def registered_cameras(stats: Mapping[str, Any]) -> tuple[int, int] | None:
    """`(views, poses)` from an SfM `stats.json` (every value a string), or None."""
    sfm = stats.get("sfm", {})
    try:
        views, poses = int(sfm["views"]), int(sfm["poses"])
    except (KeyError, TypeError, ValueError):
        return None
    return (views, poses) if views > 0 else None


def registration_failure(stats: Mapping[str, Any], node: str) -> Failure | None:
    """A failure if a finished SfM registered fewer than MIN_REGISTERED_CAMERAS cameras."""
    counts = registered_cameras(stats)
    if counts is None or counts[1] >= MIN_REGISTERED_CAMERAS:
        return None
    views, poses = counts
    return Failure(
        failure_class="too-few-cameras",
        message=(
            f"{node} registered {poses} of {views} cameras; at least {MIN_REGISTERED_CAMERAS} "
            "are needed to go on"
        ),
        node=node,
        remedies=remedies("too-few-cameras"),
    )


def registration_warning(stats: Mapping[str, Any], node: str) -> str | None:
    """A warning, not a failure, if an SfM posed under MIN_REGISTERED_SHARE of the views.

    Whether the registered part is enough is evaluation's call (the object may be covered).
    """
    counts = registered_cameras(stats)
    if counts is None:
        return None
    views, poses = counts
    if poses / views >= MIN_REGISTERED_SHARE:
        return None
    return f"{node}: only {poses / views:.0%} of views registered ({poses} of {views})"
