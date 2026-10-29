"""Failure classification, against real engine logs (see tests/fixtures/failure_logs/README.md)."""

from pathlib import Path

import pytest

from reconstruct_anything.experiments.failures import (
    REMEDIES,
    SUGGESTION,
    NodeFailure,
    classify_failure,
    disk_floor_failure,
    registration_failure,
    registration_warning,
)
from reconstruct_anything.experiments.node_status import LOG_TAIL_LINES

LOGS = Path(__file__).parents[1] / "fixtures" / "failure_logs"


def _node(name: str, log: str, status: str = "ERROR", code: int | None = 1) -> NodeFailure:
    return NodeFailure(
        node=name, node_type=name.rsplit("_", 1)[0], status=status, return_code=code, log_tail=log
    )


def _tail(name: str, lines: int = 40) -> str:
    return "\n".join((LOGS / name).read_text().splitlines()[-lines:])


@pytest.mark.parametrize(
    ("node", "log", "expected", "evidence"),
    [
        (
            "DepthMap_1",
            "depthmap-out-of-gpu-memory.log",
            "out-of-gpu-memory",
            "Not enough GPU memory to compute a single tile.",
        ),
        (
            "StructureFromMotion_1",
            "sfm-no-valid-tracks.log",
            "sfm-not-converged",
            "No valid tracks",
        ),
        (
            "FeatureMatching_1",
            "featurematching-one-image.log",
            "too-few-cameras",
            "No image pair to match.",
        ),
        (
            "Meshing_1",
            "meshing-empty-bounding-box.log",
            "empty-dense-cloud",
            "No camera to make the reconstruction",
        ),
    ],
)
def test_real_engine_failures_are_classified(node, log, expected, evidence) -> None:
    failure = classify_failure(_node(node, _tail(log)), engine_returncode=255)
    assert failure.failure_class == expected
    assert failure.node == node
    assert evidence in failure.message
    assert "return code 1" in failure.message
    assert failure.remedies and all(r.startswith(SUGGESTION) for r in failure.remedies)


def test_the_engine_log_is_searched_when_the_node_log_says_nothing() -> None:
    engine_log = _tail("depthmap-out-of-gpu-memory.compute.log", LOG_TAIL_LINES)
    failure = classify_failure(_node("DepthMap_1", "[info] starting"), engine_log=engine_log)
    assert failure.failure_class == "out-of-gpu-memory"


@pytest.mark.parametrize(
    ("node", "line", "expected"),
    [
        ("Meshing_1", "[fatal] Depth map fusion gives an empty result.", "empty-dense-cloud"),
        (
            "StructureFromMotion_1",
            "[error] No valid initial pair found automatically.",
            "sfm-not-converged",
        ),
        ("Texturing_1", "write failed: No space left on device", "out-of-disk"),
        ("DepthMap_1", "CUDA error: out of memory", "out-of-gpu-memory"),
        ("FeatureExtraction_1", "[fatal] Segmentation fault", "other"),
        (
            "OpenMVSExport_1",
            "export failed: not enough views: only 1 registered view(s) have undistorted images "
            "in /c; OpenMVS needs at least two",
            "too-few-cameras",
        ),
        (
            "DensifyPointCloud_1",
            "[App     ] Densifying point-cloud completed: 0 points (3m27s938ms)",
            "empty-dense-cloud",
        ),
        ("DensifyPointCloud_1", "CUDA error: out of memory (cudaMalloc)", "out-of-gpu-memory"),
    ],
)
def test_synthetic_lines(node, line, expected) -> None:
    assert classify_failure(_node(node, line)).failure_class == expected


def test_node_restricted_rules_do_not_fire_elsewhere() -> None:
    # "No valid tracks" is an SfM failure only; from another node it is unexplained.
    failure = classify_failure(_node("FeatureMatching_1", "No valid tracks"))
    assert failure.failure_class == "other"


def test_disk_full_explains_a_later_empty_result() -> None:
    log = "No space left on device\nDepth map fusion gives an empty result."
    assert classify_failure(_node("Meshing_1", log)).failure_class == "out-of-disk"


def test_no_failing_node() -> None:
    failure = classify_failure(None, engine_log="Traceback ...", engine_returncode=-9)
    assert failure.failure_class == "other"
    assert failure.node is None
    assert "exit code -9" in failure.message


def test_every_class_has_remedies() -> None:
    assert all(REMEDIES[c] for c in REMEDIES)


def test_disk_floor_failure() -> None:
    failure = disk_floor_failure(5_000, 30_000)
    assert failure.failure_class == "out-of-disk"
    assert "30,000-byte floor" in failure.message


@pytest.mark.parametrize(
    ("views", "poses", "failed"),
    [("6", "6", False), ("6", "3", False), ("10", "3", False), ("6", "2", True), ("x", "1", False)],
)
def test_registration_fails_only_under_three_cameras(views, poses, failed) -> None:
    stats = {"sfm": {"views": views, "poses": poses}}
    failure = registration_failure(stats, "StructureFromMotion_1")
    assert (failure is not None) == failed
    if failure:
        assert failure.failure_class == "too-few-cameras"
        assert f"{poses} of {views}" in failure.message


@pytest.mark.parametrize(
    ("views", "poses", "warned"), [("6", "3", False), ("10", "4", True), ("10", "1", True)]
)
def test_a_low_registered_share_is_only_a_warning(views, poses, warned) -> None:
    warning = registration_warning({"sfm": {"views": views, "poses": poses}}, "SfM_1")
    assert (warning is not None) == warned


def test_a_sigkilled_node_hints_at_the_oom_killer() -> None:
    failure = classify_failure(_node("Meshing_1", "[info] meshing", code=-9))
    assert failure.failure_class == "other"
    assert "OOM killer" in failure.message
