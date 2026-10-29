"""Task 32 on enzo: the OpenMVS dense engine on Meshroom's sample dataset, through the domain layer.

The first test needs no GPU (the CPU build; S1 extracts features on the CPU): S1, then OpenMVS
to S4 with the pinned Docker image, checking that its outputs are cached by fingerprint and
listed for pruning, read in the SfM frame by metrics, with an opaque material; that the cost
model learns each tool; that a child reuses cached folders; and that cancelling stops the
container. The second needs Meshroom's GPU depth maps (skipped when the desktop holds the GPU):
a Meshroom S2 preview, S3 on each engine from it, the fused cloud and the engine comparison.
Run with `RA_ENGINE_TESTS=1 uv run pytest tests/integration/test_openmvs_sample.py -s`.
"""

import subprocess
import time
from pathlib import Path

import numpy as np
import pytest

from reconstruct_anything.alicevision import read_ply_points, read_sfm_json
from reconstruct_anything.engine.openmvs.catalogue import load_openmvs_catalogue
from reconstruct_anything.engine.openmvs.runner import (
    OpenMVSImageError,
    check_image,
    listed_containers,
)
from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.evaluation.dense_cloud import fuse_run, fused_artefact
from reconstruct_anything.evaluation.engine_comparison import record_engine_comparison
from reconstruct_anything.evaluation.metrics import run_metrics
from reconstruct_anything.evaluation.outputs import locate_outputs, read_run_mesh, run_folders
from reconstruct_anything.experiments import (
    Evaluation,
    ExperimentState,
    Hypothesis,
    get_experiment,
    record_evaluation,
)
from reconstruct_anything.experiments.meshroom_runner import nvidia_smi_memory
from reconstruct_anything.experiments.rules import StartRefusedError
from reconstruct_anything.experiments.service import ExperimentService
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.storage.references import run_plan_folders

MINI6 = Path("/home/hamish/datasets/dataset_monstree/mini6")
GB = 10**9
GIB = 2**30
OPENMVS_S3 = ("OpenMVSExport_1", "DensifyPointCloud_1", "ReconstructMesh_1", "RefineMesh_1")
# Quarter-size images keep the sample's OpenMVS chain to a few minutes on the CPU.
QUICK = (
    Override(path="DensifyPointCloud.resolution-level", value=2, reason="quick test"),
    Override(path="RefineMesh.resolution-level", value=2, reason="quick test"),
)


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    if not MINI6.is_dir():
        pytest.skip(f"the sample dataset is not at {MINI6}")
    data = tmp_path / "mini6"
    data.mkdir()
    for image in sorted(MINI6.glob("*.JPG")):
        (data / image.name).write_bytes(image.read_bytes())
    return data


def _hypothesis(change: str) -> Hypothesis:
    return Hypothesis(change=change, expectation="a trunk mesh")


class Session:
    """A job over the sample on the local engines, and a table of what each run took."""

    def __init__(self, sample: Path, tmp_path: Path) -> None:
        catalogue = load_openmvs_catalogue()
        try:
            check_image(catalogue, catalogue.build.image)
        except OpenMVSImageError as err:
            pytest.skip(str(err))
        policy = StoragePolicy(
            hot_root=tmp_path / "hot",
            archive_root=tmp_path / "archive" / "ra",
            archive_mount=tmp_path / "archive",
            free_space_floor=1 * GB,
        )
        self.service = ExperimentService.local(
            policy, jobs_root=tmp_path / "jobs", poll_seconds=0.5
        )
        self.job = self.service.create_job(sample, prompt="Reconstruct the trunk", name="mini6")
        self.service.prepare_capture(self.job)
        self.rows: list[str] = []

    def run(self, proposal, label: str, **start):
        try:
            started = self.service.start(self.job, proposal.record.id, reason=label, **start)
        except StartRefusedError as err:
            if {r.rule for r in err.check.refusals} == {"admission"}:
                pytest.skip(f"the desktop holds the GPU: {err}")
            raise
        progress = self.service.wait(self.job, proposal.record.id, timeout=1800)
        assert progress.state == ExperimentState.SUCCEEDED, progress
        result = progress.result
        bound = started.estimate.estimate.time_seconds
        self.rows.append(
            f"{label:<14} {result.wall_clock.total_seconds():7.1f} s  est "
            f"{bound.expected:7.1f} / {bound.upper:7.1f} s  nodes {dict(result.node_seconds)}"
        )
        return result

    def run_dir(self, proposal) -> Path:
        return self.job.paths.experiments_dir / str(proposal.record.id)

    def sparse(self):
        proposal = self.service.propose(
            self.job, Stage.S1, hypothesis=_hypothesis("defaults"), reason="base"
        )
        self.run(proposal, "S1")
        return proposal


@pytest.mark.engine
def test_openmvs_runs_caches_evaluates_and_cancels(sample: Path, tmp_path: Path) -> None:
    """The CPU build needs no GPU, and S1 extracts features on the CPU by default."""
    session = Session(sample, tmp_path)
    service, job = session.service, session.job
    sparse = session.sparse()
    openmvs = service.propose(
        job,
        Stage.S4,
        hypothesis=_hypothesis("OpenMVS dense"),
        parent=sparse.record.id,
        reason="try OpenMVS",
        dense_engine="openmvs",
        overrides=QUICK,
    )
    assert openmvs.invalidated_stages == (Stage.S3, Stage.S4)
    result = session.run(openmvs, "S4 openmvs", override_reason="no Meshroom preview here")
    assert result.computed_nodes == ("PrepareDenseScene_1", *OPENMVS_S3, "TextureMesh_1")
    assert result.stage_reached == Stage.S4

    run_dir = session.run_dir(openmvs)
    folders = run_folders(run_dir)
    fingerprints = openmvs.record.configuration.fingerprints_by_node
    for node in OPENMVS_S3:
        assert folders[node].name == fingerprints[node]
    referenced = run_plan_folders(job, openmvs.record.id)
    assert referenced is not None
    assert {Path(f).parts[-2] for f in referenced} >= {"DensifyPointCloud", "TextureMesh"}

    outputs = locate_outputs(folders)
    assert outputs.engine == "openmvs"
    cloud = read_ply_points(outputs.dense_cloud_ply)
    sfm = read_sfm_json(outputs.sfm_json)
    mesh = read_run_mesh(outputs, texture_coords=False)
    # In the SfM frame: the mesh sits on the sparse points (a flipped mesh would not).
    scale = np.linalg.norm(np.ptp(sfm.landmarks, axis=0))
    near = np.median(
        np.linalg.norm(mesh.vertices[::50, None] - sfm.landmarks[None, ::20], axis=2).min(axis=1)
    )
    assert near < 0.02 * scale, (near, scale)
    assert len(cloud.points) > 10_000
    metrics = dict(run_metrics(run_dir).headline())
    assert metrics["dense_points"] == len(cloud.points)
    assert metrics["mesh_triangles"] > 1000
    assert "untextured_face_share" in metrics
    mtl = next(folders["TextureMesh_1"].glob("*.mtl")).read_text()
    assert "Tr " not in mtl and "d 1.000000" in mtl
    session.rows.append(f"openmvs: {len(cloud.points)} points, metrics {metrics}")

    assert service.estimate(job, openmvs.record.configuration).nodes == ()  # all cached
    learned = service.cost_model(job)
    again = learned.estimate_run(openmvs.record.configuration, megapixels=4032 * 3024 / 1e6)
    assert {n.node: n.observations for n in again.nodes}["DensifyPointCloud_1"] == 1

    # A child changing only RefineMesh reuses everything before it.
    child = service.propose(
        job,
        Stage.S3,
        hypothesis=_hypothesis("one refinement scale"),
        parent=openmvs.record.id,
        reason="cheaper refinement",
        dense_engine="openmvs",
        overrides=(*QUICK, Override(path="RefineMesh.scales", value=1, reason="test")),
    )
    assert tuple(n.node for n in child.estimate.nodes) == ("RefineMesh_1",)
    result = session.run(child, "S3 refine", override_reason="no Meshroom preview here")
    assert result.computed_nodes == ("RefineMesh_1",)

    # Cancelling an OpenMVS run stops its container.
    slow = service.propose(
        job,
        Stage.S3,
        hypothesis=_hypothesis("full-size OpenMVS"),
        parent=sparse.record.id,
        reason="cancel test",
        dense_engine="openmvs",
    )
    service.start(job, slow.record.id, reason="cancel test", override_reason="testing cancel")
    deadline = time.monotonic() + 600
    while service.status(job, slow.record.id).current_node != "DensifyPointCloud_1":
        assert time.monotonic() < deadline
        time.sleep(0.5)
    time.sleep(5)
    progress = service.cancel(job, slow.record.id, reason="testing cancel")
    assert progress.state == ExperimentState.CANCELLED
    slow_dir = session.run_dir(slow)
    names = listed_containers(slow_dir)
    assert names
    for name in names:
        running = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", name], capture_output=True, text=True
        )
        assert running.stdout.strip() != "true", name
    assert not run_folders(slow_dir)["DensifyPointCloud_1"].exists()
    assert get_experiment(job, slow.record.id).state == ExperimentState.CANCELLED
    print("\n" + "\n".join(session.rows))


@pytest.mark.engine
@pytest.mark.gpu
def test_engines_compared_on_one_preview(sample: Path, tmp_path: Path) -> None:
    memory = nvidia_smi_memory()
    if memory is None or memory[1] < 1.5 * GIB:
        pytest.skip(f"Meshroom's depth maps need 1.5 GiB of free VRAM, nvidia-smi says {memory}")
    session = Session(sample, tmp_path)
    service, job = session.service, session.job
    sparse = session.sparse()
    preview = service.propose(
        job, Stage.S2, hypothesis=_hypothesis("preview"), parent=sparse.record.id, reason="S1 ok"
    )
    session.run(preview, "S2 meshroom")
    record_evaluation(job, preview.record.id, Evaluation(), reason="dense works")

    openmvs = service.propose(
        job,
        Stage.S3,
        hypothesis=_hypothesis("OpenMVS dense"),
        parent=preview.record.id,
        reason="compare engines",
        dense_engine="openmvs",
        overrides=QUICK,
    )
    # The Meshroom preview of the same solve and images covers the OpenMVS run (no override).
    result = session.run(openmvs, "S3 openmvs")
    assert result.computed_nodes == OPENMVS_S3
    meshroom = service.propose(
        job,
        Stage.S3,
        hypothesis=_hypothesis("Meshroom dense"),
        parent=preview.record.id,
        reason="compare engines",
    )
    session.run(meshroom, "S3 meshroom")
    fused = fuse_run(session.run_dir(meshroom))
    assert fused.points > 10_000
    assert fused_artefact(job, fused).key == "fused_dense_cloud:meshroom"
    session.rows.append(f"fused cloud: {fused.points} points at voxel {fused.voxel:.4g}")

    for proposal in (openmvs, meshroom):
        metrics = run_metrics(session.run_dir(proposal)).headline()
        record_evaluation(job, proposal.record.id, Evaluation(metrics=metrics), reason="measured")
    comparison = record_engine_comparison(
        job, meshroom.record.id, openmvs.record.id, reason="pick an engine for the trunk"
    )
    assert {r.dense_engine for r in comparison.runs} == {"meshroom", "openmvs"}
    session.rows.append(f"comparison: {comparison.model_dump_json()}")
    print("\n" + "\n".join(session.rows))
