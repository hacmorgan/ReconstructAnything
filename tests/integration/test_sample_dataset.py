"""Spec test 13 on enzo: Meshroom's sample dataset runs to S2 through the domain layer, within
the default budget, and a dense-only child reuses every sparse node.

Run with `RA_ENGINE_TESTS=1 uv run pytest tests/integration/test_sample_dataset.py -s` to see
the per-run timings, VRAM and estimate-against-actual table.
"""

import warnings
from pathlib import Path

import pytest

from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.engine.stages import NODES, Stage
from reconstruct_anything.experiments import ExperimentState, Hypothesis
from reconstruct_anything.experiments.cost_model import CostModel
from reconstruct_anything.experiments.meshroom_runner import nvidia_smi_memory
from reconstruct_anything.experiments.service import DEFAULT_LIMITS, ExperimentService
from reconstruct_anything.storage import StoragePolicy

MINI6 = Path("/home/hamish/datasets/dataset_monstree/mini6")
GB = 10**9
GIB = 2**30
MIB = 2**20
S1_NODES = tuple(n.name for n in NODES.values() if n.phase is Stage.S1)
DENSE = ("PrepareDenseScene_1", "DepthMap_1", "DepthMapFilter_1", "Meshing_1", "MeshFiltering_1")
FILTERED = ("DepthMapFilter_1", "Meshing_1", "MeshFiltering_1")
# Run at the seed's own settings on the seed's own dataset and host, so their history agrees.
NARROWING = ("FeatureExtraction_1", "StructureFromMotion_1")


@pytest.fixture
def sample(tmp_path: Path) -> Path:
    if not MINI6.is_dir():
        pytest.skip(f"the sample dataset is not at {MINI6}")
    data = tmp_path / "mini6"
    data.mkdir()
    for image in sorted(MINI6.glob("*.JPG")):
        (data / image.name).write_bytes(image.read_bytes())
    return data


@pytest.mark.engine
@pytest.mark.gpu
def test_sample_dataset_runs_to_s2_and_a_dense_child_reuses_sparse(
    sample: Path, tmp_path: Path
) -> None:
    memory = nvidia_smi_memory()
    if memory is None or memory[1] < 1.5 * GIB:
        pytest.skip(f"needs 1.5 GiB of free VRAM, nvidia-smi says {memory}")
    policy = StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=1 * GB,
    )
    service = ExperimentService.local(policy, jobs_root=tmp_path / "jobs", poll_seconds=0.5)
    job = service.create_job(sample, prompt="Reconstruct the tree trunk", name="mini6")
    capture = service.prepare_capture(job)
    assert len(capture.selection.included) == 6

    rows: list[str] = []
    misses: list[str] = []

    def run(proposal, label: str):
        experiment_id = proposal.record.id
        started = service.start(job, experiment_id, reason=label)
        assert started.experiment.start.approval is None
        progress = service.wait(job, experiment_id, timeout=900)
        assert progress.state == ExperimentState.SUCCEEDED, progress
        result = progress.result
        # The estimate covers exactly what the run computed: everything else was cached.
        assert tuple(n.node for n in started.estimate.nodes) == result.computed_nodes
        bound = started.estimate.estimate.time_seconds
        actual = result.wall_clock.total_seconds()
        if not actual <= bound.upper:
            misses.append(f"{label}: {actual:.1f} s actual above the {bound.upper:.1f} s bound")
        vram = started.estimate.estimate.peak_vram_bytes
        # DepthMap's estimate is its first-tile requirement; the engine logs the real one.
        needed = dict(result.vram_requirement_bytes).get("DepthMap_1")
        if needed is not None and needed > vram.upper:
            misses.append(
                f"{label}: DepthMap logged a {needed / MIB:.0f} MiB first-tile requirement, "
                f"above the {vram.upper / MIB:.0f} MiB bound"
            )
        rows.append(
            f"{label:<10} {actual:7.1f} s  est {bound.expected:7.1f} / {bound.upper:7.1f} s  "
            f"computed {len(result.computed_nodes):2d} reused {len(result.reused_nodes):2d}  "
            f"peak VRAM {(result.peak_vram_bytes or 0) / MIB:6.0f} MiB  "
            f"est VRAM {vram.expected / MIB:5.0f} / {vram.upper / MIB:5.0f} MiB  "
            f"DepthMap requirement "
            f"{dict(result.vram_requirement_bytes).get('DepthMap_1', 0) / MIB:5.0f} MiB  "
            f"free at start {(result.vram_free_at_start_bytes or 0) / MIB:5.0f} MiB"
        )
        rows.append(f"           nodes: {dict(result.node_seconds)}")
        return result

    sparse = service.propose(
        job,
        Stage.S1,
        hypothesis=Hypothesis(change="defaults", expectation="all 6 cameras register"),
        reason="baseline",
    )
    result = run(sparse, "S1")
    assert result.stage_reached == Stage.S1
    assert result.computed_nodes == S1_NODES

    preview = service.propose(
        job,
        Stage.S2,
        hypothesis=Hypothesis(change="dense preview", expectation="a coarse trunk mesh"),
        parent=sparse.record.id,
        reason="S1 registered",
    )
    assert preview.invalidated_stages == (Stage.S2,)
    assert tuple(n.node for n in preview.estimate.nodes) == DENSE
    result = run(preview, "S2")
    assert result.stage_reached == Stage.S2
    assert result.reused_nodes == S1_NODES
    assert result.computed_nodes == DENSE

    filtered = service.propose(
        job,
        Stage.S2,
        hypothesis=Hypothesis(
            change="DepthMapFilter.minNumOfConsistentCams 3 -> 2",
            expectation="more dense points survive filtering",
        ),
        overrides=[
            Override(path="DepthMapFilter.minNumOfConsistentCams", value=2, reason="dense only")
        ],
        parent=preview.record.id,
        reason="a dense-only change",
    )
    assert filtered.invalidated_stages == (Stage.S2,)
    assert tuple(n.node for n in filtered.estimate.nodes) == FILTERED
    assert filtered.estimate.estimate.stages == (Stage.S2,)
    result = run(filtered, "S2 filter")
    assert result.stage_reached == Stage.S2
    assert result.reused_nodes == (*S1_NODES, "PrepareDenseScene_1", "DepthMap_1")
    assert result.computed_nodes == FILTERED

    # Within the default budget, with no approval asked for.
    budget = job.record.budget
    assert budget.limits == DEFAULT_LIMITS
    assert all(line.limit is None or line.used <= line.limit for line in budget.summary())
    assert job.record.approvals == ()

    (root,) = service.lineage(job)
    child = root.children[0]
    assert (root.id, child.id, child.children[0].id) == (1, 2, 3)

    # The runs are the job's cost history, and it narrows what it has seen agree.
    learned = service.cost_model(job)
    assert len(learned.history) == 3
    seed_only = CostModel(seed=service.seed)
    mp = 4032 * 3024 / 1e6
    configuration = preview.record.configuration
    before = {n.node: n for n in seed_only.estimate_run(configuration, megapixels=mp).nodes}
    after = {n.node: n for n in learned.estimate_run(configuration, megapixels=mp).nodes}
    for name in before:
        b, a = before[name].seconds, after[name].seconds
        rows.append(
            f"  {name:<22} seed {b.expected:6.1f} / {b.upper:6.1f} s -> learned "
            f"{a.expected:6.1f} / {a.upper:6.1f} s ({after[name].observations} run(s))"
        )
    for name in NARROWING:
        b, a = before[name].seconds, after[name].seconds
        assert a.upper / a.expected < b.upper / b.expected, (name, b, a)

    print("\n" + "\n".join(rows))
    print("usage:", budget.usage)
    for miss in misses:
        warnings.warn(f"estimate missed: {miss}", stacklevel=1)
