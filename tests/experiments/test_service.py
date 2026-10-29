"""The experiment service end to end against `fake_meshroom.py`: the flow of spec test 13
(S1, an S2 child, a dense-only S2 child) without the engine. The real engine runs it in
`tests/integration/test_sample_dataset.py`.
"""

import importlib.util
from pathlib import Path

import pytest
from fake_engine import fake_install, fake_prepare, stop_leftover_engines
from PIL import Image

from reconstruct_anything.engine.pipeline_config import Override
from reconstruct_anything.engine.stages import NODES, Stage
from reconstruct_anything.experiments import (
    ExperimentState,
    Hypothesis,
    StartRefusedError,
    get_experiment,
    start_experiment,
)
from reconstruct_anything.experiments.cost_model import CostModel, GpuMemory
from reconstruct_anything.experiments.meshroom_runner import MeshroomRunner
from reconstruct_anything.experiments.runner import RunnerError
from reconstruct_anything.experiments.service import (
    ALL_IMAGES,
    DEFAULT_LIMITS,
    ExperimentService,
    find_jobs,
    largest_size,
    megapixels,
)
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.storage.prune import end_job
from reconstruct_anything.storage.retention import JobEndedError

GB = 10**9
GIB = 2**30
S1_NODES = tuple(n.name for n in NODES.values() if n.phase is Stage.S1)
DENSE = ("PrepareDenseScene_1", "DepthMap_1", "DepthMapFilter_1", "Meshing_1", "MeshFiltering_1")
FILTERED = ("DepthMapFilter_1", "Meshing_1", "MeshFiltering_1")
CONSISTENT_CAMS = "DepthMapFilter.minNumOfConsistentCams"


@pytest.fixture(autouse=True)
def stop_leftovers(tmp_path: Path):
    yield
    stop_leftover_engines(tmp_path)


def gpu(free_gib: float = 3.0) -> GpuMemory:
    free = int(free_gib * GIB)
    return GpuMemory(
        index=0, name="fake", total_bytes=4 * GIB, used_bytes=4 * GIB - free, free_bytes=free
    )


@pytest.fixture
def make_service(tmp_path: Path):
    install = fake_install(tmp_path / "fake-engine")
    policy = StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=tmp_path / "archive" / "ra",
        archive_mount=tmp_path / "archive",
        free_space_floor=1 * GB,
    )

    def make(free_gib: float = 3.0) -> ExperimentService:
        runner = MeshroomRunner(
            policy,
            install=install,
            prepare=fake_prepare,
            poll_seconds=0.05,
            cancel_timeout=20,
            # CameraInit at the seed's own time, so its history agrees with the seed.
            engine_env={"FAKE_SECONDS": "0.05", "FAKE_SECONDS_CameraInit": "0.1"},
            gpu_memory=lambda: (1 * GIB, 3 * GIB),
        )
        return ExperimentService(
            policy,
            runner,
            jobs_root=tmp_path / "jobs",
            prepare=fake_prepare,
            install=install,
            probe=lambda: gpu(free_gib),
        )

    return make


@pytest.fixture
def service(make_service) -> ExperimentService:
    return make_service()


def hypothesis(change: str) -> Hypothesis:
    return Hypothesis(change=change, expectation="it runs")


def run(service: ExperimentService, job, experiment_id: int):
    started = service.start(job, experiment_id, reason="testing")
    assert started.experiment.start is not None
    progress = service.wait(job, experiment_id, timeout=60)
    assert progress.state == ExperimentState.SUCCEEDED, progress
    return started, progress


def test_capture_is_prepared_once_and_finds_its_job(service, capture) -> None:
    job = service.create_job(capture, prompt="Reconstruct the trunk")
    assert job.record.budget.limits == DEFAULT_LIMITS
    first = service.prepare_capture(job)
    assert first.selection.name == ALL_IMAGES
    assert set(first.selection.included) == {f.id for f in first.image_set.images}
    again = service.prepare_capture(job)
    assert again.inspection.version == first.inspection.version == 1
    assert find_jobs(service.jobs_root, capture) == (job.id,)
    assert megapixels(first.image_set.images) == pytest.approx(64 * 48 / 1e6)


def test_sample_flow_reuses_sparse_and_learns(service, make_service, capture) -> None:
    job = service.create_job(capture, prompt="Reconstruct the trunk")
    service.prepare_capture(job)

    sparse = service.propose(job, Stage.S1, hypothesis=hypothesis("baseline"), reason="start")
    assert sparse.invalidated_stages == (Stage.S1,)
    assert [n.node for n in sparse.estimate.nodes] == list(S1_NODES)
    _, progress = run(service, job, sparse.record.id)
    assert progress.result.computed_nodes == S1_NODES

    preview = service.propose(
        job, Stage.S2, hypothesis=hypothesis("dense preview"), parent=1, reason="S1 is fine"
    )
    # S2 holds every S1 node with the same fingerprints: only the dense nodes are estimated.
    assert preview.invalidated_stages == (Stage.S2,)
    assert tuple(n.node for n in preview.estimate.nodes) == DENSE
    assert preview.estimate.estimate.stages == (Stage.S2,)
    _, progress = run(service, job, preview.record.id)
    assert progress.result.reused_nodes == S1_NODES
    assert progress.result.computed_nodes == DENSE

    filtered = service.propose(
        job,
        Stage.S2,
        hypothesis=hypothesis("fewer consistent cameras keep thin parts"),
        overrides=[Override(path=CONSISTENT_CAMS, value=2, reason="thin parts")],
        parent=2,
        reason="dense-only change",
    )
    assert filtered.invalidated_stages == (Stage.S2,)
    assert tuple(n.node for n in filtered.estimate.nodes) == FILTERED
    started, progress = run(service, job, filtered.record.id)
    assert tuple(n.node for n in started.estimate.nodes) == FILTERED
    assert progress.result.reused_nodes == (*S1_NODES, "PrepareDenseScene_1", "DepthMap_1")
    assert progress.result.computed_nodes == FILTERED

    (root,) = service.lineage(job)
    assert (root.id, root.children[0].id, root.children[0].children[0].id) == (1, 2, 3)
    assert all(
        n.state == ExperimentState.SUCCEEDED
        for n in (root, root.children[0], root.children[0].children[0])
    )

    # Within the default budget, and no start needed an approval.
    budget = job.record.budget
    assert budget.usage.iterations == 3
    assert all(line.limit is None or line.used <= line.limit for line in budget.summary())
    assert job.record.approvals == ()

    # The finished runs are the cost history: CameraInit's bound narrows from one agreeing run.
    learned = service.cost_model(job)
    assert len(learned.history) == 3
    configuration = sparse.record.configuration
    mp = 64 * 48 / 1e6

    def camera_init(model: CostModel):
        (node,) = (
            n
            for n in model.estimate_run(configuration, megapixels=mp).nodes
            if n.node == "CameraInit_1"
        )
        return node

    before, after = camera_init(CostModel(seed=service.seed)), camera_init(learned)
    assert after.observations == 1
    assert after.seconds.upper / after.seconds.expected < (
        before.seconds.upper / before.seconds.expected
    )

    # A fresh service (a new server) reopens the job: nothing in flight, everything cached.
    fresh = make_service()
    reopened, reattachment = fresh.open_job(job.id)
    assert reattachment.runs == () and reattachment.orphan is None
    assert fresh.estimate(reopened, filtered.record.configuration).nodes == ()


def test_a_start_short_of_vram_is_refused_and_nothing_launches(make_service, capture) -> None:
    service = make_service(free_gib=0.1)
    job = service.create_job(capture, prompt="Reconstruct the trunk")
    service.prepare_capture(job)
    proposal = service.propose(job, Stage.S2, hypothesis=hypothesis("straight to S2"), reason="t")
    with pytest.raises(StartRefusedError, match="admission"):
        service.start(job, proposal.record.id, reason="testing")
    assert not job.paths.experiments_dir.exists()
    started = service.start(
        job, proposal.record.id, reason="testing", admission_override_reason="the fake has room"
    )
    assert started.experiment.start.admission_overridden
    assert service.wait(job, proposal.record.id, 60).state == ExperimentState.SUCCEEDED


def test_a_changed_capture_is_refused_before_anything_is_written(service, capture) -> None:
    job = service.create_job(capture, prompt="Reconstruct the trunk")
    service.prepare_capture(job)
    entries = len(job.ledger.entries())
    (capture / "IMG_0.jpg").rename(capture / "IMG_9.jpg")
    with pytest.raises(ValueError, match="create a new job"):
        service.prepare_capture(job)
    assert len(job.ledger.entries()) == entries


class FailingRunner(MeshroomRunner):
    def start(self, job, experiment_id, *, reason=""):
        raise RunnerError("the engine would not launch")


def test_a_failed_launch_cancels_the_queued_experiment(make_service, capture) -> None:
    service = make_service()
    failing = ExperimentService(
        service.policy,
        FailingRunner(service.policy, install=service.install, prepare=fake_prepare),
        jobs_root=service.jobs_root,
        prepare=fake_prepare,
        install=service.install,
        probe=service.probe,
    )
    job, _ = failing.create_job_with_capture(capture, prompt="Reconstruct the trunk")
    proposal = failing.propose(job, Stage.S1, hypothesis=hypothesis("baseline"), reason="t")
    with pytest.raises(RunnerError, match="would not launch"):
        failing.start(job, proposal.record.id, reason="testing")
    experiment = get_experiment(job, proposal.record.id)
    assert experiment.state == ExperimentState.CANCELLED
    assert experiment.steps[-1].reason.startswith("launch failed: the engine would not launch")


def test_cancel_routes_a_queued_experiment_to_cancel_queued(service, capture) -> None:
    job, _ = service.create_job_with_capture(capture, prompt="Reconstruct the trunk")
    proposal = service.propose(job, Stage.S1, hypothesis=hypothesis("baseline"), reason="t")
    start_experiment(
        job, proposal.record.id, proposal.estimate.estimate, policy=service.policy, reason="t"
    )
    progress = service.cancel(job, proposal.record.id, reason="changed my mind")
    assert progress.state == ExperimentState.CANCELLED


def test_estimating_leaves_the_cache_untouched(service, capture) -> None:
    job, _ = service.create_job_with_capture(capture, prompt="Reconstruct the trunk")
    sparse = service.propose(job, Stage.S1, hypothesis=hypothesis("baseline"), reason="t")
    run(service, job, sparse.record.id)

    def snapshot() -> dict[str, int]:
        return {
            str(p.relative_to(job.paths.cache_dir)): p.stat().st_mtime_ns
            for p in job.paths.cache_dir.rglob("*")
        }

    before = snapshot()
    preview = service.configure(job, Stage.S2)
    assert len(service.cached_nodes(job, preview)) == len(S1_NODES)
    assert service.estimate(job, preview).nodes
    assert snapshot() == before


def test_a_capture_that_cannot_be_prepared_leaves_no_job(service, tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ValueError, match="no readable images"):
        service.create_job_with_capture(empty, prompt="Reconstruct nothing")
    assert find_jobs(service.jobs_root, empty) == ()
    assert not any(service.jobs_root.iterdir())


def test_estimates_take_the_largest_width_and_height_of_mixed_images(
    service, tmp_path, monkeypatch
) -> None:
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    Image.new("RGB", (64, 48), (10, 80, 120)).save(mixed / "A.jpg")
    Image.new("RGB", (40, 60), (90, 20, 120)).save(mixed / "B.jpg")
    job, capture = service.create_job_with_capture(mixed, prompt="Reconstruct the trunk")
    assert largest_size(capture.image_set.images) == (64, 60)
    seen = {}
    original = CostModel.estimate_run

    def spy(self, configuration, **kwargs):
        seen.update(kwargs)
        return original(self, configuration, **kwargs)

    monkeypatch.setattr(CostModel, "estimate_run", spy)
    service.propose(job, Stage.S2, hypothesis=hypothesis("preview"), reason="t")
    assert seen["image_size"] == (64, 60)
    assert seen["megapixels"] == pytest.approx((64 * 48 + 40 * 60) / 2 / 1e6)


def load_run_job():
    path = Path(__file__).parents[2] / "scripts" / "run_job.py"
    spec = importlib.util.spec_from_file_location("run_job", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_job_proposes_starts_follows_and_reports(service, capture, tmp_path, capsys) -> None:
    run_job = load_run_job()
    images = ["--images", str(capture)]
    assert run_job.run([*images, "--lineage"], service) == 2
    assert "no job for" in capsys.readouterr().err

    assert run_job.run([*images, "--stage", "S1", "--propose-only"], service) == 0
    out = capsys.readouterr().out
    assert "created job" in out and "proposed experiment 1 (S1)" in out
    assert "capture: 4 images" in out

    assert run_job.run([*images, "--lineage"], service) == 0
    out = capsys.readouterr().out
    assert "opened job" in out and "1 S1 proposed" in out and "capture:" not in out

    assert run_job.run([*images, "--start", "1", "--every", "0.2"], service) == 0
    assert "experiment 1: succeeded" in capsys.readouterr().out

    assert run_job.run([*images, "--status", "9"], service) == 2
    assert "no experiment 9" in capsys.readouterr().err
    bad = [*images, "--stage", "S1", "--override", "DepthMap.downscale=4", "--propose-only"]
    assert run_job.run(bad, service) == 2
    assert "DepthMap runs from S2" in capsys.readouterr().err
    assert run_job.run([*images, "--stop-orphan"], service) == 0
    assert "no orphan" in capsys.readouterr().out


def test_an_ended_job_takes_no_new_experiments(service, capture) -> None:
    job = service.create_job(capture, prompt="Reconstruct the trunk")
    service.prepare_capture(job)
    proposal = service.propose(job, Stage.S1, hypothesis=hypothesis("baseline"), reason="start")
    end_job(job, best=None, outcome="capture-limited", reason="reshoot first")

    with pytest.raises(JobEndedError, match="ended .*cannot propose"):
        service.propose(job, Stage.S1, hypothesis=hypothesis("again"), reason="r")
    with pytest.raises(JobEndedError, match="cannot start experiment 1"):
        service.start(job, proposal.record.id, reason="r")
