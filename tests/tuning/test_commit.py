from pathlib import Path

import pytest
from pruning_job import make_job
from tuning_job import propose_stage
from tuning_manifest import make_manifest as _manifest

from reconstruct_anything.engine.stages import Stage
from reconstruct_anything.job import Job
from reconstruct_anything.tuning.commit import (
    TUNING_COMMITTED,
    CommitError,
    commit_by_seq,
    commits,
    committed_max_sim,
    follow_ups,
    record_commit,
)
from reconstruct_anything.tuning.package import Manifest


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return make_job(tmp_path)


@pytest.fixture
def dense() -> Manifest:
    return _manifest(("min-consistent-cams", "max-sim"))


@pytest.fixture
def openmvs_mesh() -> Manifest:
    return _manifest(("min-views", "cloud-distance"), engine="openmvs", stopping_point="mesh", n=2)


def test_commit_records_values_kinds_and_package(job, dense):
    c = record_commit(job, dense, {"min-consistent-cams": 3, "max-sim": 0.4}, "keep the bow")
    entry = job.ledger.entries()[-1]
    assert entry.action == TUNING_COMMITTED == "tuning.committed" and entry.actor == "user"
    assert entry.details["package"] == dense.digest and c.values[1].kind == "exact"
    assert c.seq == entry.seq and c.comment == "keep the bow"
    assert "chosen in the tuning viewer" in entry.reason and "keep the bow" in entry.reason
    assert c.values[0].stock == 2.0


def test_out_of_range_value_is_refused(job, dense):
    with pytest.raises(CommitError, match="0.*10"):
        record_commit(job, dense, {"min-consistent-cams": 11}, None)


def test_range_is_the_manifests_not_the_static_one(job):
    narrow = Manifest.model_validate(
        {
            **_manifest(("max-sim",)).model_dump(),
            "knobs": [
                {"knob": "max-sim", "stock": 1.0, "minimum": 0.0, "maximum": 1.0, "histogram": []}
            ],
        }
    )
    with pytest.raises(CommitError):
        record_commit(job, narrow, {"max-sim": 2.0}, None)
    assert record_commit(job, narrow, {"max-sim": 0.9}, None).values[0].value == 0.9


def test_unknown_knob_is_refused(job, dense):
    with pytest.raises(CommitError, match="cloud-distance"):
        record_commit(job, dense, {"cloud-distance": 0.1}, None)


def test_non_integer_for_integer_knob_is_refused(job, dense):
    with pytest.raises(CommitError, match="whole"):
        record_commit(job, dense, {"min-consistent-cams": 2.5}, None)


def test_empty_value_set_is_refused_and_nothing_is_written(job, dense):
    before = len(job.ledger.entries())
    with pytest.raises(CommitError):
        record_commit(job, dense, {}, None)
    assert len(job.ledger.entries()) == before


def test_follow_ups_split_by_target(job, openmvs_mesh):
    c = record_commit(job, openmvs_mesh, {"min-views": 4, "cloud-distance": 0.01}, None)
    f = follow_ups(c)
    assert (
        f.overrides[0].path == "DensifyPointCloud.number-views-fuse" and f.overrides[0].value == 4
    )
    assert f"#{c.seq}" in f.overrides[0].reason
    assert f.cut == {"max_cloud_distance": 0.01} and f.fused_cloud == {}
    assert any("translation" in n for n in f.notes) and any("estimate" in n for n in f.notes)


def test_follow_ups_hold_max_sim(job, dense):
    f = follow_ups(record_commit(job, dense, {"max-sim": 0.4}, None))
    assert f.fused_cloud == {"max_sim": 0.4} and f.cut == {} and f.overrides == ()


def test_commits_rebuild_from_the_ledger_and_filter_by_experiment(job, dense, openmvs_mesh):
    a = record_commit(job, dense, {"max-sim": 0.4}, "first")
    b = record_commit(job, openmvs_mesh, {"min-views": 3}, None)
    assert commits(job) == (a, b)
    assert commits(job, experiment=2) == (b,)


def test_committed_max_sim_is_the_latest(job, dense):
    assert committed_max_sim(job, 1) is None
    record_commit(job, dense, {"max-sim": 0.4}, None)
    record_commit(job, dense, {"min-consistent-cams": 3}, None)
    assert committed_max_sim(job, 1) == 0.4
    record_commit(job, dense, {"max-sim": 0.2}, None)
    assert committed_max_sim(job, 1) == 0.2
    assert committed_max_sim(job, 2) is None


def test_committed_max_sim_follows_the_commit_a_child_names(job):
    parent = propose_stage(job, Stage.S2, "meshroom", {})
    both = _manifest(("min-consistent-cams", "max-sim"), n=parent)
    mixed = record_commit(job, both, {"min-consistent-cams": 3, "max-sim": 0.4}, None)
    overrides = {o.path: o.value for o in follow_ups(mixed).overrides}
    child = propose_stage(
        job, Stage.S2, "meshroom", overrides, parent=parent, tuning_commit=mixed.seq
    )
    unrelated = propose_stage(job, Stage.S2, "meshroom", {}, parent=parent)

    assert committed_max_sim(job, parent) == 0.4
    assert committed_max_sim(job, child) == 0.4
    assert committed_max_sim(job, unrelated) is None
    # A max-sim commit of the child's own wins over the one its record names.
    record_commit(job, _manifest(("max-sim",), n=child), {"max-sim": 0.2}, None)
    assert committed_max_sim(job, child) == 0.2


def test_committed_max_sim_ignores_a_named_commit_without_max_sim(job):
    parent = propose_stage(job, Stage.S2, "meshroom", {})
    cams = record_commit(
        job, _manifest(("min-consistent-cams",), n=parent), {"min-consistent-cams": 3}, None
    )
    child = propose_stage(job, Stage.S2, "meshroom", {}, parent=parent, tuning_commit=cams.seq)
    assert committed_max_sim(job, child) is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("knob_id", ["min-consistent-cams", "max-sim"])
def test_non_finite_values_are_refused(job, dense, knob_id, value):
    with pytest.raises(CommitError, match="finite"):
        record_commit(job, dense, {knob_id: value}, None)


@pytest.mark.parametrize("value", [True, False])
def test_bools_are_refused(job, dense, value):
    with pytest.raises(CommitError, match="number"):
        record_commit(job, dense, {"min-consistent-cams": value}, None)


def test_commit_by_seq_finds_a_commit_and_names_the_latest_otherwise(job, dense):
    with pytest.raises(CommitError, match="no tuning commits"):
        commit_by_seq(job, 1)
    first = record_commit(job, dense, {"max-sim": 0.4}, None)
    second = record_commit(job, dense, {"max-sim": 0.2}, None)
    assert commit_by_seq(job, second.seq) == second
    with pytest.raises(CommitError, match=f"#{second.seq}, #{first.seq}"):
        commit_by_seq(job, 1)


def test_a_mixed_dense_cloud_commit_notes_where_its_preview_lands(job, dense):
    f = follow_ups(record_commit(job, dense, {"min-consistent-cams": 3, "max-sim": 0.4}, None))
    (note,) = f.notes
    assert "together" in note and "child" in note and "fused cloud" in note


def test_a_max_sim_only_commit_has_no_mixed_note(job, dense):
    assert follow_ups(record_commit(job, dense, {"max-sim": 0.4}, None)).notes == ()
