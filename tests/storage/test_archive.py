import json
import tarfile
from pathlib import Path

import pytest
from pruning_job import build_scenario

from reconstruct_anything.job import Job
from reconstruct_anything.storage import StoragePolicy
from reconstruct_anything.storage.archive import (
    ArchiveError,
    ArchiveManifest,
    archive_job,
    kept_folders,
    restore_job,
)
from reconstruct_anything.storage.prune import end_job
from reconstruct_anything.storage.retention import retention


def _mounted(_: Path) -> bool:
    return True


@pytest.fixture
def job(tmp_path: Path) -> Job:
    return build_scenario(tmp_path / "hot")


@pytest.fixture
def policy(tmp_path: Path) -> StoragePolicy:
    mount = tmp_path / "storage"
    mount.mkdir()
    return StoragePolicy(
        hot_root=tmp_path / "hot",
        archive_root=mount / "reconstruct-anything",
        archive_mount=mount,
        free_space_floor=0,
    )


def _snapshot(job: Job, folders: tuple[str, ...]) -> dict[str, bytes]:
    return {
        p.relative_to(job.paths.root).as_posix(): p.read_bytes()
        for f in folders
        for p in (job.paths.root / f).rglob("*")
        if p.is_file()
    }


def test_only_an_ended_job_is_archived(job: Job, policy: StoragePolicy) -> None:
    with pytest.raises(ValueError, match="has not ended"):
        archive_job(job, policy, reason="r", is_mount=_mounted)


def test_an_unmounted_archive_root_defers_archiving(job: Job, policy: StoragePolicy) -> None:
    end_job(job, best=2, outcome="satisfied", reason="done")
    _, folders = kept_folders(job)

    # The mount point exists as a directory but nothing is mounted on it (the real check).
    report = archive_job(job, policy, reason="cold")

    assert report.state == "deferred" and "not mounted" in report.reason
    assert not policy.archive_root.exists()  # never written into as a plain directory
    assert all((job.paths.root / f).is_dir() for f in folders)
    entry = job.ledger.entries()[-1]
    assert entry.action == "storage.archive-deferred" and "not mounted" in entry.details["why"]


def test_a_full_archive_disk_defers_archiving(job: Job, policy: StoragePolicy) -> None:
    end_job(job, best=2, outcome="satisfied", reason="done")
    report = archive_job(job, policy, reason="cold", is_mount=_mounted, free_space=lambda _: 10)
    assert report.state == "deferred" and "free" in report.reason
    assert not list(policy.archive_root.rglob("*.tar"))


def test_archiving_copies_verifies_then_deletes_and_restore_brings_it_back(
    job: Job, policy: StoragePolicy
) -> None:
    end_job(job, best=2, outcome="satisfied", reason="done")
    experiments, folders = kept_folders(job)
    assert experiments == (2, 4) and folders
    before = _snapshot(job, folders)

    report = archive_job(job, policy, reason="cold", is_mount=_mounted)

    assert report.state == "archived" and report.problems == ()
    archive = Path(report.archive or "")
    assert archive.parent == policy.archive_root / job.id and archive.suffix == ".tar"
    assert not any((job.paths.root / f).exists() for f in folders)
    with tarfile.open(archive) as tar:
        names = {m.name for m in tar if m.isreg()}
    assert names == set(before)
    manifest = ArchiveManifest.model_validate_json(archive.with_suffix(".json").read_bytes())
    assert manifest.folders == folders and manifest.bytes == report.bytes == sum(
        len(b) for b in before.values()
    )
    assert set(retention(job).archived) == {2, 4}
    assert "archived to" in (retention(job).removed_note(folders[0]) or "")
    assert list(policy.archive_root.rglob(".*partial")) == []

    restored = restore_job(job, policy, reason="look again", is_mount=_mounted)

    assert restored.restored == folders and restored.already_present == ()
    assert _snapshot(job, folders) == before
    assert retention(job).archived == () and retention(job).removed_note(folders[0]) is None
    assert archive.is_file()  # the archive copy stays
    with pytest.raises(ValueError, match="no archive"):
        restore_job(job, policy, reason="again", is_mount=_mounted)


def test_a_corrupt_archive_is_refused_and_the_hot_copy_kept(
    job: Job, policy: StoragePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    from reconstruct_anything.storage import archive as archive_module

    end_job(job, best=2, outcome="satisfied", reason="done")
    _, folders = kept_folders(job)
    real_write = archive_module._write_tar

    def write_then_damage(job: Job, path: Path, folders: tuple[str, ...]) -> None:
        real_write(job, path, folders)
        with tarfile.open(path) as tar:
            offset = next(m.offset_data for m in tar if m.isreg())
        data = bytearray(path.read_bytes())
        data[offset] ^= 0xFF
        path.write_bytes(bytes(data))

    monkeypatch.setattr(archive_module, "_write_tar", write_then_damage)
    with pytest.raises(ArchiveError, match="does not match"):
        archive_job(job, policy, reason="cold", is_mount=_mounted)

    assert all((job.paths.root / f).is_dir() for f in folders)
    assert list(policy.archive_root.rglob("*.tar")) == []
    assert list(policy.archive_root.rglob(".*partial")) == []
    assert not any(e.action == "storage.archived" for e in job.ledger.entries())


def test_restore_refuses_a_changed_manifest_and_an_unavailable_root(
    job: Job, policy: StoragePolicy
) -> None:
    end_job(job, best=2, outcome="satisfied", reason="done")
    archive_job(job, policy, reason="cold", is_mount=_mounted)
    with pytest.raises(ArchiveError, match="unavailable"):
        restore_job(job, policy, reason="r")
    (manifest,) = job.paths.archives_dir.glob("*.json")
    data = json.loads(manifest.read_text())
    data["folders"] = data["folders"][:1]
    manifest.write_text(json.dumps(data))
    with pytest.raises(ArchiveError, match="changed since"):
        restore_job(job, policy, reason="r", is_mount=_mounted)


def test_nothing_to_archive_when_nothing_is_kept(job: Job, policy: StoragePolicy) -> None:
    from reconstruct_anything.storage.retention import unpin_experiment

    unpin_experiment(job, 4, reason="r")
    end_job(job, best=None, outcome="capture-limited", reason="reshoot")
    report = archive_job(job, policy, reason="cold", is_mount=_mounted)
    assert report.state == "nothing-to-archive"
