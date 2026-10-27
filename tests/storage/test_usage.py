import os
from pathlib import Path

import pytest

from reconstruct_anything.job import JobPaths
from reconstruct_anything.storage import job_usage


def write(path: Path, size: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def check_invariant(usage) -> None:
    assert usage.total == usage.cache + usage.other + sum(e.bytes for e in usage.experiments)


def test_missing_job_is_zero(tmp_path: Path) -> None:
    usage = job_usage(JobPaths(tmp_path / "nope"))

    assert (usage.total, usage.cache, usage.other, usage.experiments) == (0, 0, 0, ())
    assert usage.skipped == 0


def test_usage_split_by_experiment_cache_and_other(tmp_path: Path) -> None:
    write(tmp_path / "experiments/e1/out.bin", 100_000)
    write(tmp_path / "experiments/e1/deep/more.bin", 50_000)
    write(tmp_path / "experiments/e2/out.bin", 10_000)
    write(tmp_path / "experiments/stray.bin", 7_000)
    write(tmp_path / "cache/depth/1.exr", 200_000)
    write(tmp_path / "job.json", 5_000)

    usage = job_usage(JobPaths(tmp_path))

    by_id = {e.id: e.bytes for e in usage.experiments}
    assert list(by_id) == ["e1", "e2"]
    assert by_id["e1"] >= 150_000
    assert by_id["e2"] >= 10_000
    assert usage.cache >= 200_000
    assert usage.other >= 12_000
    assert usage.skipped == 0
    check_invariant(usage)


def test_symlinked_dirs_count_zero(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    write(outside / "big.bin", 1_000_000)
    write(outside / "e9/big.bin", 1_000_000)
    job = tmp_path / "job"
    (job / "experiments").mkdir(parents=True)
    (job / "cache").symlink_to(outside, target_is_directory=True)
    (job / "experiments" / "e1").symlink_to(outside, target_is_directory=True)

    usage = job_usage(JobPaths(job))

    assert usage.total < 100_000
    assert usage.cache == 0
    assert usage.experiments == ()
    check_invariant(usage)


def test_hard_links_counted_once(tmp_path: Path) -> None:
    write(tmp_path / "cache/a.bin", 100_000)
    single = job_usage(JobPaths(tmp_path)).cache
    os.link(tmp_path / "cache/a.bin", tmp_path / "cache/b.bin")

    assert job_usage(JobPaths(tmp_path)).cache == single


def test_vanishing_file_does_not_abandon_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(5):
        write(tmp_path / f"cache/{i}.bin", 100_000)
    real_scandir = os.scandir

    class Entry:
        def __init__(self, entry: os.DirEntry[str]) -> None:
            self._entry = entry
            self.name, self.path = entry.name, entry.path

        def is_symlink(self) -> bool:
            return self._entry.is_symlink()

        def is_dir(self, *, follow_symlinks: bool = True) -> bool:
            return self._entry.is_dir(follow_symlinks=follow_symlinks)

        def stat(self, *, follow_symlinks: bool = True) -> os.stat_result:
            if self.name == "2.bin":
                raise FileNotFoundError(self.path)
            return self._entry.stat(follow_symlinks=follow_symlinks)

    class Scan:
        def __init__(self, scan) -> None:
            self._scan = scan

        def __enter__(self):
            return self

        def __exit__(self, *exc) -> None:
            self._scan.close()

        def __next__(self) -> Entry:
            return Entry(next(self._scan))

    monkeypatch.setattr(os, "scandir", lambda p: Scan(real_scandir(p)))

    usage = job_usage(JobPaths(tmp_path))

    assert usage.cache >= 400_000
    assert usage.cache < 500_000
    check_invariant(usage)


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores permissions")
def test_unreadable_subdir_is_skipped_not_fatal(tmp_path: Path) -> None:
    write(tmp_path / "cache/ok.bin", 100_000)
    write(tmp_path / "cache/locked/x.bin", 100_000)
    (tmp_path / "cache/locked").chmod(0)
    try:
        usage = job_usage(JobPaths(tmp_path))
    finally:
        (tmp_path / "cache/locked").chmod(0o755)

    assert usage.skipped == 1
    assert usage.cache >= 100_000
    check_invariant(usage)
