from pathlib import Path

import pytest
from pydantic import ValidationError

from reconstruct_anything.storage import (
    StoragePolicy,
    archive_status,
    check_disk,
    format_bytes,
    load_policy,
    parse_size,
)
from reconstruct_anything.storage import policy as policy_module

GB = 10**9


def make_policy(tmp_path: Path, **overrides: object) -> StoragePolicy:
    fields = {
        "hot_root": tmp_path / "hot",
        "archive_root": tmp_path / "mnt" / "archive",
        "archive_mount": tmp_path / "mnt",
        "free_space_floor": 30 * GB,
    }
    return StoragePolicy(**{**fields, **overrides})


def test_defaults_when_default_config_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(policy_module, "DEFAULT_CONFIG_PATH", tmp_path / "absent.toml")

    policy = load_policy()

    assert policy.hot_root == Path.home() / ".local/share/reconstruct-anything"
    assert policy.archive_root == Path("/mnt/storage/reconstruct-anything")
    assert policy.archive_mount == Path("/mnt/storage")
    assert policy.free_space_floor == 30 * GB
    assert policy.job_quota is None


def test_overrides_from_config(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        '[storage]\nhot_root = "~/hot"\nfree_space_floor = "50GB"\njob_quota = 2048\n'
        'archive_mount = "/mnt/x"\narchive_root = "/mnt/x/ra"\n',
        encoding="utf-8",
    )

    policy = load_policy(config)

    assert policy.hot_root == Path.home() / "hot"
    assert policy.free_space_floor == 50 * GB
    assert policy.job_quota == 2048
    assert policy.archive_root == Path("/mnt/x/ra")


def test_unknown_key_is_an_error(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text("[storage]\nfloor = 1\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_policy(config)


def test_archive_root_must_be_inside_mount(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="not inside"):
        make_policy(tmp_path, archive_root=tmp_path / "elsewhere")


@pytest.mark.parametrize(
    ("text", "expected"),
    [("30GB", 30 * GB), ("500MiB", 500 * 2**20), ("1.5 gb", 1_500_000_000), ("12", 12)],
)
def test_parse_size(text: str, expected: int) -> None:
    assert parse_size(text) == expected


def test_parse_size_rejects_garbage() -> None:
    with pytest.raises(ValueError, match="not a size"):
        parse_size("lots")


def test_format_bytes() -> None:
    assert format_bytes(12_300_000_000) == "12.3 GB"
    assert format_bytes(512) == "512 B"


def test_allowed_when_enough_headroom(tmp_path: Path) -> None:
    result = check_disk(make_policy(tmp_path), 10 * GB, free_space=lambda _: 100 * GB)

    assert result.allowed
    assert (result.free_now, result.free_after, result.floor) == (100 * GB, 90 * GB, 30 * GB)


def test_refused_below_floor_with_reason(tmp_path: Path) -> None:
    result = check_disk(make_policy(tmp_path), 75 * GB, free_space=lambda _: 100 * GB)
    assert not result.allowed
    assert "would leave 25.0 GB free, below the 30.0 GB floor" in result.reason


def test_refused_over_quota(tmp_path: Path) -> None:
    policy = make_policy(tmp_path, job_quota=20 * GB)

    result = check_disk(policy, 5 * GB, job_bytes=18 * GB, free_space=lambda _: 500 * GB)

    assert not result.allowed
    assert "23.0 GB" in result.reason and "20.0 GB per-job quota" in result.reason
    assert (result.quota, result.job_bytes) == (20 * GB, 18 * GB)


def test_quota_ignored_when_unset(tmp_path: Path) -> None:
    result = check_disk(make_policy(tmp_path), GB, job_bytes=10**12, free_space=lambda _: 500 * GB)

    assert result.allowed


def test_default_free_space_uses_nearest_existing_parent(tmp_path: Path) -> None:
    result = check_disk(make_policy(tmp_path), 0)

    assert result.free_now > 0


def test_unmounted_archive_is_unavailable_and_untouched(tmp_path: Path) -> None:
    policy = make_policy(tmp_path)
    (tmp_path / "mnt").mkdir()

    status = archive_status(policy)

    assert not status.available
    assert "not mounted" in status.reason
    assert not policy.archive_root.exists()


def test_mounted_archive_is_available(tmp_path: Path) -> None:
    (tmp_path / "mnt").mkdir()
    policy = make_policy(tmp_path)

    status = archive_status(policy, is_mount=lambda p: p == policy.archive_mount)

    assert status.available
    assert not policy.archive_root.exists()


def test_mounted_but_missing_mount_point_is_unavailable(tmp_path: Path) -> None:
    policy = make_policy(tmp_path)

    status = archive_status(policy, is_mount=lambda _: True)

    assert not status.available
    assert "mount point" in status.reason and "missing" in status.reason


def test_regular_file_in_archive_path_is_unavailable(tmp_path: Path) -> None:
    (tmp_path / "mnt").mkdir()
    (tmp_path / "mnt" / "archive").write_text("not a dir", encoding="utf-8")
    policy = make_policy(tmp_path)

    status = archive_status(policy, is_mount=lambda _: True)

    assert not status.available
    assert "not a directory" in status.reason


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_policy(tmp_path / "absent.toml")


def test_other_tables_are_ignored(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text('[engine]\nanything = 1\n[storage]\njob_quota = "1GB"\n', encoding="utf-8")

    assert load_policy(config).job_quota == GB


def test_relative_path_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="absolute"):
        make_policy(tmp_path, hot_root=Path("relative/hot"))


def test_negative_and_unknown_unit_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        parse_size(-1)
    with pytest.raises(ValueError, match="unknown size unit"):
        parse_size("30XB")
    with pytest.raises(ValidationError):
        make_policy(tmp_path, free_space_floor=-1)


def test_negative_estimate_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="negative"):
        check_disk(make_policy(tmp_path), -1, free_space=lambda _: GB)


def test_hot_root_not_yet_existing_uses_free_space_source(tmp_path: Path) -> None:
    policy = make_policy(tmp_path)
    assert not policy.hot_root.exists()
    seen: list[Path] = []

    def free(path: Path) -> int:
        seen.append(path)
        return 100 * GB

    assert check_disk(policy, GB, free_space=free).allowed
    assert seen == [policy.hot_root]


def test_both_refusal_reasons_reported(tmp_path: Path) -> None:
    policy = make_policy(tmp_path, job_quota=GB)

    result = check_disk(policy, 80 * GB, job_bytes=GB, free_space=lambda _: 100 * GB)

    assert not result.allowed
    assert "floor" in result.reason and "quota" in result.reason
