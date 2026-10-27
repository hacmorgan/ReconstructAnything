import os
from pathlib import Path

from reconstruct_anything.capture._files import publish_new, write_atomic, write_tmp


def test_temp_files_are_unique_per_writer(tmp_path: Path) -> None:
    target = tmp_path / "out.json"

    first = write_tmp(target, b"first")
    second = write_tmp(target, b"second")

    assert first != second
    assert (first.read_bytes(), second.read_bytes()) == (b"first", b"second")
    assert first.name.startswith(".out.json.") and first.suffix == ".tmp"


def test_existing_temp_name_or_link_is_never_written_through(tmp_path: Path) -> None:
    victim = tmp_path / "source.jpg"
    victim.write_bytes(b"precious")
    target = tmp_path / "copy.jpg"
    os.link(victim, tmp_path / ".copy.jpg.tmp")

    write_atomic(target, b"new")

    assert victim.read_bytes() == b"precious"
    assert target.read_bytes() == b"new"


def test_publish_new_leaves_no_temp_behind(tmp_path: Path) -> None:
    target = tmp_path / "a.jpg"
    publish_new(target, b"x")

    assert [p.name for p in tmp_path.iterdir()] == ["a.jpg"]
