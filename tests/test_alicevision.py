import struct
from pathlib import Path

import pytest

from reconstruct_anything.alicevision import OutputFormatError, read_ply_view_counts

HEADER = (
    "ply\nformat binary_little_endian 1.0\nelement vertex {n}\n"
    "property float x\nproperty float y\nproperty float z\n"
    "property uchar red\nproperty uchar green\nproperty uchar blue\n"
    "property list uchar uint view_indices\nproperty list uchar float view_weights\n"
    "end_header\n"
)


def _vertex(views: int) -> bytes:
    body = struct.pack("<fffBBB", 1.0, 2.0, 3.0, 10, 20, 30)
    body += struct.pack("<B", views) + struct.pack(f"<{views}I", *range(views))
    body += struct.pack("<B", views) + struct.pack(f"<{views}f", *([0.5] * views))
    return body


def test_read_ply_view_counts(tmp_path: Path) -> None:
    path = tmp_path / "scene_dense.ply"
    path.write_bytes(HEADER.format(n=3).encode() + b"".join(_vertex(k) for k in (1, 4, 2)))

    counts = read_ply_view_counts(path)

    assert counts.tolist() == [1, 4, 2]
    assert counts.dtype == "int32"


def test_read_ply_view_counts_refuses_a_ply_without_lists(tmp_path: Path) -> None:
    path = tmp_path / "plain.ply"
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        "property float x\nproperty float y\nproperty float z\nend_header\n"
    )
    path.write_bytes(header.encode() + struct.pack("<fff", 0, 0, 0))

    with pytest.raises(OutputFormatError, match="plain.ply"):
        read_ply_view_counts(path)
