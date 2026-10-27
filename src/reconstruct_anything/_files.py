"""Crash-safe file writes that never write through an existing file or link.

Temporary files get unique names (`.<name>.<random>.tmp`, created O_EXCL), so concurrent
writers never share one, and a leftover temp or a link planted at a temp name is never opened.
"""

import os
import tempfile
from collections.abc import Iterable
from pathlib import Path


def write_tmp(path: Path, data: bytes) -> Path:
    """Write `data`, fsynced, to a new temporary file beside `path` and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        os.unlink(name)
        raise
    return Path(name)


def write_atomic(path: Path, data: bytes) -> None:
    os.replace(write_tmp(path, data), path)


def publish_new(path: Path, data: bytes) -> None:
    """Create `path` holding `data`; FileExistsError, with nothing changed, if it exists."""
    tmp = write_tmp(path, data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def sweep_temp_files(folders: Iterable[Path]) -> list[Path]:
    """Delete leftover `.*.tmp` files under `folders`; only safe while holding the job lock."""
    swept = []
    for folder in folders:
        if folder.is_dir():
            for path in folder.rglob(".*.tmp"):
                if path.is_file() or path.is_symlink():
                    path.unlink()
                    swept.append(path)
    return swept
