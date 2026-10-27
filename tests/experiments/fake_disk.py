"""A free-space probe for runner tests: `fake_disk:free`, importable by the supervisor too.

Reads the free bytes from the file named by FAKE_FREE_FILE. With FAKE_FREE_RAISE_UNLESS_PID
set, it raises in every process but that one, to make the supervisor fail mid-run.
"""

import os
from pathlib import Path


def free(path: Path) -> int:
    only = os.environ.get("FAKE_FREE_RAISE_UNLESS_PID")
    if only and str(os.getpid()) != only:
        raise RuntimeError("fake free-space probe failing on purpose")
    return int(Path(os.environ["FAKE_FREE_FILE"]).read_text())
