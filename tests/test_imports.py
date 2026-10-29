import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "reconstruct_anything.capture.masking",
        "reconstruct_anything.evaluation.reprojection",
        "reconstruct_anything.evaluation",
        "reconstruct_anything.experiments.service",
        "reconstruct_anything.mcp.tools_capture",
    ],
)
def test_each_module_imports_first_in_a_fresh_interpreter(module: str) -> None:
    done = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True, timeout=120
    )

    assert done.returncode == 0, done.stderr
