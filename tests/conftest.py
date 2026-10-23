import os

import pytest

GATED_MARKERS = ("engine", "gpu")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RA_ENGINE_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="needs the engine/GPU on enzo; set RA_ENGINE_TESTS=1")
    for item in items:
        if any(item.get_closest_marker(name) for name in GATED_MARKERS):
            item.add_marker(skip)
