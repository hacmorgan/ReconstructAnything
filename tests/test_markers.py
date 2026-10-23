import os

import pytest

ENGINE_TESTS_ENABLED = os.environ.get("RA_ENGINE_TESTS") == "1"


def test_unmarked_test_always_runs() -> None:
    assert True


@pytest.mark.engine
def test_engine_marked_test_runs_only_when_enabled() -> None:
    assert ENGINE_TESTS_ENABLED


@pytest.mark.gpu
def test_gpu_marked_test_runs_only_when_enabled() -> None:
    assert ENGINE_TESTS_ENABLED
