"""Renderer bookkeeping that needs no GPU: a fake context stands in for EGL."""

import pytest

from reconstruct_anything.render.renderer import Renderer


class BrokenContext:
    def __init__(self) -> None:
        self.released = False

    def program(self, **_: str) -> None:
        raise RuntimeError("shader compile failed")

    def release(self) -> None:
        self.released = True


def test_a_failed_setup_releases_the_context() -> None:
    context = BrokenContext()

    with pytest.raises(RuntimeError, match="shader compile failed"):
        Renderer(lambda: context)  # type: ignore[arg-type, return-value]

    assert context.released
