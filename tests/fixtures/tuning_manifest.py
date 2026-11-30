"""Synthetic tuning manifests for tests that do not build a package."""

from reconstruct_anything.tuning.knobs import knob
from reconstruct_anything.tuning.package import KnobInfo, Manifest


def make_manifest(ids: tuple[str, ...], *, engine="meshroom", stopping_point="dense-cloud", n=1):
    infos = tuple(
        KnobInfo(
            knob=i,
            stock=2.0,
            minimum=knob(i).minimum,
            maximum=knob(i).maximum,
            histogram=(),
        )
        for i in ids
    )
    return Manifest(
        digest=f"digest-{n}",
        experiment=n,
        engine=engine,
        stopping_point=stopping_point,
        kind="points",
        items_full=10,
        items_shown=10,
        thinned=False,
        notes=(),
        knobs=infos,
        arrays=(),
    )
