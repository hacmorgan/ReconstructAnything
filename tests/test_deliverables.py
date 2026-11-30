import dataclasses
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from two_objects import (
    A_SIZE,
    B_SIZE,
    CELLS_ACROSS,
    YAW_DEG,
    box_corners,
    contained,
    two_objects,
    write_box_meshes,
)

from reconstruct_anything import deliverables
from reconstruct_anything.alicevision import read_obj, read_ply_points
from reconstruct_anything.deliverables import (
    DELIVERABLES,
    CutParams,
    DeliverableError,
    Source,
    check_deliverables,
    cut_deliverables,
    deliverables_dir,
    find_gap,
    plan_units,
    target_boxes,
)
from reconstruct_anything.evaluation.dense_cloud import write_ply
from reconstruct_anything.job import Job
from reconstruct_anything.storage import job_usage

FLOOR_CUT = 0.01
PARAMS = CutParams(cells_across=CELLS_ACROSS)


@pytest.fixture
def job(tmp_path: Path) -> Job:
    capture = tmp_path / "capture"
    capture.mkdir()
    return Job.create(tmp_path / "jobs", prompt="Two boxes", data_path=capture)


def _cloud(job: Job, scene, name: str = "cloud.ply") -> Path:
    path = job.paths.root / "experiments" / "3" / "evaluation" / name
    write_ply(path, scene.points, scene.colors)
    return path


def _cut(job: Job, scene, sources, targets=("object",), **params):
    return cut_deliverables(
        job,
        scene.frame,
        sources,
        targets,
        CutParams(**{"cells_across": CELLS_ACROSS, **params}),
        reason="deliver the objects",
    )


def _expected(scene, label: int) -> np.ndarray:
    return (scene.labels == label) & (scene.points[:, 2] > FLOOR_CUT)


def _colours_of(path: Path) -> np.ndarray:
    return read_ply_points(path).colors


# --- the plan-view line ---------------------------------------------------------------------


def test_overlapping_boxes_of_separable_footprints_are_split_by_a_line_through_the_gap():
    scene = two_objects(gap=0.1)
    boxes = target_boxes(scene.frame, PARAMS)
    assert boxes["object"].plan_overlaps(boxes[1])
    local = scene.points @ np.array(scene.frame.axes).T

    units = plan_units(scene.frame, ("object", 1), local, scene.points[:, 2], PARAMS)

    assert [u.label for u in units] == ["object", "neighbour-1"]
    (line, _), *_ = units[0].lines
    assert (line.first, line.second) == ("object", "neighbour-1")
    assert line.angle_deg == pytest.approx(YAW_DEG, abs=0.5)
    # Through the middle of the gap between A's front face (0.3 along the yaw) and B's back.
    assert line.offset == pytest.approx(A_SIZE[0] / 2 + 0.05, abs=0.01)
    # Measured on plan cells (about 0.01 here), so never wider than the real gap.
    assert 0.1 - 3 * 0.0102 <= line.gap <= 0.1


@pytest.mark.parametrize("sampled", [True, False])
def test_a_neighbour_whose_box_is_inside_the_objects_is_still_separated(job: Job, sampled):
    scene = contained()
    if not sampled:  # no sparse sample to say whose points are whose: the inner box decides
        (n,) = scene.frame.neighbours
        frame = scene.frame.model_copy(
            update={"neighbours": (n.model_copy(update={"sample": ()}),)}
        )
        scene = dataclasses.replace(scene, frame=frame)
    boxes = target_boxes(scene.frame, PARAMS)
    inside = (boxes[1].low[:2] >= boxes["object"].low[:2]).all() and (
        boxes[1].high[:2] <= boxes["object"].high[:2]
    ).all()
    assert inside

    cloud = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))
    recorded = _cut(job, scene, [cloud], ("object", 1))

    by_label = {d.label: d for d in recorded.deliverables}
    assert set(by_label) == {"object", "neighbour-1"}
    assert by_label["object"].method == "line"
    for label, colour, expected in (("object", 1, 220), ("neighbour-1", 2, 40)):
        colours = _colours_of(by_label[label].files[0].resolve(job))
        assert len(colours) == _expected(scene, colour).sum()
        assert set(map(int, colours[:, 0])) == {expected}


def test_the_line_is_deterministic():
    scene = two_objects(gap=0.1)
    local = scene.points @ np.array(scene.frame.axes).T
    first = plan_units(scene.frame, ["object"], local, scene.points[:, 2], PARAMS)[0]
    again = plan_units(scene.frame, ["object"], local, scene.points[:, 2], PARAMS)[0]
    assert first.lines and first.lines[0][0] == again.lines[0][0]


def test_a_tie_goes_to_the_lowest_angle_even_across_zero(monkeypatch):
    searched: list[np.ndarray] = []

    def flat(a, b, shared, angles_deg):
        searched.append(np.array(angles_deg))
        return (1.0, 0.0, float(angles_deg[0]))  # every direction as good as any other

    monkeypatch.setattr(deliverables, "_widest", flat)
    a, b = np.zeros((5, 2)), np.full((5, 2), 1.0)

    gap = find_gap(a, b, np.empty((0, 2)), cell=0.1, params=CutParams(min_cell_points=1))

    coarse, fine = searched
    assert (np.diff(coarse) > 0).all() and (np.diff(fine) > 0).all()
    # The refinement around 0 degrees wraps to 359.x, searched after 0.0, 0.05, ...
    assert fine[0] == 0.0 and fine[-1] > 359
    assert gap is not None and gap.angle_deg == 0.0


def test_the_gap_is_measured_conservatively_for_the_grid():
    params = CutParams(min_cell_points=1, min_cell_share=0)
    cell = 0.1
    # Footprints 1.0 apart along x: a strip of 1.0 between cell centres at 0 degrees.
    a = np.array([[0.05, y] for y in np.arange(0.05, 1, 0.1)])
    b = a + [1.0, 0.0]
    gap = find_gap(a, b, np.empty((0, 2)), cell=cell, params=params)
    assert gap is not None and gap.angle_deg == 0.0
    assert gap.width == pytest.approx(1.0 - cell)
    narrow = find_gap(a, a + [0.2, 0.0], np.empty((0, 2)), cell=cell, params=params)
    assert narrow is not None and narrow.width == pytest.approx(0.1)
    # Neighbouring cells join one component, which neither footprint can claim alone.
    assert find_gap(a, a + [0.1, 0.0], np.empty((0, 2)), cell=cell, params=params) is None


def test_no_gap_without_a_footprint_on_each_side():
    params = CutParams()
    some = np.array([[0.0, 0.0]] * 5)
    assert find_gap(some, np.empty((0, 2)), np.empty((0, 2)), cell=0.01, params=params) is None
    # B's footprint surrounds A's: no line puts them on opposite sides.
    ring = np.array([[np.cos(t), np.sin(t)] for t in np.linspace(0, 2 * np.pi, 400)])
    centre = np.repeat(np.array([[0.0, 0.0]]), 5, axis=0)
    assert (
        find_gap(centre, np.repeat(ring, 3, 0), np.empty((0, 2)), cell=0.01, params=params) is None
    )


# --- cutting clouds -------------------------------------------------------------------------


def test_close_objects_are_cut_apart_with_the_floor_removed(job: Job):
    scene = two_objects(gap=0.1)
    cloud = _cloud(job, scene)

    recorded = _cut(job, scene, [Source(3, "fused_dense_cloud", "meshroom", cloud)], ("object", 1))

    by_label = {d.label: d for d in recorded.deliverables}
    assert set(by_label) == {"object", "neighbour-1"}
    for label, colour, expected in (("object", 1, 220), ("neighbour-1", 2, 40)):
        deliverable = by_label[label]
        assert deliverable.method == "line" and len(deliverable.lines) == 1
        (cut,) = deliverable.files
        colours = _colours_of(cut.resolve(job))
        assert len(colours) == _expected(scene, colour).sum()
        assert set(map(int, colours[:, 0])) == {expected}  # only its own points, no floor
    a = by_label["object"].files[0]
    # The yawed box's extent along the frame's axes; heights above the floor.
    yaw = np.radians(YAW_DEG)
    depth = A_SIZE[0] * np.cos(yaw) + A_SIZE[1] * np.sin(yaw)
    assert a.dimensions[0] == pytest.approx(depth, abs=0.03)
    assert a.top_above_floor == pytest.approx(A_SIZE[2], abs=0.01)
    assert by_label["neighbour-1"].files[0].top_above_floor == pytest.approx(B_SIZE[2], abs=0.01)


def test_apart_objects_are_box_crops(job: Job):
    scene = two_objects(gap=1.2)
    boxes = target_boxes(scene.frame, PARAMS)
    assert not boxes["object"].plan_overlaps(boxes[1])

    recorded = _cut(job, scene, [Source(3, "dense_cloud", "openmvs", _cloud(job, scene))])

    (deliverable,) = recorded.deliverables
    assert (deliverable.label, deliverable.method, deliverable.lines) == ("object", "box", ())
    assert len(_colours_of(deliverable.files[0].resolve(job))) == _expected(scene, 1).sum()


def test_touching_objects_are_delivered_together_and_say_so(job: Job):
    scene = two_objects(gap=0.0)

    cloud = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))
    recorded = _cut(job, scene, [cloud], ("object", 1))

    (deliverable,) = recorded.deliverables
    assert deliverable.label == "object+neighbour-1"
    assert deliverable.method == "combined" and deliverable.targets == ("object", 1)
    assert any("touch" in n for n in deliverable.notes)
    expected = _expected(scene, 1) | _expected(scene, 2)
    assert len(_colours_of(deliverable.files[0].resolve(job))) == expected.sum()


def test_a_touching_neighbour_not_asked_for_stays_out_of_the_cut_but_is_noted(job: Job):
    scene = two_objects(gap=0.0)

    recorded = _cut(job, scene, [Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))])

    (deliverable,) = recorded.deliverables
    assert (deliverable.label, deliverable.method) == ("object", "box")
    (note,) = deliverable.notes
    assert note.startswith("object and neighbour-1 touch")
    assert note.endswith("what of neighbour-1 is inside object's box stays in its cut")
    colours = _colours_of(deliverable.files[0].resolve(job))
    assert (colours[:, 0] == 220).sum() == _expected(scene, 1).sum()


# --- cutting meshes -------------------------------------------------------------------------


def test_a_textured_meshroom_mesh_is_cut_in_the_sfm_frame_with_uvs_and_an_opaque_mtl(job: Job):
    scene = two_objects(gap=0.1)
    folder = job.paths.root / "cache" / "Texturing" / ("d" * 40)
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 10, 10)).save(folder / "texture_1001.png")
    Image.new("RGB", (8, 8), (10, 10, 200)).save(folder / "other_texture.png")
    obj = folder / "texturedMesh.obj"
    write_box_meshes(obj, scene, lift=0.02, meshroom=True, texture="texture_1001.png")
    cloud = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))

    # The cloud's points place the line; the mesh's eight corners alone could not.
    recorded = _cut(job, scene, [cloud, Source(4, "textured_mesh", "meshroom", obj)])

    deliverable = recorded.deliverables[0]
    assert deliverable.method == "line"
    _, cut = deliverable.files
    assert (cut.role, cut.engine, cut.experiment, cut.faces) == ("textured_mesh", "meshroom", 4, 12)
    mesh = read_obj(cut.resolve(job), frame="sfm")
    assert len(mesh.vertices) == 8 and mesh.uvs is not None and mesh.materials == ("red_paint",)
    # In the SfM frame: A's corners, not Meshroom's flipped ones.
    assert mesh.vertices[:, 2].min() == pytest.approx(0.02) and mesh.vertices[:, 2].max() > 0.7
    mtl = cut.resolve(job).parent / "texturedMesh.mtl"
    text = mtl.read_text()
    assert "d 1.0" in text and "Tr" not in text and "blue_paint" not in text
    names = {Path(c.path).name for c in cut.companions}
    assert names == {"texturedMesh.mtl", "texture_1001.png"}
    assert cut.top_above_floor == pytest.approx(0.02 + A_SIZE[2], abs=1e-6)
    for preview in (cut.plan_preview, cut.side_preview):
        with Image.open(preview.resolve(job)) as image:
            assert max(image.size) <= CutParams().preview_side


def test_mesh_faces_touching_the_floor_are_dropped(job: Job):
    scene = two_objects(gap=1.2)
    obj = job.paths.root / "cache" / "RefineMesh" / ("e" * 40) / "refined.obj"
    obj.parent.mkdir(parents=True)
    write_box_meshes(obj, scene, lift=0.0, meshroom=False, texture=None)

    recorded = _cut(job, scene, [Source(5, "mesh", "openmvs", obj)])

    (deliverable,) = recorded.deliverables
    (cut,) = deliverable.files
    # Every side face has corners on the floor; only the top's two triangles are kept.
    assert (cut.faces, cut.points) == (2, 4)


def test_a_source_with_nothing_inside_the_cut_is_noted(job: Job):
    scene = two_objects(gap=1.2)
    obj = job.paths.root / "cache" / "RefineMesh" / ("e" * 40) / "refined.obj"
    obj.parent.mkdir(parents=True)
    write_box_meshes(obj, scene, lift=0.0, meshroom=False, texture=None)

    recorded = _cut(job, scene, [Source(5, "mesh", "openmvs", obj)], min_floor_cut=1.0)

    (deliverable,) = recorded.deliverables
    assert deliverable.files == ()
    assert deliverable.notes == ("mesh-openmvs-e5: no faces inside the cut",)


def _flapped_top(path: Path, scene) -> None:
    """A's top as two triangles, and a flap of two more 0.1 under it inside A, which the
    cloud (on A's surface) does not reach."""
    corners = box_corners(A_SIZE, scene.a_centre, 0.0)
    top = corners[[1, 3, 7, 5]]
    centre = top.mean(axis=0)
    flap = centre + (top - centre) * 0.2 - np.array([0.0, 0.0, 0.1])
    verts = np.concatenate([top, flap])
    faces = [(1, 2, 3), (1, 3, 4), (5, 6, 7), (5, 7, 8)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
        + "".join(f"f {a} {b} {c}\n" for a, b, c in faces)
    )


def test_cut_drops_faces_far_from_the_cloud(job: Job):
    scene = two_objects(gap=1.2)
    cloud = _cloud(job, scene, "scene_dense.ply")
    obj = job.paths.root / "cache" / "RefineMesh" / ("e" * 40) / "refined.obj"
    _flapped_top(obj, scene)
    mesh = Source(5, "mesh", "openmvs", obj, reference=cloud)
    dense = Source(5, "dense_cloud", "openmvs", cloud)

    recorded = _cut(job, scene, [dense, mesh], max_cloud_distance=0.02)

    (deliverable,) = recorded.deliverables
    cloud_cut, mesh_cut = deliverable.files
    assert mesh_cut.faces == 2 and mesh_cut.points == 4
    assert read_obj(mesh_cut.resolve(job), frame="sfm").vertices[:, 2].min() > 0.69
    # Clouds are not filtered by the distance.
    assert cloud_cut.points == int(_expected(scene, 1).sum())
    assert recorded.params.max_cloud_distance == 0.02
    (_, mesh_ref) = recorded.sources
    assert mesh_ref.reference is not None and mesh_ref.reference.role == "dense_cloud"
    assert mesh_ref.reference.path.endswith("scene_dense.ply")
    assert any("2 of 4 faces" in n for n in recorded.notes)
    assert check_deliverables(job, recorded) == ()


def test_cut_without_distance_is_unchanged(job: Job):
    scene = two_objects(gap=1.2)
    cloud = _cloud(job, scene, "scene_dense.ply")
    obj = job.paths.root / "cache" / "RefineMesh" / ("e" * 40) / "refined.obj"
    _flapped_top(obj, scene)

    recorded = _cut(job, scene, [Source(5, "mesh", "openmvs", obj, reference=cloud)])

    (cut,) = recorded.deliverables[0].files
    assert cut.faces == 4
    assert recorded.params.max_cloud_distance is None and recorded.sources[0].reference is None


def test_a_distance_needs_each_meshs_reference_cloud(job: Job):
    scene = two_objects(gap=1.2)
    obj = job.paths.root / "cache" / "RefineMesh" / ("e" * 40) / "refined.obj"
    _flapped_top(obj, scene)
    with pytest.raises(DeliverableError, match="reference cloud"):
        _cut(job, scene, [Source(5, "mesh", "openmvs", obj)], max_cloud_distance=0.02)


def test_old_deliverable_sets_without_the_new_fields_still_load(job: Job):
    scene = two_objects(gap=0.1)
    recorded = _cut(job, scene, [Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))])
    data = recorded.model_dump(mode="json")
    del data["tuning_commit"]
    del data["params"]["max_cloud_distance"]
    for source in data["sources"]:
        del source["reference"]

    old = type(recorded).model_validate(data)

    assert old.tuning_commit is None and old.params.max_cloud_distance is None


def test_a_cut_records_its_tuning_commit(job: Job):
    scene = two_objects(gap=0.1)
    source = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))
    recorded = cut_deliverables(
        job, scene.frame, [source], ("object",), PARAMS, tuning_commit=7, reason="r"
    )
    assert recorded.tuning_commit == 7 and DELIVERABLES.load(job, 1).tuning_commit == 7


# --- recording, retention -------------------------------------------------------------------


def test_cuts_are_written_once_recorded_and_counted_in_disk_usage(job: Job):
    scene = two_objects(gap=0.1)
    source = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))

    first = _cut(job, scene, [source])
    second = _cut(job, scene, [source])

    assert (first.version, second.version) == (1, 2)
    assert first.folder == "deliverables/1" and second.folder == "deliverables/2"
    assert DELIVERABLES.load(job, 1) == first
    assert job.ledger.entries()[-1].action == "deliverables.recorded"
    assert job.ledger.entries()[-1].reason == "deliver the objects"
    assert not list((deliverables_dir(job.paths) / ".staging").iterdir())
    assert check_deliverables(job, first) == ()
    assert job_usage(job.paths).deliverables > 0
    assert (job.paths.root / first.overview.path).is_file()


def test_the_cuts_outlive_their_source(job: Job):
    scene = two_objects(gap=0.1)
    cloud = _cloud(job, scene)
    recorded = _cut(job, scene, [Source(3, "fused_dense_cloud", "meshroom", cloud)])

    cloud.unlink()

    problems = check_deliverables(job, recorded)
    assert len(problems) == 1 and problems[0].startswith("source ")
    assert recorded.deliverables[0].files[0].problem(job) is None


def test_unknown_targets_and_missing_sources_are_refused(job: Job):
    scene = two_objects(gap=0.1)
    cloud = _cloud(job, scene)
    with pytest.raises(DeliverableError, match="not in object frame 1; its targets: object, 1"):
        _cut(job, scene, [Source(3, "fused_dense_cloud", "meshroom", cloud)], ("object", 7))
    with pytest.raises(DeliverableError, match="is missing"):
        _cut(job, scene, [Source(3, "dense_cloud", "openmvs", cloud.with_name("gone.ply"))])


def test_a_texture_too_large_to_sample_leaves_the_preview_shaded(job: Job, monkeypatch):
    scene = two_objects(gap=1.2)
    folder = job.paths.root / "cache" / "TextureMesh" / ("f" * 40)
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 10, 10)).save(folder / "texture.png")
    obj = folder / "textured.obj"
    write_box_meshes(obj, scene, lift=0.02, meshroom=False, texture="texture.png")

    def bomb(path: Path):
        raise Image.DecompressionBombError(f"{path}: 268435456 pixels")

    monkeypatch.setattr(deliverables, "read_texture", bomb)

    recorded = _cut(job, scene, [Source(6, "textured_mesh", "openmvs", obj)])

    (cut,) = recorded.deliverables[0].files
    assert cut.faces == 12 and {Path(c.path).name for c in cut.companions} == {
        "textured.mtl",
        "texture.png",
    }


def _textured(job: Job, scene, node: str, **options) -> Path:
    folder = job.paths.root / "cache" / node / ("a" * 40)
    folder.mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 10, 10)).save(folder / "texture_1001.png")
    Image.new("RGB", (8, 8), (10, 10, 200)).save(folder / "other_texture.png")
    obj = folder / "mesh.obj"
    write_box_meshes(obj, scene, lift=0.02, texture="texture_1001.png", **options)
    return obj


def test_two_targets_textured_meshes_are_split_by_the_line(job: Job):
    scene = two_objects(gap=0.1)
    obj = _textured(job, scene, "Texturing", meshroom=True)
    cloud = Source(3, "fused_dense_cloud", "meshroom", _cloud(job, scene))

    recorded = _cut(job, scene, [cloud, Source(4, "textured_mesh", "meshroom", obj)], ("object", 1))

    by_label = {d.label: d.files[1] for d in recorded.deliverables}
    for label, material, top in (
        ("object", "red_paint", A_SIZE[2]),
        ("neighbour-1", "blue_paint", B_SIZE[2]),
    ):
        cut = by_label[label]
        assert cut.faces == 12
        mesh = read_obj(cut.resolve(job), frame="sfm")
        assert mesh.materials == (material,)
        assert mesh.vertices[:, 2].max() == pytest.approx(0.02 + top)
    texture = by_label["neighbour-1"].resolve(job).parent / "other_texture.png"
    # Hard-linked, not copied.
    assert texture.stat().st_ino == (obj.parent / "other_texture.png").stat().st_ino
    assert by_label["object"].resolve(job).read_text().startswith("# SfM frame")


@pytest.mark.parametrize(
    "spoil, why",
    [
        (lambda folder: (folder / "mesh.mtl").unlink(), "cannot be read"),
        (lambda folder: (folder / "texture_1001.png").unlink(), "is missing"),
        (
            lambda folder: (folder / "mesh.mtl").write_text(
                "newmtl red_paint\nmap_Kd ../../../../etc/passwd\n"
            ),
            "outside its folder",
        ),
    ],
)
def test_unusable_materials_leave_an_untextured_cut_and_a_note(job: Job, spoil, why):
    scene = two_objects(gap=1.2)
    obj = _textured(job, scene, "TextureMesh", meshroom=False)
    spoil(obj.parent)

    recorded = _cut(job, scene, [Source(6, "textured_mesh", "openmvs", obj)])

    (deliverable,) = recorded.deliverables
    (cut,) = deliverable.files
    assert cut.companions == () and cut.path.endswith("textured_mesh-openmvs-e6.obj")
    assert read_obj(cut.resolve(job), frame="sfm").faces.shape == (12, 3)
    (note,) = deliverable.notes
    assert note.startswith("textured_mesh-openmvs-e6: cut untextured") and why in note


def test_the_cut_mtl_drops_transparency_maps_and_faces_before_any_material(job: Job):
    scene = two_objects(gap=1.2)
    obj = _textured(job, scene, "TextureMesh", meshroom=False)
    mtl = obj.parent / "mesh.mtl"
    mtl.write_text(
        mtl.read_text().replace(
            "map_Kd texture_1001.png", "map_Kd -s 1 1 texture_1001.png\nmap_d texture_1001.png"
        )
    )
    # Two faces before the first usemtl.
    lines = obj.read_text().splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("usemtl"))
    faces = [line for line in lines if line.startswith("f ")][:2]
    obj.write_text("\n".join(lines[:first] + faces + lines[first:]) + "\n")

    recorded = _cut(job, scene, [Source(6, "textured_mesh", "openmvs", obj)])

    (cut,) = recorded.deliverables[0].files
    text = (cut.resolve(job).parent / "mesh.mtl").read_text()
    assert "map_d" not in text and "map_Kd -s 1 1 texture_1001.png" in text
    assert "newmtl red_paint" in text and "blue_paint" not in text
