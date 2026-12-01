# Object Frame Loose Parts and Dense Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use devtools:subagent-driven-development (recommended) or devtools:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The Object Frame takes in small fragments that are evidently part of the object (A).
After a dense run, a check proposes a grown frame when the dense cloud runs out through a face
(B).

**Architecture:** A is a new step in `derive_object_frame`, beside the supports rule, recorded on
`FrameGeometry.loose_parts` with a note. B is a pure check in a new
`object_frame/dense_check.py`. A store function records its proposal as an adjusted frame
version, with no duplicates. Evidence records the check's result. The MCP evidence collection
runs the check on the run's dense cloud (Meshroom: the fused cloud; OpenMVS: its dense cloud),
against the frame that bounded the run.

**Tech Stack:** Python 3.12, numpy, pydantic, pytest; uv.

**Spec:** `docs/devtools/specs/2026-11-30-frame-loose-parts-design.md` (approved 2026-12-01).

## Global Constraints

- Nothing is accepted automatically. B only records a proposed version; the agent accepts it or
  adjusts it with the existing tools. Nothing re-runs automatically.
- B never shrinks a box, and skips the floor (`bottom`) face.
- B's threshold: a face is flagged when the points beyond it number at least 2% of the points
  in the band inside that face, and at least 50. The values are recorded in the result.
- A's thresholds reuse the existing `FrameParams` fields `min_cluster_points` (30), `aim_points`
  (5) and `support_share` (0.8). Add no new `FrameParams` field.
- Frame documents and evidence documents written before this change must still load (new
  fields have defaults).
- Never put the user's photos or data into test fixtures. Synthetic scenes only
  (`tests/fixtures/synthetic_scene.py`).
- Prose (docstrings, notes, commit messages) in plain English, per the user's CLAUDE.md.

## Review Focus

1. A dense cloud with clutter beyond a side face that does not link to the object (a floor
   blob, a second object). Expected: no proposal. Test in Task 2.
2. Collecting the same experiment's evidence twice (`refresh=true`). Expected: one proposed
   version, reused, not a new one each time. Test in Task 3.
3. A run with no frame of its own solve: unbounded, no accepted frame, or another solve's
   frame. Expected: no check, no error, evidence collected as before. Test in Task 4.
4. A dense cloud of many millions of points. Expected: the check samples evenly down to a
   ceiling and stays quick. Test in Task 2 (monkeypatched ceiling).
5. Small fragments wholly inside the box (the euphonium has five). Expected: taken in without
   moving any face, and the note does not claim a face moved. Test in Task 1.

---

### Task 1: Loose parts during derivation (A)

**Goal:** A small cluster in the object's footprint that touches its padded box joins the
object, moves the faces it pokes past, and is reported.

**Files:**
- Modify: `src/reconstruct_anything/evaluation/object_frame/derive.py`
- Modify: `src/reconstruct_anything/evaluation/object_frame/model.py`
- Modify: `docs/devtools/specs/2026-10-23-reconstruct-anything-design.md` (section 3.5.1: one
  paragraph on loose parts)
- Test: `tests/evaluation/test_object_frame.py`

**Interfaces:**
- Produces: `FrameGeometry.loose_parts: tuple[Cluster, ...] = ()` (in the frame axes, like
  `supports`); `NoteKind` gains `"loose_parts"`.

The rule, applied after supports and near-floor parts:

1. Compute the box exactly as today (the "provisional box").
2. A cluster qualifies when all of these hold:
   - it has fewer than `min_cluster_points` points and at least `aim_points`;
   - at least `support_share` of its points lie inside the object's own footprint (its trimmed
     x/y bounds), grown by one link;
   - the distance from its nearest point to the provisional box is at most one link.
3. If any cluster qualifies, the qualifying clusters' points join the object's own points.
   Faces (top and sides) then come from the joined set. The box is recomputed with the same
   trimming, padding and floor reach as today. Loose parts are never neighbours.

Add a private `_loose_parts(...) -> list[int]` beside `_supports` that returns the qualifying
labels. Keep `derive_object_frame` readable: if you need to, split the box computation into a
helper called twice rather than inlining it.

Note (one `Note`, kind `loose_parts`, `warn=False`), when `loose_parts` is not empty:
- Always: `took in {n} small fragment(s) ({points} points)`.
- If the final box is larger than the provisional box on some faces, append
  `; the {faces} face(s) moved out to reach them: a shiny or thin part?`. Here `{faces}` lists
  face names in `FACES` order, joined with " and ".
- To know which faces moved, record `FrameGeometry.loose_faces: tuple[Face, ...] = ()` at
  derivation, and use it in `notes()`.

- [ ] **Step 1: Write the failing tests.** Add a helper `_with_fragment(scene, frame, *, up_links, side_links, points=20)`. It returns the scene's points plus a fragment: a cube 0.5 link across, centred at the base frame's own top (`frame.object.high[2]`) plus `up_links` links, offset sideways by `side_links` links along frame `y`. Here `link = frame.params.link * frame.convergence.ring_radius`, and the fragment is built in frame-local coordinates and mapped back with `frame.axes`.

```python
def test_a_fragment_above_the_object_in_its_footprint_is_taken_in() -> None:
    scene = synthetic_scene()
    base = _derive(scene)
    link = base.params.link * base.convergence.ring_radius
    top = base.box_top_above_floor
    points = _with_fragment(scene, base, up_links=2.0, side_links=0.0)
    # Precondition: the fragment is its own cluster and starts inside the padded box.
    frame = derive_object_frame(points, CameraRays.from_cameras(scene.cameras))
    assert len(frame.loose_parts) == 1 and frame.loose_parts[0].points == 20
    assert frame.box_top_above_floor > top + link
    assert frame.loose_faces == ("top",)
    note = next(n for n in frame.notes() if n.kind == "loose_parts")
    assert "1 small fragment(s) (20 points)" in note.text and "top face" in note.text
    assert not frame.neighbours


def test_a_fragment_outside_the_footprint_is_not_taken_in() -> None:
    # side_links puts the whole cube beyond the footprint grown by one link.
    ...  # loose_parts == (), box equal to the base box (np.allclose on centre and half_extents)


def test_a_fragment_far_above_the_box_is_not_taken_in() -> None:
    # up_links=8: more than one link above the provisional box.
    ...  # loose_parts == (), box unchanged


def test_fragments_inside_the_box_join_without_moving_a_face() -> None:
    # A fragment at the body's mid height, inside the box, separated from the body by a gap
    # of more than one link (placed in a hollow, or away from the surface points): it joins.
    ...  # len(loose_parts) == 1, loose_faces == (), note has no "moved out", box unchanged


def test_a_frame_document_without_loose_parts_loads() -> None:
    data = _derive(synthetic_scene()).model_dump(mode="json")
    del data["loose_parts"], data["loose_faces"]
    assert FrameGeometry.model_validate(data).loose_parts == ()
```

Where the synthetic body makes a precondition fail (for example, if the padding is under two
links, so the 2-link fragment is not inside the padded box), pick `up_links` so the fragment
sits between the object's top points and the provisional box top. Assert that precondition in
the test, so the geometry is checked and not assumed.

- [ ] **Step 2: Run them to see them fail.** `uv run pytest tests/evaluation/test_object_frame.py -k "fragment or loose_parts" -q`. Expected: failures on the missing `loose_parts` attribute.
- [ ] **Step 3: Implement** the rule, the fields, the note kind and the note, as above. Add a line on loose parts to step 3 of the `derive.py` module docstring.
- [ ] **Step 4: Run the object-frame tests.** `uv run pytest tests/evaluation/test_object_frame.py -q`. Expected: all pass, including the existing ones; a change to an existing assertion means the rule took in something it should not.
- [ ] **Step 5: Update spec 3.5.1** in the main design doc with one paragraph on the rule, then run `uv run pytest -q && uv run ruff check .`.
- [ ] **Step 6: Commit** following devtools:using-git (commits.md).

### Task 2: The dense-cloud check, pure (B)

**Goal:** Given a frame and a dense cloud, say which faces the cloud runs out through, and by
how far each would have to move.

**Files:**
- Create: `src/reconstruct_anything/evaluation/object_frame/dense_check.py`
- Modify: `src/reconstruct_anything/evaluation/object_frame/__init__.py` (export the new names)
- Test: `tests/evaluation/test_dense_check.py`

**Interfaces:**
- Consumes: `FrameGeometry`, `FACES`, `FaceAdjustment`, `voxel_components`, `MODEL_CONFIG`.
- Produces:
  - `MAX_CHECK_POINTS = 2_000_000`, `SHARE = 0.02`, `MIN_POINTS = 50`, `INNER_BAND = 0.1`.
  - `class FaceCheck(BaseModel)`: `face: Face`, `beyond: int`, `inner: int`, `share: float`,
    `fraction: float | None` (the outward move as a share of the box's extent across the face;
    None when not flagged), `move: float | None` (model units).
  - `class FrameCheck(BaseModel)`: `frame_version: PositiveInt | None`, `cloud: str` (artefact
    key), `points_checked: int`, `share_threshold: float`, `min_points: int`,
    `inner_band: float`, `faces: tuple[FaceCheck, ...]`, `proposed_version: PositiveInt | None = None`.
    Property `grown -> bool` (any face flagged). Method `adjustments() -> tuple[FaceAdjustment, ...]`
    gives the flagged faces, in `FACES` order.
  - `check_frame(frame: FrameGeometry, points: np.ndarray, *, cloud: str, frame_version: int | None = None) -> FrameCheck`.

The algorithm (it is not determined by the signature):

1. If there are more than `MAX_CHECK_POINTS` points, take every `ceil(N / MAX_CHECK_POINTS)`-th
   point. Drop non-finite points, and points with `frame.floor.heights(p) <= frame.floor.band`.
2. Work in box-local coordinates, `local = p @ axes.T - axes @ centre`, with `half` the
   half-extents. Keep points with `|local| <= 2 * half` on every axis (the "region": each face's
   outer reach is half the box's extent across it).
3. Link the region's points with `voxel_components` at
   `link = frame.params.link * frame.convergence.ring_radius`. "Connected" points belong to a
   component that has at least one point inside the box.
4. For each face except `bottom` (axis `a`, side `s`), take the points within the box's extent
   on the other two axes ("lateral"). Then:
   - `beyond`: connected, lateral, and `s * local[:, a] > half[a]`;
   - `inner`: region points (connected or not), lateral, with
     `half[a] - 2 * INNER_BAND * half[a] <= s * local[:, a] <= half[a]`;
   - flagged when `beyond >= max(MIN_POINTS, ceil(SHARE * inner))`;
   - when flagged, `reach` is the 99.9th percentile of `s * local[beyond, a]`, and
     `fraction = (reach - half[a]) / (2 * half[a]) + frame.params.padding`, with
     `move = fraction * 2 * half[a]`.
   - `share = beyond / max(inner, 1)`.

`adjust_geometry(frame, check.adjustments())` must then put each flagged face at `reach` plus
the padding.

- [ ] **Step 1: Write the failing tests.** Build a synthetic dense cloud from a frame derived from `synthetic_scene()`: points filling the box's surfaces (about 20,000), plus a floor sheet.

```python
def test_a_cloud_running_out_through_the_top_proposes_moving_only_the_top() -> None:
    # Extend the surface points 20% of the box height above the top face, joined to the rest.
    check = check_frame(frame, cloud, cloud="fused_dense_cloud:meshroom", frame_version=1)
    assert check.grown
    assert [f.face for f in check.faces if f.fraction is not None] == ["top"]
    top = next(f for f in check.faces if f.face == "top")
    assert top.fraction == pytest.approx(0.20 + frame.params.padding, abs=0.02)
    grown = adjust_geometry(frame, check.adjustments())
    assert grown.dimensions[2] > frame.dimensions[2]
    assert np.allclose(grown.dimensions[:2], frame.dimensions[:2])


def test_a_cloud_inside_the_box_proposes_nothing() -> None: ...       # grown is False
def test_the_floor_beyond_the_bottom_face_proposes_nothing() -> None: ...  # floor sheet only
def test_clutter_that_does_not_link_to_the_object_proposes_nothing() -> None:
    # 500 points in a blob beyond the right face, within the box's height and depth, more
    # than two links from the object's points.
    ...
def test_a_few_stray_points_beyond_a_face_propose_nothing() -> None:
    # 40 linked points above the top: under MIN_POINTS.
    ...
def test_a_large_cloud_is_sampled_down(monkeypatch) -> None:
    monkeypatch.setattr(dense_check, "MAX_CHECK_POINTS", 5000)
    ...  # points_checked <= 5000, the top-face case is still found
def test_the_check_records_its_thresholds() -> None:
    ...  # share_threshold == 0.02, min_points == 50, inner_band == 0.1
```

- [ ] **Step 2: Run them to see them fail.** `uv run pytest tests/evaluation/test_dense_check.py -q`. Expected: ImportError.
- [ ] **Step 3: Implement** `dense_check.py` as above, and export `FaceCheck`, `FrameCheck` and `check_frame` from the package.
- [ ] **Step 4: Run the tests** (as Step 2). Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 3: Recording the proposal, and the check in evidence

**Goal:** A flagged check becomes one proposed frame version, reused on later collections, and
the evidence bundle records the check.

**Files:**
- Modify: `src/reconstruct_anything/evaluation/object_frame/store.py`
- Modify: `src/reconstruct_anything/evaluation/evidence.py`
- Test: `tests/evaluation/test_object_frame.py`, `tests/evaluation/test_evidence.py`

**Interfaces:**
- Consumes: `FrameCheck` (Task 2), `adjust_object_frame`, `OBJECT_FRAMES`.
- Produces:
  - `propose_grown_frame(job: Job, base: ObjectFrame, check: FrameCheck, *, reason: str) -> ObjectFrame | None`
    in `store.py`. It returns None when `check.grown` is False. It returns an existing version
    whose `parent == base.version` and whose `adjustments == check.adjustments()`. Otherwise it
    records one with `adjust_object_frame(..., actor="server")`. It never accepts.
  - `Evidence.frame_check: FrameCheck | None = None`, and a `frame_check: FrameCheck | None = None`
    keyword on `collect_evidence`, stored as given. Bundles extended by `attach_*` carry it
    unchanged.

- [ ] **Step 1: Write the failing tests:**
  - `test_a_grown_check_records_one_proposed_version`: two calls with the same check return
    the same version; `OBJECT_FRAMES.recorded(job)` grows by one; the accepted frame is
    unchanged; the version's `parent` is the base.
  - `test_a_check_with_nothing_flagged_records_nothing`: returns None, nothing is recorded.
  - `test_evidence_records_the_frame_check`: `collect_evidence(..., frame_check=check)`
    round-trips through `load_evidence`.
  - `test_evidence_without_a_frame_check_loads`: an evidence document dumped without the key
    validates.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest tests/evaluation -q`. Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 4: The check in MCP evidence collection

**Goal:** Collecting a dense run's evidence checks its frame and tells the agent which faces a
proposed frame would move.

**Files:**
- Modify: `src/reconstruct_anything/mcp/tools_evaluation.py`
- Modify: `src/reconstruct_anything/mcp/playbook.md` (one line: what to do with a proposed
  grown frame)
- Test: `tests/mcp/test_tools_evaluation.py`

**Interfaces:**
- Consumes: `check_frame`, `propose_grown_frame`, `collect_evidence(frame_check=...)`.
- Produces:
  - `bounding_frame(job: Job, located: Located) -> ObjectFrame | None`. It returns the frame
    named by `located.experiment.record.configuration.object_frame.frame` (a name
    `object-frame-<version>`, see `ObjectFrame.name`) when there is one. Otherwise it returns
    `frame_of(job, located, None)`, because deliverables are cut to the accepted frame. It
    returns None when the frame is not of `located.sfm`.
  - The `evidence_summary` dict gains `"frame_check"`: None, or `{frame_version, cloud,
    proposed_version, faces: [{face, beyond, share, fraction, move}]}`, with the flagged faces
    only, rounded to 4 places.

In `collect()`: after the artefacts, take the cloud. For a Meshroom run that is the fused output
just made; for an OpenMVS run, `located.outputs.dense_cloud_ply`. If there is a cloud and
`bounding_frame` is not None, run `check_frame` with `cloud` set to the artefact key and
`frame_version` set to the bounding frame's version. If the check is grown, call
`propose_grown_frame` with the reason `dense-cloud check of experiment {id}`, and set
`proposed_version`. Then pass the check to `collect_evidence`. Add one note. For example:
`the dense cloud runs out through the top face of object frame 1: proposed object frame 3,
which moves top out by 0.0912 (12%); accept it (accept_object_frame) or adjust it, then re-run
Meshing`. For OpenMVS, end the note with `then cut the deliverables again` instead. When the
cloud or the frame is missing, add no note and no check.

- [ ] **Step 1: Write the failing tests** with the existing MCP evaluation fixtures (synthetic):
  - `test_collecting_a_dense_run_proposes_a_grown_frame`: the reply's notes name the face and
    the proposed version, `frame_check.proposed_version` is set, and the frame is not accepted.
  - `test_collecting_again_reuses_the_proposal` (`refresh=true` twice): one new version.
  - `test_no_check_without_a_frame_of_the_solve`: no accepted frame and no bounding frame give
    `frame_check` None, no error and no new frame.
  - `test_the_bounding_frame_comes_from_the_run_configuration`: a run bounded by version 1
    while version 2 is accepted is checked against version 1.

  If the existing fixtures cannot give a dense cloud that runs out through a face, write the
  cloud into the run's output location in the fixture. Never use real data.
- [ ] **Step 2: Run them to see them fail.**
- [ ] **Step 3: Implement**, and add the playbook line.
- [ ] **Step 4: Run** `uv run pytest -q && uv run ruff check .`. Expected: PASS.
- [ ] **Step 5: Commit.**

### Task 5: Check against the euphonium, and coverage

**Goal:** A gives the expected euphonium box, and the changed modules have no gaps that matter.

**Files:**
- Test: whichever test files a coverage gap calls for.

- [ ] **Step 1: Euphonium check, read only, nothing committed.** Use the controller's local copies, `sparse.npy` and `sfm.json`, in `/tmp/claude-1000/-home-hamish-src-abyss/b11bec0f-6a18-472f-8ad4-b9940d1ae668/scratchpad/frame-box/`. Derive with default `FrameParams`, and report the box top in frame v1's local frame (the same measure as `alts.py`'s `top()` there). Expected: about 0.46, against 0.392 before. The bow fragment (22 points) must be among the loose parts, and `loose_faces == ("top",)`. Report the numbers. If the top falls outside 0.44–0.48, stop and report rather than tune.
- [ ] **Step 2: Coverage.** `uv run pytest --cov=reconstruct_anything.evaluation.object_frame --cov=reconstruct_anything.evaluation.evidence --cov=reconstruct_anything.mcp.tools_evaluation --cov-report=term-missing -q`. Add tests for uncovered branches in the new code that a user could reach.
- [ ] **Step 3: Run** `uv run pytest -q && uv run ruff check .`, then commit any new tests.
