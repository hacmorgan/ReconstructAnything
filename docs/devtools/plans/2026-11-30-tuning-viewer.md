# Tuning Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use devtools:subagent-driven-development (recommended) or devtools:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A browser viewer, served from enzo and reached over `ssh -L`, with live sliders for
filter thresholds on one experiment's dense cloud or mesh, whose committed values feed back into
the job as validated overrides or recorded tool settings.

**Architecture:** A `tuning` package builds a read-only *tuning package* per experiment and
stopping point (thinned geometry plus per-item scores and full-resolution histograms), serves it
from a loopback Starlette app in a background thread, and records one commit per session as a
`tuning.committed` ledger event. Commits turn into catalogue overrides on a child experiment,
fused-cloud settings or deliverable-cut settings. MCP tools open, wait on and cancel sessions.

**Tech Stack:** Python 3.12, numpy, scipy (`cKDTree`), `fast-simplification`, Starlette +
Uvicorn (already present through `mcp`), OpenEXR, trimesh; three.js 0.160.0 in the browser.

**Spec:** `docs/devtools/specs/2026-11-26-tuning-viewer-design.md`

## Global Constraints

- Knob kinds are exactly `exact` and `estimate`; level 3 settings are never knobs.
- Knobs come from a fixed list in the tool; an unknown knob or a value outside its range is refused.
- Every commit maps to catalogue-validated overrides (`DepthMapFilter.*`, `MeshFiltering.*`,
  `DensifyPointCloud.*`) or recorded tool settings (fused cloud `max_sim`, cut
  `max_cloud_distance`).
- The OpenMVS view-count commit is labelled a translation to `DensifyPointCloud.number-views-fuse`.
- Package building and serving never write engine outputs, never take the GPU or run lock, never
  modify an experiment record. Job writes: the package files, the tuning lock file, the commit
  ledger entry.
- The session binds `127.0.0.1` only, on an OS-chosen port, and every request needs the session
  token; no endpoint reads files outside the package.
- One session at a time per MCP server; opening a second while one is open is refused.
- One commit ends the session. A commit is not an approval to spend.
- Browser budgets: at most 3,000,000 points and 2,000,000 faces per package.
- Package building needs no GPU and finishes within a few minutes for a 70-photo job on enzo.
- The fused cloud's `min_views` is not a knob.
- Plain English for prose, sparse why-only comments, pydantic v2 frozen with `extra="forbid"`,
  tuples not lists, line length 100. Commit trailer `Co-Authored-By: Claude Opus 5.5
  <noreply@anthropic.com>`.
- Never use the user's photos or job data in test fixtures; build synthetic data.

## Review Focus

1. **A pruned or partial run.** Opening a session on an experiment whose DepthMap,
   DepthMapFilter, Meshing or OpenMVS folders were pruned, failed or are missing must refuse with
   a message that says to rerun from the record, never build a package from partial maps
   (Task 3/4 tests `test_build_refuses_pruned_sources`).
2. **Meshroom OBJ frame.** Meshroom meshes are in the (x, −y, −z) OBJ frame; mesh packages and
   face-to-cloud distances must be in the SfM frame like the clouds (Task 4
   `test_meshroom_mesh_package_is_in_sfm_frame`).
3. **A server stopping with a session open.** The agent's wait returns `ended` and the browser
   gets the "session ended" page, not a connection error loop (Task 7 `test_stop_ends_session`,
   Task 9 `test_wait_returns_ended_after_shutdown`).
4. **Concurrent commit and cancel.** Two POSTs racing (commit from the browser, cancel from the
   agent) record at most one outcome (Task 7 `test_commit_after_cancel_is_refused`).
5. **An experiment that never set a knob.** The stock value falls back to the catalogue default
   (Task 1 `test_stock_value_falls_back_to_catalogue_default`).

---

## File structure

- Create `src/reconstruct_anything/tuning/__init__.py`: public names.
- Create `tuning/knobs.py`: the knob list, kinds, ranges, stock values, commit targets.
- Create `tuning/depth_filter.py`: AliceVision 3.3 DepthMapFilter emulation.
- Create `tuning/scores.py`: large-triangle ratio, face-to-cloud distance, OpenMVS view counts.
- Create `tuning/package.py`: package format, identity, histograms, thinning, the four builders.
- Create `tuning/commit.py`: the commit model, its ledger event, lookups and follow-ups.
- Create `tuning/session.py`: the loopback web app and its lifecycle.
- Create `tuning/static/viewer.html`, `tuning/static/viewer.js`, `tuning/static/filter.js`.
- Create `mcp/tools_tuning.py`: `open_tuning_session`, `wait_for_tuning`, `cancel_tuning`.
- Modify `alicevision.py` (view counts), `evaluation/dense_cloud.py` (`max_sim`),
  `deliverables.py` (`max_cloud_distance`), `experiments/experiment.py` and `mcp/tools_engine.py`
  (`tuning_commit`), `job/job.py` (`tuning_lock_file`), `storage/prune.py` (refusal),
  `mcp/tools_evaluation.py`, `mcp/tools_report.py`, `report.py`, `config.py`, `mcp/server.py`,
  `mcp/services.py`, `mcp/playbook.md`, `pyproject.toml`, `docs/development.md`.
- Tests under `tests/tuning/` and the existing test folders of modified modules.

---

### Task 1: Knobs and the depth-filter emulation

**Goal:** The fixed knob list, each knob's stock value for an experiment, and an exact emulation
of DepthMapFilter's keep rule.

**Files:**
- Create: `src/reconstruct_anything/tuning/__init__.py`, `tuning/knobs.py`, `tuning/depth_filter.py`
- Test: `tests/tuning/test_knobs.py`, `tests/tuning/test_depth_filter.py`

**Interfaces:**
- Produces:
  - `StoppingPoint = Literal["dense-cloud", "mesh"]`, `Kind = Literal["exact", "estimate"]`,
    `Target = Literal["engine-override", "fused-cloud", "cut"]`
  - `class Knob(BaseModel)`: `id: str`, `label: str`, `engine: DenseEngine`,
    `stopping_point: StoppingPoint`, `score: str` (the package array it thresholds),
    `keep: Literal["at-least", "at-most"]`, `kind: Kind`, `target: Target`,
    `path: str | None` (catalogue path for engine overrides), `translation: str | None`,
    `minimum: float`, `maximum: float`, `step: float`, `integer: bool`
  - `KNOBS: tuple[Knob, ...]` and `knobs_for(engine: DenseEngine, stopping_point: StoppingPoint) -> tuple[Knob, ...]`
  - `knob(id: str) -> Knob` (raises `UnknownKnobError(ValueError)` naming the valid ids)
  - `stock_value(knob: Knob, configuration: PipelineConfiguration, catalogue) -> float | None`
  - `emulate_filter(depth, sim, nmod, min_cc: int, min_cc_low: int) -> tuple[np.ndarray, np.ndarray]`
  - `filter_keeps(sim, nmod, min_cc: int, min_cc_low: int) -> np.ndarray` (bool, for pixels with
    unfiltered depth > 0)

The knob list, verbatim:

| id | engine | stopping point | score | keep | kind | target | path / translation | range |
|---|---|---|---|---|---|---|---|---|
| `min-consistent-cams` | meshroom | dense-cloud | `nmod` | special | exact | engine-override | `DepthMapFilter.minNumOfConsistentCams` | 0–10 step 1 |
| `min-consistent-cams-low-sim` | meshroom | dense-cloud | `nmod` | special | exact | engine-override | `DepthMapFilter.minNumOfConsistentCamsWithLowSimilarity` | 0–10 step 1 |
| `max-sim` | meshroom | dense-cloud | `sim` | at-most | exact | fused-cloud | — | −1.0–1.0 step 0.01 |
| `min-views` | openmvs | dense-cloud | `views` | at-least | exact | engine-override | `DensifyPointCloud.number-views-fuse`, translation "filters the fused cloud by its view count; the engine instead needs this many agreeing views during fusion" | 1–10 step 1 |
| `large-triangles` | meshroom | mesh | `edge_ratio` | at-most (removes ≥ factor) | exact | engine-override | `MeshFiltering.filterLargeTrianglesFactor` | 0–100 step 0.1 |
| `cloud-distance` | both (`meshroom` and `openmvs` entries) | mesh | `cloud_distance` | at-most | estimate | cut | — | 0–(package's 99.9th percentile) |

The two consistent-camera knobs act together through `filter_keeps` (their `keep` is
`"at-least"` for typing; the viewer applies them jointly). `max-sim`'s range is the similarity
values AliceVision writes (−1 best to 1 worst, before promotion). `large-triangles` at 0 means
off, as in AliceVision. The `cloud-distance` maximum is set per package (Task 4).

- [ ] **Step 1: Write the failing tests**

```python
def test_emulation_matches_alicevision_rule():
    depth = np.array([[1.0, 1.0, 1.0, 1.0, -1.0]], dtype=np.float32)
    sim = np.array([[0.5, 0.5, 1.5, 1.5, 0.5]], dtype=np.float32)
    nmod = np.array([[1, 3, 1, 4, 9]], dtype=np.int32)
    d, s = emulate_filter(depth, sim, nmod, min_cc=3, min_cc_low=4)
    # strong, nmod 1 < 2 -> dropped; strong, nmod 3 -> kept; weak, nmod 1 -> dropped;
    # weak promoted (nmod 4 >= 3) then strong with nmod 4 >= 2 -> kept, sim lowered by 2
    assert (d > 0).tolist() == [[False, True, False, True, False]]
    assert s[0, 3] == pytest.approx(-0.5)


def test_filter_keeps_agrees_with_emulation(): ...  # random arrays, 10 seeds, all (min_cc, min_cc_low) in 0..6


def test_knobs_for_meshroom_dense_cloud():
    assert [k.id for k in knobs_for("meshroom", "dense-cloud")] == [
        "min-consistent-cams",
        "min-consistent-cams-low-sim",
        "max-sim",
    ]


def test_openmvs_view_count_is_a_translation():
    k = knob("min-views")
    assert (
        k.target == "engine-override"
        and k.translation
        and k.path == "DensifyPointCloud.number-views-fuse"
    )


def test_unknown_knob_names_the_valid_ids():
    with pytest.raises(UnknownKnobError, match="min-consistent-cams"):
        knob("min-cams")


def test_stock_value_reads_the_experiment_setting(): ...  # configuration with DepthMapFilter.minNumOfConsistentCams=2 -> 2


def test_stock_value_falls_back_to_catalogue_default(): ...  # unset -> the 2025.1.0 catalogue default


def test_fused_cloud_and_cut_knobs_have_no_stock_engine_value(): ...  # max-sim -> None (no filter), cloud-distance -> None
```

- [ ] **Step 2: Run them and see them fail**

Run: `uv run pytest tests/tuning/test_knobs.py tests/tuning/test_depth_filter.py -v`
Expected: FAIL with `ModuleNotFoundError: reconstruct_anything.tuning`

- [ ] **Step 3: Implement `tuning/knobs.py` and `tuning/depth_filter.py`**

`emulate_filter` is AliceVision 3.3 `Fuser::filterDepthMapsRC`, vectorised (validated with 0
mismatches over 48.75M px in the 2026-11-12 spike):

```python
d, s = depth.copy(), sim.copy()
act = d > -2.0
promote = act & (nmod >= min_cc_low - 1) & (s >= 1.0)
s[promote] -= 2.0
weak_drop = act & (nmod <= 1) & (s >= 1.0)
d[weak_drop], s[weak_drop] = -1.0, 1.0
strong_drop = act & (nmod < min_cc - 1) & (s < 1.0)
d[strong_drop], s[strong_drop] = -1.0, 1.0
```

`filter_keeps` returns `emulate_filter(...)[0] > 0` restricted to valid pixels, computed without
copying full depth maps. `stock_value` reads the engine settings (`configuration.settings` for
Meshroom paths, `configuration.openmvs_settings` for OpenMVS) and otherwise the catalogue default
through the existing catalogue lookup.

- [ ] **Step 4: Run the tests and see them pass**

Run: `uv run pytest tests/tuning -v`
Expected: PASS

- [ ] **Step 5: Commit** — `Add the tuning knobs and the depth-filter emulation`

---

### Task 2: Scores for meshes and OpenMVS clouds

**Goal:** Per-face large-triangle ratios and face-to-cloud distances, and per-point view counts
from OpenMVS dense clouds.

**Files:**
- Create: `src/reconstruct_anything/tuning/scores.py`
- Modify: `src/reconstruct_anything/alicevision.py`, `pyproject.toml` (add `scipy>=1.13`)
- Test: `tests/tuning/test_scores.py`, `tests/test_alicevision.py`

**Interfaces:**
- Produces:
  - `edge_ratio(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray` — each face's longest
    edge over the mean of every face's longest edge (AliceVision's average edge length); a face
    is removed by `large-triangles` at factor `f > 0` when `edge_ratio >= f`
  - `cloud_distance(vertices, faces, cloud: np.ndarray) -> np.ndarray` — distance from each
    face's centroid to the nearest cloud point, in SfM units
  - `alicevision.read_ply_view_counts(path: Path) -> np.ndarray` — per-vertex length of the first
    list property (OpenMVS's view list), int32, in vertex order

- [ ] **Step 1: Write the failing tests**

```python
def test_edge_ratio_flags_the_long_triangle():
    # three unit right triangles and one stretched 10x
    r = edge_ratio(vertices, faces)
    assert r.argmax() == 3 and r[3] == pytest.approx(10 * sqrt(2) / mean_longest)


def test_large_triangle_rule_matches_meshfiltering_count(): ...  # factor 4 removes exactly the faces with r >= 4


def test_cloud_distance_is_zero_on_the_cloud_and_grows_off_it(): ...  # cloud sampled on a plane; a face 0.5 above -> 0.5


def test_read_ply_view_counts(
    tmp_path,
): ...  # binary PLY with x,y,z,r,g,b + uchar-count uint view_indices + float weights; counts [1,4,2]


def test_read_ply_view_counts_refuses_a_ply_without_lists(
    tmp_path,
): ...  # OutputFormatError naming the file
```

- [ ] **Step 2: Run and see them fail** — `uv run pytest tests/tuning/test_scores.py tests/test_alicevision.py -k "view_counts or edge or distance" -v` → FAIL (import errors)

- [ ] **Step 3: Implement** with `scipy.spatial.cKDTree` (query with `workers=-1`); extend the
binary PLY reading in `alicevision.py` to return list lengths, sharing its header parsing with
`read_ply_points`.

- [ ] **Step 4: Run and see them pass** — same command → PASS; then `uv run pytest -q` → all pass

- [ ] **Step 5: Commit** — `Score mesh faces and OpenMVS points for tuning`

---

### Task 3: Package format and the dense-cloud packages

**Goal:** A tuning package written once per experiment and stopping point, readable by the
browser, for Meshroom and OpenMVS dense clouds; building is refused on pruned or unfinished
sources and blocks pruning while it runs.

**Files:**
- Create: `src/reconstruct_anything/tuning/package.py`
- Modify: `src/reconstruct_anything/job/job.py` (`JobPaths.tuning_lock_file` = `<job>/tuning.lock`),
  `src/reconstruct_anything/storage/prune.py`
- Test: `tests/tuning/test_package.py`, `tests/storage/test_prune.py`

**Interfaces:**
- Consumes: `knobs_for`, `stock_value`, `filter_keeps` (Task 1); `read_ply_view_counts` (Task 2);
  `evaluation.dense_cloud.back_project`, `DepthCamera.scaled`, `read_exr_channels`,
  `linear_to_srgb8`; `evaluation.outputs.run_folders`, `locate_outputs`.
- Produces:
  - Files: `<run_dir>/evaluation/tuning/<stopping-point>-<digest>.json` (manifest) and
    `.bin` (arrays, little-endian, each array 8-byte aligned). The digest is the first 16 hex of
    the sha256 of the identity JSON: scheme, stopping point, engine, source node folders, budgets.
  - `class PackageArray(BaseModel)`: `name: str`, `dtype: Literal["float32", "uint8", "uint32", "int32"]`, `offset: int`, `count: int`, `width: int`
  - `class KnobInfo(BaseModel)`: `knob: str`, `stock: float | None`, `minimum: float`,
    `maximum: float`, `histogram: tuple[tuple[float, int], ...]` (threshold, items removed at that
    threshold, at full resolution)
  - `class Manifest(BaseModel)`: `scheme: int = 1`, `digest: str`, `experiment: int`,
    `engine: DenseEngine`, `stopping_point: StoppingPoint`, `kind: Literal["points", "mesh"]`,
    `items_full: int`, `items_shown: int`, `thinned: bool`, `notes: tuple[str, ...]`,
    `knobs: tuple[KnobInfo, ...]`, `arrays: tuple[PackageArray, ...]`
  - `class PackageError(ValueError)`
  - `build_package(job: Job, experiment: int, stopping_point: StoppingPoint, *, max_points: int = 3_000_000, max_faces: int = 2_000_000) -> Manifest` (reuses an existing package with the same digest)
  - `read_manifest(path: Path) -> Manifest`, `package_paths(manifest_path: Path) -> tuple[Path, Path]`
  - `tuning_build_lock(job: Job)` context manager: shared `flock` on `job.paths.tuning_lock_file`

Point packages hold arrays `position` (float32, width 3, SfM frame), `color` (uint8, width 3) and
the knob scores: Meshroom `nmod` (uint8), `sim` (float32, unfiltered DepthMap similarity);
OpenMVS `views` (uint8, clipped at 255). Meshroom points are every unfiltered depth pixel with
depth > 0 from `DepthMap_1`, with `nmod` from `DepthMapFilter_1/<viewId>_nmodMap.png`, back-projected
as `dense_cloud` does; when above the budget, a uniform random subset seeded by the digest is
kept. Histograms are over all items before thinning: for the two consistent-camera knobs, the
histogram of one knob holds the other at its stock value; the viewer's "all knobs" count is
computed on the shown items and labelled as a share.

- [ ] **Step 1: Write the failing tests** (synthetic run folders: an SfM, two views, EXR depth
and sim maps, nmod PNGs, a PrepareDenseScene image; a synthetic `scene_dense.ply`)

```python
def test_meshroom_cloud_package_keeps_exactly_what_the_filter_keeps(tmp_path):
    m = build_package(job, 1, "dense-cloud")
    arrays = load_arrays(m)  # test helper over package_paths
    keep = filter_keeps(arrays["sim"], arrays["nmod"], 3, 4)
    assert keep.sum() == expected_kept_pixels  # from emulate_filter on the synthetic maps


def test_histogram_counts_are_full_resolution(
    tmp_path,
): ...  # max_points=10 on 200 pixels: histogram still sums over 200


def test_thinning_is_uniform_and_reproducible(
    tmp_path,
): ...  # two builds -> same digest, same indices; thinned=True


def test_openmvs_cloud_package_has_view_counts(tmp_path): ...


def test_package_is_reused(
    tmp_path,
): ...  # second build returns same digest without rewriting (mtime unchanged)


def test_build_refuses_pruned_sources(tmp_path):
    shutil.rmtree(depthmap_folder)
    with pytest.raises(PackageError, match="rerun"):
        build_package(job, 1, "dense-cloud")


def test_build_refuses_unfinished_experiment(tmp_path): ...  # state running -> PackageError


def test_build_leaves_job_unchanged_except_package_and_lock(
    tmp_path,
): ...  # snapshot of every file's bytes before/after


def test_prune_refuses_while_a_package_builds(tmp_path):
    with tuning_build_lock(job):
        with pytest.raises(PruneRefusedError, match="tuning package"):
            prune(job, [1], ...)
```

- [ ] **Step 2: Run and see them fail** — `uv run pytest tests/tuning/test_package.py -v` → FAIL

- [ ] **Step 3: Implement** `tuning/package.py`, `JobPaths.tuning_lock_file`, and a probe of that
lock (shared holders → refuse, message "a tuning package is being built; prune once it is done")
in `storage/prune.py`'s `_live_reasons`. Writes go through `write_atomic`.

- [ ] **Step 4: Run and see them pass** — `uv run pytest tests/tuning tests/storage -q` → PASS

- [ ] **Step 5: Commit** — `Build tuning packages for dense clouds`

---

### Task 4: Mesh packages

**Goal:** Mesh packages for Meshroom (the Meshing mesh, before MeshFiltering) and OpenMVS (the
refined mesh), in the SfM frame, thinned to the face budget, with `edge_ratio` and
`cloud_distance` scores.

**Files:**
- Modify: `src/reconstruct_anything/tuning/package.py`, `pyproject.toml` (add
  `fast-simplification>=0.1.7`)
- Test: `tests/tuning/test_package_mesh.py`

**Interfaces:**
- Consumes: Task 2 scores; Task 3 format; `fuse_run` (reference cloud for Meshroom) and
  `RunOutputs.dense_cloud_ply` (OpenMVS); `read_obj(..., frame=...)`.
- Produces: mesh manifests with arrays `position` (float32, width 3), `color` (uint8, width 3,
  plain grey when the mesh has none), `index` (uint32, width 3), and per-face `edge_ratio`
  (Meshroom only) and `cloud_distance` (float32). `cloud-distance`'s `KnobInfo.maximum` is the
  99.9th percentile of the full-resolution distances.

Scores are computed at full resolution. Above the face budget the mesh is decimated with
`fast_simplification.simplify` to the budget; each kept face takes the mean score of the original
faces whose centroids are nearest its centroid (k = 4), and the manifest is marked `thinned` with
the note "the mesh shown is simplified; face counts come from the full mesh".

- [ ] **Step 1: Write the failing tests**

```python
def test_meshroom_mesh_package_is_in_sfm_frame(
    tmp_path,
): ...  # OBJ written in (x,-y,-z): package positions equal the SfM-frame vertices


def test_meshroom_mesh_package_scores_large_triangles(
    tmp_path,
): ...  # one stretched face -> edge_ratio max at that face; histogram at factor 4 removes 1


def test_openmvs_mesh_package_has_no_edge_ratio(
    tmp_path,
): ...  # arrays lack edge_ratio; knobs == ("cloud-distance",)


def test_cloud_distance_uses_the_engine_reference_cloud(
    tmp_path,
): ...  # meshroom -> fused cloud; openmvs -> scene_dense.ply


def test_mesh_above_budget_is_simplified_and_marked(
    tmp_path,
): ...  # 5,000 faces, max_faces=1,000 -> faces <= 1,000, thinned, note present, histogram over 5,000


def test_build_refuses_pruned_meshing(tmp_path): ...
```

- [ ] **Step 2: Run and see them fail** — `uv run pytest tests/tuning/test_package_mesh.py -v`
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass** — then `uv run pytest -q`
- [ ] **Step 5: Commit** — `Build tuning packages for meshes`

---

### Task 5: Commits and their ledger event

**Goal:** A validated commit recorded as `tuning.committed`, with the follow-ups it implies and
lookups other code uses, listed in the report.

**Files:**
- Create: `src/reconstruct_anything/tuning/commit.py`
- Modify: `src/reconstruct_anything/report.py`
- Test: `tests/tuning/test_commit.py`, `tests/test_report.py`

**Interfaces:**
- Consumes: `knob`, `Knob` (Task 1); `Manifest` (Task 3); `Job.log_event`, `Job.locked`.
- Produces:
  - `TUNING_COMMITTED = "tuning.committed"`
  - `class CommittedValue(BaseModel)`: `knob: str`, `value: float`, `stock: float | None`,
    `kind: Kind`, `target: Target`, `path: str | None`, `translation: str | None`
  - `class Commit(BaseModel)`: `seq: int` (ledger sequence), `experiment: int`,
    `stopping_point: StoppingPoint`, `package: str` (digest), `values: tuple[CommittedValue, ...]`,
    `comment: str | None`, `at: datetime`
  - `class FollowUps(BaseModel)`: `overrides: tuple[Override, ...]` (engine paths, reason naming
    the commit), `fused_cloud: dict[str, float]` (`{"max_sim": v}` or empty),
    `cut: dict[str, float]` (`{"max_cloud_distance": v}` or empty), `notes: tuple[str, ...]`
    (one per translation or estimate)
  - `class CommitError(ValueError)`
  - `record_commit(job: Job, manifest: Manifest, values: Mapping[str, float], comment: str | None) -> Commit`
    — refuses knobs not in the manifest, values outside `[minimum, maximum]`, non-integers for
    integer knobs, and an empty value set; writes one ledger entry with `actor="user"`, reason
    `"chosen in the tuning viewer"` plus the comment.
  - `follow_ups(commit: Commit) -> FollowUps`
  - `commits(job: Job, experiment: int | None = None) -> tuple[Commit, ...]`
  - `committed_max_sim(job: Job, experiment: int) -> float | None` (latest commit with one)

- [ ] **Step 1: Write the failing tests**

```python
def test_commit_records_values_kinds_and_package(tmp_path):
    c = record_commit(job, manifest, {"min-consistent-cams": 3, "max-sim": 0.4}, "keep the bow")
    entry = job.ledger.entries()[-1]
    assert entry.action == "tuning.committed" and entry.actor == "user"
    assert entry.details["package"] == manifest.digest and c.values[1].kind == "exact"


def test_out_of_range_value_is_refused(
    tmp_path,
): ...  # min-consistent-cams 11 -> CommitError naming 0-10
def test_unknown_knob_is_refused(
    tmp_path,
): ...  # "cloud-distance" on a dense-cloud manifest -> CommitError
def test_non_integer_for_integer_knob_is_refused(tmp_path): ...


def test_follow_ups_split_by_target(tmp_path):
    f = follow_ups(commit_with(min_views=4, cloud_distance=0.01))
    assert (
        f.overrides[0].path == "DensifyPointCloud.number-views-fuse" and f.overrides[0].value == 4
    )
    assert f.cut == {"max_cloud_distance": 0.01}
    assert any("translation" in n for n in f.notes) and any("estimate" in n for n in f.notes)


def test_committed_max_sim_is_the_latest(tmp_path): ...
def test_report_lists_commits_next_to_approvals(
    tmp_path,
): ...  # "## Tuning" section with values and source "user, in the tuning viewer"
```

- [ ] **Step 2: Run and see them fail** — `uv run pytest tests/tuning/test_commit.py -v`
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass** — then `uv run pytest -q`
- [ ] **Step 5: Commit** — `Record tuning commits and what follows from them`

---

### Task 6: Applying commits

**Goal:** Committed values take effect reproducibly: `max_sim` in the fused cloud, a
`max_cloud_distance` face filter in the deliverable cut, and a `tuning_commit` reference on
experiments and deliverable sets.

**Files:**
- Modify: `evaluation/dense_cloud.py`, `mcp/tools_evaluation.py`, `deliverables.py`,
  `mcp/tools_report.py`, `experiments/experiment.py`, `experiments/service.py` (as needed),
  `mcp/tools_engine.py`
- Test: `tests/evaluation/test_dense_cloud.py`, `tests/test_deliverables.py`,
  `tests/experiments/test_experiment.py`, `tests/mcp/test_tools_engine.py`

**Interfaces:**
- Consumes: `committed_max_sim`, `commits` (Task 5); `cloud_distance` (Task 2).
- Produces:
  - `fuse_depth_maps(..., max_sim: float | None = None, sim_folder: Path | None = None)` and
    `fuse_run(run_dir, *, voxel=None, min_views=DEFAULT_MIN_VIEWS, max_sim: float | None = None)`:
    samples whose unfiltered `DepthMap_1` similarity exceeds `max_sim` are dropped before voxel
    merging; `max_sim` enters `fused_cloud_path`'s identity and the metadata JSON;
    `FUSION_SCHEME` stays 1 (identity without `max_sim` unchanged when it is None).
  - `tools_evaluation` passes `committed_max_sim(job, located.id)` to every `fuse_run` call.
  - `CutParams.max_cloud_distance: float | None = Field(default=None, gt=0)`: a mesh face is kept
    only when its centroid is within this distance of the reference cloud (fused cloud for a
    Meshroom source, `scene_dense.ply` for OpenMVS); clouds are not filtered by it.
  - `DeliverableSet.tuning_commit: PositiveInt | None = None`, set by `cut_deliverables`'s new
    `tuning_commit` input; the tool refuses a sequence number that is not a `tuning.committed`
    entry.
  - `ExperimentRecord.tuning_commit: PositiveInt | None = None` and a `tuning_commit` input on the
    `propose_experiment` tool, validated the same way.

- [ ] **Step 1: Write the failing tests**

```python
def test_max_sim_drops_samples_and_changes_identity(
    tmp_path,
): ...  # synthetic maps: max_sim=0.2 drops the 0.5-sim pixels; path differs from max_sim=None
def test_no_max_sim_keeps_the_old_identity(
    tmp_path,
): ...  # fused_cloud_path unchanged for max_sim=None (existing clouds reused)
def test_evidence_fuses_with_the_committed_max_sim(
    tmp_path,
): ...  # after a commit, get_evidence's fused artefact path carries the max_sim digest
def test_cut_drops_faces_far_from_the_cloud(
    tmp_path,
): ...  # mesh with a floor flap 0.1 off the cloud, max_cloud_distance 0.02 -> flap faces gone
def test_cut_without_distance_is_unchanged(tmp_path): ...
def test_propose_experiment_records_tuning_commit(tmp_path): ...
def test_propose_experiment_refuses_a_non_commit_seq(
    tmp_path,
): ...  # error names the latest commit seqs
def test_old_records_without_tuning_commit_still_load(tmp_path): ...
```

- [ ] **Step 2: Run and see them fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass** — then `uv run pytest -q`
- [ ] **Step 5: Commit** — `Apply tuning commits to the fused cloud, cuts and experiments`

---

### Task 7: The tuning session

**Goal:** A loopback web app for one package, with token checks, one commit or cancel, idle
timeout and clean shutdown.

**Files:**
- Create: `src/reconstruct_anything/tuning/session.py`
- Modify: `src/reconstruct_anything/config.py`, `pyproject.toml` (declare `starlette`, `uvicorn`
  at the versions `uv.lock` already resolves)
- Test: `tests/tuning/test_session.py`, `tests/test_config.py`

**Interfaces:**
- Consumes: `read_manifest`, `package_paths` (Task 3); `record_commit` (Task 5).
- Produces:
  - `SessionState = Literal["open", "committed", "cancelled", "ended"]`
  - `class SessionInfo(BaseModel)`: `job: str`, `experiment: int`, `stopping_point`, `port: int`,
    `token: str`, `url: str`, `ssh_command: str`, `state: SessionState`,
    `commit: Commit | None`, `reason: str | None` (why it ended)
  - `class TuningSession`: `start(job_dir: Path, manifest_path: Path, *, ssh_host: str, idle_seconds: float = 7200) -> TuningSession` (classmethod), `info() -> SessionInfo`,
    `wait(timeout: float) -> SessionInfo`, `cancel(reason: str) -> SessionInfo`,
    `stop(reason: str) -> None`
  - `load_tuning_ssh_host(path: Path | None = None) -> str` in `config.py`: `[tuning] ssh_host`,
    default `socket.gethostname()`
- URL: `http://127.0.0.1:<port>/?token=<token>`; `ssh_command`:
  `ssh -N -L <port>:127.0.0.1:<port> <ssh_host>`. Token: `secrets.token_urlsafe(24)`.
- Routes (all require `token` as a query parameter or `X-Tuning-Token` header, else 403):
  `GET /` viewer page; `GET /static/{name}` only `viewer.js`, `filter.js`; `GET /manifest`;
  `GET /arrays` (the `.bin`); `POST /commit` JSON `{"values": {...}, "comment": str | null}` →
  200 with the commit, 400 with the `CommitError` text, 409 once the session is not open;
  `POST /cancel` → 200. Once not open, `GET /` serves a static "This tuning session has ended"
  page (200), other routes 410.
- Runs Uvicorn in a daemon thread; commit and cancel are serialised by one lock so a race records
  at most one outcome.

- [ ] **Step 1: Write the failing tests** (Starlette `TestClient` on the app, plus one real start
on a free port)

```python
def test_binds_loopback_only(
    tmp_path,
): ...  # info().url host == 127.0.0.1; server.config.host == "127.0.0.1"
def test_requests_without_token_are_refused(tmp_path): ...  # GET /manifest -> 403
def test_static_serves_only_known_files(tmp_path): ...  # /static/../package.py -> 404
def test_commit_records_and_ends(
    tmp_path,
): ...  # POST /commit -> 200; state committed; second POST -> 409
def test_commit_after_cancel_is_refused(
    tmp_path,
): ...  # cancel then commit -> 409; ledger has no tuning.committed
def test_bad_commit_keeps_session_open(
    tmp_path,
): ...  # out of range -> 400 with the message; state open
def test_idle_timeout_ends_session(
    tmp_path,
): ...  # idle_seconds=0.2 -> state ended, reason mentions idle
def test_stop_ends_session(
    tmp_path,
): ...  # stop("server stopping") -> wait returns ended; GET / -> ended page
def test_ssh_host_from_config(tmp_path): ...
```

- [ ] **Step 2: Run and see them fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass** — then `uv run pytest -q`
- [ ] **Step 5: Commit** — `Serve tuning packages over a loopback session`

---

### Task 8: The viewer page

**Goal:** The browser page: the model, one slider per knob with its kind, stock value and
removed share, removed items hidden or shown in a warning colour, a comment box, Commit and
Cancel.

**Files:**
- Create: `tuning/static/viewer.html`, `tuning/static/viewer.js`, `tuning/static/filter.js`
- Modify: `pyproject.toml` if needed so the static files ship in the package
- Test: `tests/tuning/test_filter_js.py`, `tests/tuning/test_viewer_page.py`

**Interfaces:**
- Consumes: `/manifest`, `/arrays`, `/commit`, `/cancel` (Task 7).
- Produces: `filter.js` exports `keepMask(manifest, arrays, values) -> Uint8Array` implementing
  every knob's rule exactly as Python does (consistent cameras through the Task 1 rule, at-most,
  at-least, large-triangles `>= f` removed when `f > 0`), with no DOM use, so Node can run it.

Page requirements: three.js 0.160.0 loaded as an ES module from
`https://cdn.jsdelivr.net/npm/three@0.160.0/` with `OrbitControls`; points drawn as
`THREE.Points`, meshes by rebuilding the kept and removed index buffers on each slider change
(removed faces in a second mesh with a warning-colour material, toggled by a "Show removed"
switch); each slider shows its label, value, stock value (a tick on the track), kind badge
("exact" or "estimate"), and "removes N% at full resolution" from the histogram; an estimate knob
or translated knob carries its warning text; a "Reset to stock" button; the manifest's notes
shown above the sliders; Commit sends only knobs moved from stock. Redraw within 100 ms of a
slider change for 3M points on a laptop browser (debounce input at 30 ms).

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_keep_mask_matches_python(tmp_path):
    # synthetic manifest + arrays for each package kind; values on a grid
    # node -e "import('./filter.js').then(...)" prints the mask sum; compare with the Python rule
    ...


def test_viewer_page_references_only_served_files(): ...  # parses viewer.html: scripts are /static/viewer.js and the pinned three.js URLs only
```

- [ ] **Step 2: Run and see them fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass**; then start a session on a synthetic package with
`uv run python -m reconstruct_anything.tuning.session --demo` (a small `__main__` helper that
builds a synthetic package in a temp dir) and check the page by eye in a browser: sliders move,
removed share changes, commit returns.
- [ ] **Step 5: Commit** — `Add the tuning viewer page`

---

### Task 9: MCP tools, server lifecycle and playbook

**Goal:** The agent can open a session, wait for it and cancel it; the server stops its session
on shutdown; the playbook says when to open one.

**Files:**
- Create: `src/reconstruct_anything/mcp/tools_tuning.py`
- Modify: `mcp/server.py` (register the group; stop the session in `serve()`'s `finally`),
  `mcp/services.py` (`Services.tuning: TuningHost`), `mcp/playbook.md`, `docs/development.md`
  (live-check steps), `README.md` (one line)
- Test: `tests/mcp/test_tools_tuning.py`

**Interfaces:**
- Consumes: `build_package` (Tasks 3–4), `TuningSession` (Task 7), `follow_ups` (Task 5),
  `load_tuning_ssh_host` (Task 7), `locate` (tools_evaluation).
- Produces:
  - `class TuningHost`: holds at most one `TuningSession`; `open(...)`, `current()`, `stop(reason)`
  - Tool `open_tuning_session(job_id, experiment: int, stopping_point: StoppingPoint, reason)`:
    refuses an experiment not succeeded/evaluated, the wrong engine for the stopping point
    (none of its knobs), or a second open session (naming it and `cancel_tuning`); builds the
    package under `tuning_build_lock`; logs `tuning.opened` (actor agent); returns `url`,
    `ssh_command`, `knobs` (id, label, kind, stock, range), `notes`, and the instruction "Show
    the user the ssh command and the URL; then call wait_for_tuning."
  - Tool `wait_for_tuning(job_id, timeout_seconds)` (bounds as `wait_for_experiment`): returns
    `state`, and on commit the commit's values and `follow_ups` (overrides ready for
    `propose_experiment` with `tuning_commit`, fused-cloud and cut settings, notes).
  - Tool `cancel_tuning(job_id, reason)`: cancels and logs `tuning.cancelled`.
  - Playbook: open a session by default only when the Scene Assessment flags reflective
    surfaces, thin structures or weak coverage, or evidence shows junk or gaps the metrics miss;
    whenever the user asks; never as a substitute for a rerun of level-3 settings; after a commit,
    propose what the follow-ups list and explain translations and estimates.

- [ ] **Step 1: Write the failing tests** (synthetic job with a succeeded Meshroom experiment and
its run folders)

```python
def test_open_returns_url_and_ssh_command(tmp_path): ...
def test_open_refuses_running_experiment(tmp_path): ...
def test_open_refuses_mesh_knobs_on_sparse_only_run(tmp_path): ...
def test_second_open_is_refused_naming_cancel(tmp_path): ...
def test_wait_returns_commit_and_follow_ups(
    tmp_path,
): ...  # POST /commit via the session URL, then wait
def test_wait_returns_ended_after_shutdown(
    tmp_path,
): ...  # services.tuning.stop(...) -> state ended
def test_cancel_logs_and_ends(tmp_path): ...
def test_tool_results_unchanged_without_tuning(tmp_path): ...  # existing tools unaffected (smoke)
```

- [ ] **Step 2: Run and see them fail**
- [ ] **Step 3: Implement**
- [ ] **Step 4: Run and see them pass** — then `uv run pytest -q` and `uv run ruff check && uv run ruff format --check`
- [ ] **Step 5: Commit** — `Let the agent open tuning sessions`

---

### Task 10: Coverage and live check

**Goal:** Coverage of the changed modules measured and the gaps that matter tested; the live
check on the euphonium job prepared for the user.

**Files:**
- Test: whichever test files the gaps call for
- Modify: `docs/development.md` (live check steps if Task 9 left them incomplete)

- [ ] **Step 1: Measure** — `uv run pytest --cov=reconstruct_anything.tuning --cov=reconstruct_anything.mcp.tools_tuning --cov-report=term-missing -q`
- [ ] **Step 2: Add tests** for uncovered branches that guard behaviour (refusals, races,
  thinning, frames); skip trivial lines.
- [ ] **Step 3: Run the full suite** — `uv run pytest -q` → all pass; ruff clean.
- [ ] **Step 4: Live-check steps** in `docs/development.md`: with the user, on enzo, open a session
  on the euphonium job's OpenMVS experiment 7 (dense cloud and mesh) and a Meshroom experiment
  (5 or 6), reach it over the `ssh -L` command from the laptop, tune, commit, and have the agent
  propose the follow-up. The controller does not run this step; it reports it as pending for the
  user.
- [ ] **Step 5: Commit** — `Cover the tuning viewer and document its live check`
