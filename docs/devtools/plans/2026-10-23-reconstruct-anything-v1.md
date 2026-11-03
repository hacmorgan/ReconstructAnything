# ReconstructAnything v1 — implementation plan

**Feature**: ReconstructAnything v1 — an MCP server that lets an agent inspect a photo capture,
configure and run AliceVision through Meshroom graphs, evaluate the results and iterate.

**Spec**: `docs/devtools/specs/2026-10-23-reconstruct-anything-design.md` (authoritative; section
numbers below refer to it).

**Goal**: v1 success as defined in spec section 1 — the xylophone capture is either rescued or
diagnosed as capture-limited with reshoot advice, and an easy capture completes unattended.

**Architecture**: one Python package, one sub-package per domain area (spec section 3); the MCP
layer is a thin adapter over domain services; all state on disk under a Job directory; engine
execution behind a Runner port.

**Tech stack**: Python 3.12 managed by `uv` (enzo's system Python is 3.14, too new for some
geometry wheels); `mcp` (official Python SDK) for the server; `pydantic` for records; `numpy`,
`scipy`, `Pillow`, `opencv-python-headless` for inspection and geometry; `moderngl` 5.13 on a
standalone EGL context for rendering (Spike 3); segmenter chosen in Task 23; `pytest`, `ruff`.

**Engine (Spike 0)**: Meshroom 2025.1.0 (AliceVision 3.3.0) at `~/opt/meshroom-2025.1.0` on enzo,
run with `meshroom_compute`; the matching Meshroom source tag at `~/opt/meshroom-src-2025.1.0` is
imported (with small Python 3.12 shims) to resolve node cache folders. Both paths are config.

**Hosts**: code is written in `~/src/personal/ReconstructAnything` (this machine) and pushed to a
working copy on `enzo` at `~/src/personal/ReconstructAnything` (git remote `enzo`, pushed with
`receive.denyCurrentBranch=updateInstead`). Deterministic tests run on either host; tests marked
`engine` or `gpu` run only on enzo.

**Storage defaults on enzo**: hot root `~/.local/share/reconstruct-anything`; archive root
`/mnt/storage/reconstruct-anything` (NTFS, optional — spec 3.6).

**Phasing**: Phase 0 is four spikes whose findings fix engine version, catalogue source, graph
format and renderer. Task 7 is a gate: the plan is revised against the spike findings before any
engine-facing task starts. Phase 1 tasks that do not depend on the spikes may run in parallel with
Phase 0.

---

## Revisions after Phase 0 (Task 7 gate, 2026-10-23)

Findings are in `docs/devtools/spikes/`. What changed in this plan:

- **Engine pinned**: Meshroom 2025.1.0; catalogue shipped as package data at
  `src/reconstruct_anything/engine/catalogues/2025.1.0.json` (loaded with `load_catalogue()`)
  (103 nodes). Never use `meshroom_batch --cache` (ignored; falls back to `/tmp/MeshroomCache`).
- **Graphs** (Task 15): template-style `.mg` written from the catalogue; node cache folders
  resolved with the source-tag graph code in one isolated module; image paths are part of every
  uid, so a Job's working images live at fixed paths.
- **Runner** (Task 18): cancel and stale-status handling spelled out from Spike 2 — signalling
  `meshroom_compute` alone orphans the AliceVision child and blocks the next run.
- **Rendering** (Tasks 21, 22, 24): moderngl + EGL, camera convention from Spike 3; Meshroom's
  OBJ meshes are in a frame flipped to `(x, -y, -z)` relative to the SfM frame.
- **Fixtures**: SfM is not bit-reproducible, so deterministic tests use committed fixtures only. A
  mesh fixture with matching cameras (Task 20) and a synthetic object-on-floor scene (Task 22)
  are added, since the sample dataset is a tree trunk, not an object on a floor.
- **Masking** (Task 23): evaluate the release's bundled image-segmentation nodes before adding SAM 2.
- **Approvals** (Task 28): elicitation supported by Claude Code; live check added.

## Revisions after the xylophone captures (2026-10-29)

On both xylophone captures, OpenMVS densification and meshing run on Meshroom's SfM gave far
cleaner meshes than Meshroom's own Meshing (crisp keys, frames and thin legs; little invented
background), while Meshroom's filtered depth maps fused into a coloured cloud kept more thin,
weakly-seen parts (a vibraphone's short resonator tubes). Task 32 adds OpenMVS as a second dense
engine behind the Runner port and makes the fused Meshroom dense cloud a first-class output. It is
numbered 32 to keep existing task ids stable but runs before Task 27, so the agent surface,
playbook, end-to-end runs and coverage include it.

- **Decisions (2026-11-03)**, the user: "Happy with recommendations for 2 and 3".
  - **Job limits are the user's**: `create_job` with every hard limit at or below the defaults
    creates silently. Limits above them, or unlimited, are asked through the approvals dialog
    (or relayed: nothing is created until `create_job` is called again with the verbatim reply,
    the decision and the returned `request` token). Not approved, each raised limit falls back to
    its default. A second open job over the same photos also needs approval, as does a fresh
    job after the last one over them ended with a hard limit used up or a declined approval;
    not approved, it is refused and the decline is recorded on that job. No tool raises an
    existing job's limits. Spec 3.1 and 4.3.
  - **Default evidence tier by stage**: `get_evidence` defaults to tier 1 for S1 and tier 2 for
    a run that built a mesh or dense cloud; an explicit tier wins; a default tier 2 falls back to
    tier 1 with a note while rendering is refused (a live run). Spec 5.1 updated, so it and this
    plan agree.

## Phase 0 — scaffold and spikes

### Task 1: Project scaffold

**Goal**: an installable, testable, empty package on both hosts.

**Files**:
- Create: `pyproject.toml`, `README.md`, `.gitignore`, `src/reconstruct_anything/__init__.py`
- Create: `tests/conftest.py` (registers `engine` and `gpu` markers; skips them unless
  `RA_ENGINE_TESTS=1`)
- Create: `scripts/sync-enzo.sh` (push to the `enzo` remote and run `uv sync` there)

**Steps**: create package with `uv init --package`; add dev deps; configure ruff and pytest; add
the enzo remote and set `receive.denyCurrentBranch=updateInstead` on enzo's working copy; commit.

**Verify**: `uv run pytest -q && uv run ruff check . && scripts/sync-enzo.sh && ssh enzo 'cd ~/src/personal/ReconstructAnything && uv run pytest -q'`

**Acceptance Criteria**:
- [ ] `uv run pytest` passes (zero tests collected is fine) on both hosts
- [ ] engine/gpu-marked tests are skipped by default and run with `RA_ENGINE_TESTS=1`

### Task 2: Spike 0 — engine version on the GTX 980

**Goal**: a pinned, working engine install on enzo with GPU depth maps, and a written finding.

**Files**:
- Create: `docs/devtools/spikes/2026-10-spike0-engine.md`
- Create: `scripts/spikes/check_cuda_arch.sh` (lists GPU architectures in an install's CUDA libraries)

**Steps**, in order, stopping at the first that works:
1. Download the official prebuilt Meshroom Linux release into
   `~/opt/meshroom-<version>` on enzo; check its bundled depth-map library includes `sm_52`; run
   its photogrammetry pipeline on Meshroom's sample dataset (`alicevision/dataset_monstree`) through
   DepthMap.
2. Fallback: confirm `meshroom-bin` 2021.1 runs the same dataset through DepthMap headless.
3. Last resort: record what a CUDA 12 container build would need, and stop for a decision.

Record: chosen version, install path, headless entry points, wall-clock per stage on the sample
dataset, peak VRAM (via `nvidia-smi` sampling). Also record whether the stalled `yay -S meshroom`
build should be cancelled (ask the user; do not cancel it unasked).

**Verify**: the spike doc names a version that produced a non-empty depth-map folder on enzo, with
the command used.

**Acceptance Criteria**:
- [ ] One engine version pinned, with install path and headless commands documented
- [ ] Sample-dataset stage timings and peak VRAM recorded (seed data for the Cost Model)

**Dependencies**: Task 1

### Task 3: Spike 1 — catalogue source

**Goal**: a script that dumps the pinned engine's node catalogue to JSON.

**Files**:
- Create: `scripts/spikes/dump_catalogue.py`
- Create: `docs/devtools/spikes/2026-10-spike1-catalogue.md`
- Create: `tests/fixtures/catalogue/<version>.json` (the dump, committed as a fixture)

**Steps**: try, in order: the pinned release's Python node descriptors; the matching Meshroom source
tag's `meshroom/nodes/aliceVision/*.py` loaded with a stubbed `meshroom.core`; AliceVision CLI
`--help` output. Dump node type, parameter name, type, default, range/choices, group (advanced or
not), description.

**Verify**: `uv run python scripts/spikes/dump_catalogue.py --out /tmp/cat.json && python -c "import json;d=json.load(open('/tmp/cat.json'));assert 'DepthMap' in d['nodes']"` (on enzo)

**Acceptance Criteria**:
- [ ] Every node in the default photogrammetry pipeline is present with its parameters
- [ ] The doc states which source worked and its known gaps

**Dependencies**: Task 2

### Task 4: Spike 2 — headless graph execution to a stage

**Goal**: a generated graph that runs headless up to StructureFromMotion, with known output
locations and formats.

**Files**:
- Create: `scripts/spikes/run_to_sfm.py`
- Create: `docs/devtools/spikes/2026-10-spike2-graph.md`
- Create: `tests/fixtures/sample_sfm/` (small committed outputs: SfM in JSON form, sparse PLY,
  camera poses — via a ConvertSfMFormat node if the engine writes Alembic by default)

**Steps**: write a graph (`.mg`) programmatically, override two parameters, run it to SfM with the
pinned version's headless CLI, find each node's cache folder from its parameters, and confirm a
second run with an unchanged upstream reuses the cache. Record how to: run to a given node, read
progress and logs, cancel, and detect node failure.

**Verify**: the script, run twice on enzo, completes S1 and the second run reports cached nodes.

**Acceptance Criteria**:
- [ ] Generated graph runs to SfM headless; output paths are derivable without parsing logs
- [ ] Cache reuse across runs confirmed; cancel and failure detection documented
- [ ] Fixture SfM outputs committed for deterministic tests

**Dependencies**: Tasks 2, 3

### Task 5: Spike 3 — headless rendering on enzo

**Goal**: a chosen renderer that produces PNGs of a point cloud and a mesh from given camera poses
on enzo without a display.

**Files**:
- Create: `scripts/spikes/render_headless.py`
- Create: `docs/devtools/spikes/2026-10-spike3-render.md`

**Steps**: try candidate renderers (EGL-backed offscreen rendering first, then a software
fallback) on the Task 4 fixture mesh/points; render from a solved camera pose with its intrinsics;
check the render overlays the source photo; time it.

**Verify**: `ssh enzo 'cd ~/src/personal/ReconstructAnything && uv run python scripts/spikes/render_headless.py --out /tmp/r.png'` writes a non-blank PNG over SSH (no display).

**Acceptance Criteria**:
- [ ] Renderer chosen and pinned in `pyproject.toml`
- [ ] Render from a solved camera visibly aligns with its photo (overlay saved in the spike doc)

**Dependencies**: Task 4 (fixture), Task 1

### Task 6: Spike — MCP elicitation support

**Goal**: know whether approvals can be asked by the server directly.

**Files**:
- Create: `scripts/spikes/elicit_server.py` (minimal MCP server with one tool that elicits)
- Create: `docs/devtools/spikes/2026-10-spike-elicitation.md`

**Steps**: register the minimal server with Claude Code, call the tool, observe whether the user is
prompted; record the result and the fallback decision (spec section 6).

**Verify**: spike doc states supported / not supported with the observed behaviour.

**Acceptance Criteria**:
- [ ] Approval mechanism decided: elicitation or "relayed by agent"

**Dependencies**: Task 1

### Task 7: Gate — revise this plan against spike findings

**Goal**: Phases 2–5 reflect the real engine version, catalogue format, graph mechanics and
renderer.

**Files**:
- Modify: `docs/devtools/plans/2026-10-23-reconstruct-anything-v1.md`
- Modify: `docs/devtools/specs/2026-10-23-reconstruct-anything-design.md` (section 9/10 findings)

**Steps**: update file lists, verify commands and acceptance criteria of Tasks 14–28 for what the
spikes found; get user sign-off before continuing.

**Verify**: user has approved the revised plan.

**Acceptance Criteria**:
- [ ] No engine-facing task still assumes an unverified mechanism

**Dependencies**: Tasks 2–6

---

## Phase 1 — core domain (no engine, no GPU)

Tasks 8–13 depend only on Task 1 and can proceed during Phase 0.

### Task 8: Job, Budget and Ledger

**Goal**: create, persist, reopen and inspect a Job; every mutation lands in an append-only ledger.

**Files**:
- Create: `src/reconstruct_anything/job/job.py`, `job/budget.py`, `job/ledger.py`, `job/__init__.py`
- Test: `tests/job/test_job.py`, `tests/job/test_budget.py`, `tests/job/test_ledger.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/job -x`

**Acceptance Criteria**:
- [ ] A Job created with prompt, data path, optional goals and budget reopens from disk identically
- [ ] Ledger entries carry timestamp, actor (agent/user/server), action and stated reason; existing entries cannot be rewritten
- [ ] Budget reports used/remaining for iterations, wall-clock, GPU-hours (hard) and tokens, images (advisory)
- [ ] Ask-threshold and plateau length (default 3) are stored per Job
- [ ] Approvals record their source: "user (elicited)" or "relayed by agent"

**Dependencies**: Task 1

### Task 9: Storage policy and disk checks

**Goal**: know free space and per-experiment usage, and refuse work that would breach the floor.

**Files**:
- Create: `src/reconstruct_anything/storage/policy.py`, `storage/usage.py`, `storage/__init__.py`
- Test: `tests/storage/test_policy.py`, `tests/storage/test_usage.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/storage -x`

**Acceptance Criteria**:
- [ ] Policy loads hot root, archive root, free-space floor and optional per-Job quota from config, with enzo defaults
- [ ] A disk check given an estimated size answers allowed / refused-with-reason against floor and quota
- [ ] An unmounted archive root is reported as unavailable, never written into as a plain directory
- [ ] Usage is reported per Job and per experiment

**Dependencies**: Task 1

### Task 10: Image Set and Capture Inspector

**Goal**: load a photo folder and produce Findings with severity, affected images and evidence.

**Files**:
- Create: `src/reconstruct_anything/capture/image_set.py`, `capture/inspector.py`, `capture/findings.py`, `capture/__init__.py`
- Test: `tests/capture/test_image_set.py`, `tests/capture/test_inspector.py`
- Create: `tests/fixtures/images/` (small synthetic JPEGs incl. one with EXIF focal of an ultra-wide, one blurred, one with a trailing motion-photo payload)

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/capture/test_image_set.py tests/capture/test_inspector.py -x`

**Acceptance Criteria**:
- [ ] Per-image facts: EXIF focal length, lens identity, resolution, motion-photo flag, content hash
- [ ] Findings for blur, exposure spread, lens/focal switches, near-duplicates and motion-photo payloads
- [ ] Ultra-wide frames mixed into a main-camera set are flagged as a lens switch (spec test 6)
- [ ] Inspector suggests a small set of images worth the agent's attention (contact sheet + outliers)

**Dependencies**: Task 1

### Task 11: Curation and image sampling

**Goal**: named image selections with normalised working copies, and budgeted image sampling for
the agent.

**Files**:
- Create: `src/reconstruct_anything/capture/curation.py`, `capture/sampling.py`
- Test: `tests/capture/test_curation.py`, `tests/capture/test_sampling.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/capture/test_curation.py tests/capture/test_sampling.py -x`

**Acceptance Criteria**:
- [ ] Source images are byte-identical after curation (spec test 5)
- [ ] Working copies of motion photos open as plain JPEGs with EXIF preserved
- [ ] Selections record included images and a reason for each exclusion; several coexist on a Job
- [ ] Contact sheets are composited server-side at capped resolution and debit the Job's image budget

**Dependencies**: Tasks 8, 10

### Task 12: Scene Assessment record

**Goal**: the agent's scene traits, confidence and doubts are stored and cite their evidence.

**Files**:
- Create: `src/reconstruct_anything/capture/scene_assessment.py`
- Test: `tests/capture/test_scene_assessment.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/capture/test_scene_assessment.py -x`

**Acceptance Criteria**:
- [ ] Traits come from a fixed vocabulary shared with the Recipe Library; unknown traits are rejected with the valid list
- [ ] Each trait cites finding ids and/or image ids that exist on the Job
- [ ] Assessments are versioned; the latest is current and earlier ones remain readable

**Dependencies**: Tasks 8, 10

### Task 13: Recipe Library

**Goal**: versioned, data-defined recipes with traits, rationale, effects, conflicts and supported
engine versions.

**Files**:
- Create: `src/reconstruct_anything/engine/recipes.py`, `engine/__init__.py`
- Create: `src/reconstruct_anything/engine/recipes/thin-structures.yaml`, `reflective.yaml`, `textured-background.yaml`, `low-vram.yaml`, `draft.yaml`
- Test: `tests/engine/test_recipes.py`

**Steps**: TDD — write failing test → implement → verify → commit. Starter recipe parameter names
are filled in from the Task 3 catalogue fixture once available; until then tests use a fixture
recipe set.

**Verify**: `uv run pytest tests/engine/test_recipes.py -x`

**Acceptance Criteria**:
- [ ] Each recipe declares targeted traits, parameter changes each with a reason, expected effect on time/VRAM/noise, conflicts, supported engine versions
- [ ] Composing two conflicting recipes is rejected naming the conflict (spec test 2)
- [ ] A recipe not supporting the pinned engine version is rejected
- [ ] Every starter recipe validates against the shipped catalogue (`load_catalogue()`), using exact
      catalogue paths (e.g. `DepthMap.sgm.sgmWSH`, `DepthMapFilter.minNumOfConsistentCams`,
      `DepthMap.tiling.tileBufferWidth`) — no names from memory or forum advice

**Dependencies**: Task 1 (Task 3 for real parameter names)

---

## Phase 2 — engine and experiments

### Task 14: Engine Catalogue

**Goal**: load the pinned catalogue and validate / search parameters.

**Files**:
- Create: `src/reconstruct_anything/engine/catalogue.py`
- Test: `tests/engine/test_catalogue.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/engine/test_catalogue.py -x`

**Acceptance Criteria**:
- [ ] Loads the Task 3 dump; reports engine version
- [ ] An unknown or misspelt node/parameter is rejected with nearest valid names (spec test 1)
- [ ] Values are checked against type and range/choices
- [ ] Search by keyword returns nodes/parameters with defaults and descriptions

**Dependencies**: Tasks 3, 7

### Task 15: Pipeline Configuration

**Goal**: compose base pipeline + recipes + overrides + selection + mask set + target stage into a
validated, fingerprinted graph.

**Files**:
- Create: `src/reconstruct_anything/engine/pipeline_config.py`, `engine/stages.py`, `engine/graph_writer.py`
- Create: `src/reconstruct_anything/engine/meshroom_api.py` (the only module that imports Meshroom's
  source-tag code: shims, graph load, uid / cache-folder resolution; promoted from
  `scripts/spikes/run_to_sfm.py`)
- Test: `tests/engine/test_pipeline_config.py`, `tests/engine/test_graph_writer.py`,
  `tests/engine/test_meshroom_api.py` (`engine` marker: needs the source tag on enzo)

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/engine/test_pipeline_config.py tests/engine/test_graph_writer.py -x && ssh enzo 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 uv run pytest tests/engine/test_meshroom_api.py -x'`

**Acceptance Criteria**:
- [ ] Stages S1–S4 map to engine nodes per the Task 4 findings
- [ ] Changing a dense-only parameter invalidates only dense-and-later stages (spec test 3)
- [ ] Identical configurations produce identical fingerprints (spec test 10)
- [ ] The written graph is template-style (`header.template: true`, pinned `nodesVersions`,
      complete groups), contains only the nodes the target stage needs plus ConvertSfMFormat for S1
- [ ] The resolved `{node name: cache folder}` map matches what the engine computes for
      `tests/fixtures/sample_sfm/project.mg`; a `CompatibilityNode` is a validation error
- [ ] Node names stay stable (`<Type>_1`) between parent and child configurations
- [ ] Image paths in the graph are the Job's fixed working paths, never temporary or symlinked

**Dependencies**: Tasks 13, 14

### Task 16: Experiment model and hard rules

**Goal**: experiments with hypothesis, lineage and state machine; the server's hard rules enforced.

**Files**:
- Create: `src/reconstruct_anything/experiments/experiment.py`, `experiments/rules.py`, `experiments/__init__.py`
- Test: `tests/experiments/test_experiment.py`, `tests/experiments/test_rules.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/experiments/test_experiment.py tests/experiments/test_rules.py -x`

**Acceptance Criteria**:
- [ ] States and transitions match spec 4.2; invalid transitions are rejected
- [ ] A run experiment's record is immutable
- [ ] Over-budget start refused without a recorded approval; S3 refused without an evaluated S2 in its lineage unless an override reason is given (spec test 4)
- [ ] Start refused when the disk estimate breaches the floor (spec test 11, first half)
- [ ] Lineage tree lists hypothesis, status and headline metrics per experiment

**Dependencies**: Tasks 8, 9, 15

### Task 17: Cost Model

**Goal**: time, VRAM and disk estimates per stage with uncertainty, learning from history.

**Files**:
- Create: `src/reconstruct_anything/experiments/cost_model.py`
- Create: `src/reconstruct_anything/experiments/cost_seed.json` (from Task 2 timings)
- Test: `tests/experiments/test_cost_model.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/experiments/test_cost_model.py -x`

**Acceptance Criteria**:
- [ ] Estimates cover only stages a configuration invalidates
- [ ] Uncertainty narrows as completed experiments are recorded
- [ ] Disk estimate is produced alongside time and VRAM
- [ ] Seeded from the Spike 0 stage timings (mini6: DepthMap 45 s and +1.2 GiB VRAM at defaults)
- [ ] VRAM admission uses free VRAM measured at start time (the desktop holds ~2 GiB and varies),
      and covers every GPU node: DepthMap, and FeatureExtraction when GPU SIFT is enabled (~1.4 GiB)

**Dependencies**: Tasks 2, 15

### Task 18: Meshroom Runner and failure classification

**Goal**: run a configuration to a stage asynchronously on enzo, report progress, classify failures,
survive server restarts.

**Files**:
- Create: `src/reconstruct_anything/experiments/runner.py` (port), `experiments/meshroom_runner.py`, `experiments/failures.py`
- Test: `tests/experiments/test_failures.py` (log fixtures), `tests/experiments/test_meshroom_runner.py` (`engine` marker)

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/experiments/test_failures.py -x && ssh enzo 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 uv run pytest tests/experiments/test_meshroom_runner.py -x'`

**Acceptance Criteria**:
- [ ] Start returns immediately; wait-with-timeout returns progress, current node and a log excerpt
- [ ] Failures classified: out of GPU memory, SfM not converged, too few cameras, empty dense cloud, out of disk, other — each with suggested remedies; never retried automatically
- [ ] Free space is monitored during a run; reaching the floor cancels cleanly as out of disk (spec test 11)
- [ ] A server killed mid-run reattaches to the run on Job reopen (spec test 9)
- [ ] A forced OOM is classified with a remedy and not retried (spec test 14)
- [ ] Runs `meshroom_compute <experiment>/project.mg --cache <job>/cache --toNode <stage leaf>`
      on a copy of the project file (the engine rewrites the file it is given); never `meshroom_batch --cache`
- [ ] Launched via a new process session; a per-job lock refuses a second concurrent run
- [ ] Progress and "cached vs computed" come from per-node status files in the precomputed folders
      (stdout is block-buffered); failure reports the first non-SUCCESS node, its return code and log tail
- [ ] Cancel sends SIGTERM to the AliceVision children of `meshroom_compute`, found by parent PID —
      never by command-line pattern matching — or SIGINT when it is between nodes; then records
      "cancelled" and deletes the run's non-SUCCESS node folders so the next run starts clean
- [ ] Reopening a Job with stale SUBMITTED/RUNNING status files and no live process cleans them up

**Dependencies**: Tasks 4, 16

### Task 19: Engine integration on the sample dataset

**Goal**: the sample dataset runs to S2 through the domain layer within the default budget.

**Files**:
- Test: `tests/integration/test_sample_dataset.py` (`engine` marker)

**Steps**: write the test; run on enzo; record timings into the cost history.

**Verify**: `ssh enzo 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 uv run pytest tests/integration/test_sample_dataset.py -x'`

**Acceptance Criteria**:
- [ ] Spec test 13 passes; a child experiment changing only dense parameters reuses S1

**Dependencies**: Tasks 17, 18

---

## Phase 3 — evaluation

### Task 20: Output readers and Metrics

**Goal**: stage metrics computed from engine outputs, with deltas from a parent.

**Files**:
- Create: `src/reconstruct_anything/evaluation/outputs.py`, `evaluation/metrics.py`, `evaluation/__init__.py`
- Create: `tests/fixtures/sample_mesh/` (from the Spike 0 run on enzo: decimated mesh, its own SfM
  as JSON, a dense-point subset; ≤ 5 MB; README with provenance)
- Test: `tests/evaluation/test_metrics.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/evaluation/test_metrics.py -x`

**Acceptance Criteria**:
- [ ] S1, S2/S3 and S4 metrics per spec 5.2 computed from fixtures
- [ ] On-object share computed when an Object Frame or Mask Set exists, reported absent otherwise
- [ ] Deltas from a parent experiment are reported
- [ ] SfM JSON is parsed with every value as a string; S1 statistics read from the SfM node's `stats.json`
- [ ] Dense clouds are converted with `aliceVision_convertSfMFormat --describerTypes unknown`
      (with `LD_LIBRARY_PATH` and `ALICEVISION_ROOT` set), and the camera-centre points it appends are dropped

**Dependencies**: Tasks 4, 7

### Task 21: Renderer and fixed views

**Goal**: contact sheets of point cloud and mesh from the fixed viewpoint set, framed on the Object
Frame.

**Files**:
- Create: `src/reconstruct_anything/render/__init__.py`, `render/cameras.py` (AliceVision camera
  loading and convention mapping), `render/renderer.py` (moderngl/EGL; promoted from
  `scripts/spikes/render_headless.py`), `src/reconstruct_anything/evaluation/views.py`
- Test: `tests/render/test_cameras.py` (no GPU), `tests/render/test_renderer.py` (`gpu` marker),
  `tests/evaluation/test_views.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/render/test_cameras.py tests/evaluation/test_views.py -x && ssh enzo 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 uv run pytest tests/render/test_renderer.py -x'`

**Acceptance Criteria**:
- [ ] The view set (top, front, back, two sides, two obliques, low oblique) is identical across a Job's experiments
- [ ] A contact sheet is one composited image at capped resolution and debits the image budget
- [ ] Renders from a solved camera's pose and intrinsics are supported (used by reprojection)
- [ ] Camera mapping (camera-to-world rotation read row-major, OpenCV axes, principal point as an
      offset from the image centre, radial k3 distortion, no EXIF rotation) reprojects the fixture
      landmarks with median error under 1 px, tested without a GPU
- [ ] Meshroom OBJ meshes are flipped `(x, -y, -z)` into the SfM frame on load
- [ ] Unsupported camera models are rejected with a clear error
- [ ] PNGs are encoded only for images the agent is shown; masks and depth stay in memory

**Dependencies**: Tasks 5, 11

### Task 22: Object Frame

**Goal**: derive, adjust and accept the Object Frame from the sparse reconstruction (spec 3.5.1).

**Files**:
- Create: `src/reconstruct_anything/evaluation/object_frame.py`
- Create: `tests/fixtures/synthetic_scene.py` (generates a seeded object-on-floor scene: floor plane
  points, a box-shaped body on four thin legs, a ring of cameras aimed at it; with and without leg points)
- Test: `tests/evaluation/test_object_frame.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/evaluation/test_object_frame.py -x`

**Acceptance Criteria**:
- [ ] Centre from optical-axis convergence; floor plane fitted; object cluster boxed and oriented to the floor normal
- [ ] With leg points the box reaches the floor; with them removed it stops short and reports it (spec test 7)
- [ ] Adjustments in object-relative terms (extend/shrink a face by a fraction) produce a new frame version
- [ ] Proposal returns one annotated top+side render sheet

**Dependencies**: Tasks 20, 21

### Task 23: Masking

**Goal**: mask sets seeded from the Object Frame, with optional segmenter refinement that cannot
drop reconstructed parts.

**Files**:
- Create: `src/reconstruct_anything/capture/masking.py`, `capture/segmenter.py` (segmenter adapter)
- Create: `docs/devtools/spikes/2026-10-segmenter-choice.md` (first step: evaluate the release's
  bundled image-segmentation nodes — 6 nodes in the catalogue — against SAM 2 for box-prompted
  object masks on the sample and xylophone photos; pick one)
- Test: `tests/capture/test_masking.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/capture/test_masking.py -x`

**Acceptance Criteria**:
- [ ] Projecting the Object Frame into each solved camera yields a coarse mask per image
- [ ] A refined mask is the union of the segmenter's mask and the dilated projection of the object's points
- [ ] The segmenter never runs on the GPU while an engine run is active; if it is an engine node,
      it goes through the same VRAM admission and runner as other nodes
- [ ] Mask sets record provenance and coverage; a composited overlay spot-check is available

**Dependencies**: Task 22

### Task 24: Reprojection

**Goal**: per-camera comparison of the model against the photos, with a sampled composite for the
agent.

**Files**:
- Create: `src/reconstruct_anything/evaluation/reprojection.py`
- Test: `tests/evaluation/test_reprojection.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/evaluation/test_reprojection.py -x`

**Acceptance Criteria**:
- [ ] With masks: silhouette agreement and "present in photo, missing in model" score per camera
- [ ] Removing part of a fixture mesh raises the missing score only for cameras that see it (spec test 8)
- [ ] Default sample is 4 spread cameras plus the 2 worst, composited into one image with missing regions highlighted
- [ ] Without masks, overlays only, and the evidence says so

**Dependencies**: Tasks 21, 23

### Task 25: Evidence, comparison and goals

**Goal**: one Evidence bundle per experiment, diffs between experiments, and goal verdicts.

**Files**:
- Create: `src/reconstruct_anything/evaluation/evidence.py`, `evaluation/goals.py`
- Test: `tests/evaluation/test_evidence.py`, `tests/evaluation/test_goals.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/evaluation/test_evidence.py tests/evaluation/test_goals.py -x`

**Acceptance Criteria**:
- [ ] Tier 1 (numbers) by default; tier 2/3 only on request (the MCP tool's default follows the
  stage since 2026-11-03: spec 5.1)
- [ ] Every bundle records what was sampled and why
- [ ] Comparing two experiments gives metric deltas and same-view render pairs
- [ ] Goals: presence and completeness verdicts with evidence references; dimensional goals evaluate to cannot-evaluate

**Dependencies**: Tasks 20, 21, 24

---

## Phase 4 — storage lifecycle

### Task 26: Pruning and archiving

**Goal**: retention classes, safe pruning with reference counting, auto-prune at Job end, archive
to the NTFS disk, and a CLI.

**Files**:
- Create: `src/reconstruct_anything/storage/prune.py`, `storage/archive.py`, `src/reconstruct_anything/cli.py`
- Modify: `pyproject.toml` (console script `reconstruct-anything`)
- Test: `tests/storage/test_prune.py`, `tests/storage/test_archive.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/storage -x && uv run reconstruct-anything prune --dry-run --job tests/fixtures/job_with_experiments`

**Acceptance Criteria**:
- [ ] Ending a Job prunes failed and superseded experiments to evidence-only; best and pinned are kept (spec test 12)
- [ ] No cache entry used by a kept, queued or running experiment is deleted
- [ ] Pruned experiments are marked pruned and re-run from their record
- [ ] Dry run lists items and sizes; deletion outside auto-prune happens only on request
- [ ] Archiving is deferred when the archive root is unavailable

**Dependencies**: Tasks 9, 16

---

## Phase 4b — second dense engine

### Task 32: OpenMVS dense engine

**Goal**: OpenMVS as an alternative dense engine for S3/S4 on Meshroom's SfM, run, cached, costed
and evaluated like Meshroom stages, plus a fused dense cloud from Meshroom's depth maps, so the
agent can choose (or compare) engines per object.

**Files**:
- Create: `docs/devtools/spikes/2026-10-openmvs.md` (first step: build a current pinned OpenMVS
  release in a container — CPU build, and a CUDA 12.x build if its densifier supports sm_52 —
  and compare it with the 2019 `openmvs/openmvs-ubuntu` image on the redux xylophone capture:
  time, peak RAM/VRAM, dense and mesh quality; pick the build and record the parameter set)
- Create: `docker/openmvs/Dockerfile` (pinned tag and dependencies)
- Create: `src/reconstruct_anything/engine/openmvs/` — `export.py` (SfM + PrepareDenseScene
  undistorted images → COLMAP dense workspace: PINHOLE cameras, world-to-camera poses, tracks),
  `catalogue.py` (tool options read from the pinned build's `--help`, shipped as package data like
  the Meshroom catalogue), `runner.py` (adapter behind the Runner port)
- Create: `src/reconstruct_anything/evaluation/dense_cloud.py` (fuse filtered depth maps into a
  coloured PLY)
- Modify: `engine/stages.py`, `pipeline_config.py`, `fingerprint.py`, `cost_model.py`,
  `evaluation/outputs.py` (dense-engine choice, OpenMVS outputs, frames)
- Test: `tests/engine/test_openmvs_export.py`, `tests/engine/test_openmvs_config.py`,
  `tests/experiments/test_openmvs_runner.py` (beside the runner fakes),
  `tests/evaluation/test_dense_cloud.py`, `tests/evaluation/test_engine_comparison.py`; engine
  test `tests/integration/test_openmvs_sample.py`

**Steps**: spike → TDD per module (failing test → implement → verify) → engine test on enzo →
commit

**Verify**: `uv run pytest tests/engine/test_openmvs_export.py tests/engine/test_openmvs_config.py
tests/experiments/test_openmvs_runner.py tests/evaluation/test_dense_cloud.py -x`; on enzo,
`RA_ENGINE_TESTS=1 uv run pytest tests/integration/test_openmvs_sample.py` on the mini6 sample

**Acceptance Criteria**:
- [ ] A Pipeline Configuration chooses the dense engine (`meshroom` default, `openmvs`); OpenMVS
      runs Densify → ReconstructMesh → RefineMesh → TextureMesh from an S1 parent's SfM and
      PrepareDenseScene images, with options validated against the OpenMVS catalogue
- [ ] Export round-trips: a synthetic solve written as a COLMAP workspace reprojects its points to
      the same pixels (portrait and off-centre principal point); tracks and poses survive
- [ ] OpenMVS runs go through the run lock, the machine-wide GPU lock when CUDA is used, the cost
      model (per-tool rates learned from logs) and cancellation (container stopped, no orphans);
      outputs are cached write-once by fingerprint (SfM identity, images, options, OpenMVS build)
- [ ] OpenMVS outputs are read in the SfM frame (no OBJ flip); textured meshes export as OBJ with a
      material that viewers show opaque; Metrics, Renders and Reprojection accept them
- [ ] Fused dense cloud: Meshroom's filtered depth maps (Euclidean distance along the pixel ray)
      back-projected with the solved cameras, voxel-merged with a minimum support, coloured from the
      undistorted images; a test checks the ray-distance convention against a synthetic depth map
- [ ] Engine comparison is recorded as evidence: the same S1 parent, per-engine time and quality,
      so the agent can pick per object (cleaner OpenMVS meshes vs. more complete fused clouds on
      thin parts)

**Gotchas from the manual runs**: run each tool with the workspace as working directory and
relative paths (an absolute input with `--working-folder` crashed the 2019 build; a non-writable
working folder silently discarded every depth map); the 2019 build's `TextureMesh` cannot take a
separate mesh file; its MTL writes `Tr 1.0`, which some viewers read as fully transparent.

**Dependencies**: Tasks 18, 20, 22, 24

## Phase 5 — agent surface

### Task 27: MCP server — Job, Capture, Engine, Storage tools

**Goal**: an MCP server exposing those tool groups and the read-only resources.

**Files**:
- Create: `src/reconstruct_anything/mcp/server.py`, `mcp/tools_job.py`, `mcp/tools_capture.py`, `mcp/tools_engine.py`, `mcp/tools_storage.py`, `mcp/__init__.py`
- Test: `tests/mcp/test_tools_job.py`, `tests/mcp/test_tools_capture.py`, `tests/mcp/test_tools_engine.py`, `tests/mcp/test_tools_storage.py`

**Steps**: TDD — write failing test (in-process MCP client) → implement → verify → commit

**Verify**: `uv run pytest tests/mcp -x`

**Acceptance Criteria**:
- [ ] Tools per spec 6 for these groups; every mutation writes a ledger entry with the stated reason
- [ ] Image-returning tools report image budget used and remaining
- [ ] Errors name the problem and valid alternatives
- [ ] Recipes, ledger and report are exposed as resources

**Dependencies**: Tasks 8–15, 26

### Task 28: MCP server — Experimentation, Evaluation, approvals

**Goal**: the remaining tool groups, including approvals per the Task 6 decision.

**Files**:
- Create: `src/reconstruct_anything/mcp/tools_experiments.py`, `mcp/tools_evaluation.py`, `mcp/approvals.py`
- Test: `tests/mcp/test_tools_experiments.py`, `tests/mcp/test_tools_evaluation.py`, `tests/mcp/test_approvals.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/mcp -x`

**Acceptance Criteria**:
- [ ] Propose never runs; start enforces hard rules and returns immediately; wait has a timeout
- [ ] Object-frame propose/adjust/accept, evidence, reprojection, render view, compare, goals all available
- [ ] Approvals are elicited from the user where supported, otherwise recorded as "relayed by agent"
- [ ] Declined and cancelled elicitations both block the run; only an accept counts as approval
- [ ] Live check in Claude Code on enzo with the user: the dialog appears, and a decline blocks the run

**Dependencies**: Tasks 16–25, 27

### Task 29: Playbook prompt and Report

**Goal**: the `reconstruct` MCP prompt encoding the agent's operating rules, and the Markdown
report writer.

**Files**:
- Create: `src/reconstruct_anything/mcp/playbook.md`, `mcp/prompts.py`, `src/reconstruct_anything/report.py`,
  `src/reconstruct_anything/deliverables.py` (per-object cuts)
- Test: `tests/test_report.py`, `tests/mcp/test_prompts.py`, `tests/test_deliverables.py`

**Steps**: TDD — write failing test → implement → verify → commit

**Verify**: `uv run pytest tests/test_report.py tests/mcp/test_prompts.py tests/test_deliverables.py -x`

**Acceptance Criteria**:
- [ ] Playbook covers evidence tiers, when to ask (spec 4.3), hypotheses, stopping (spec 4.4) and the token/image budgets
- [ ] Report contains best experiment and artefacts, lineage narrative, approvals, capture advice and open issues
- [ ] Ending a Job writes the report and triggers auto-prune
- [ ] Per-object deliverables: for each Object Frame target (the object, a neighbour), the best
      dense cloud(s) and mesh(es) — untextured and textured, from either dense engine — are cut to
      that object with the floor removed, in the SfM frame (Meshroom OBJs flipped back), with UVs
      and materials kept; the report lists them with dimensions and top-above-floor height
- [ ] Separating close objects: box crops are used when targets' boxes do not overlap; when they
      do, the cut is a plane (a line in plan view, along the floor normal) through the gap between
      the targets' plan-view footprints, chosen deterministically and recorded; if no clear gap
      exists the deliverable says the objects touch and offers the combined cut
- [ ] A plan-view and side-view preview per deliverable, and a test with two synthetic objects
      whose rotated boxes overlap but whose footprints are separable by a line

**Context**: on the xylophone captures, a xylophone tucked under a vibraphone's overhang made box
crops include part of the other instrument; a single line in plan view separated them cleanly
(2026-10-29).

**Dependencies**: Tasks 26, 28, 32

### Task 30: End-to-end runs (user-judged)

**Goal**: v1 success criteria checked on real captures.

**Files**:
- Create: `docs/devtools/e2e/xylophone.md`, `docs/devtools/e2e/easy-capture.md` (run notes)
- Create: `.mcp.json` example for Claude Code on enzo in `README.md`

**Steps**: register the server with Claude Code on enzo; run the xylophone Job and an easy-capture
Job; record the agent's decisions, cost and outcome; the user judges.

**Verify**: user sign-off on both run notes.

**Acceptance Criteria**:
- [ ] Spec test 15 (xylophone) and spec test 16 (easy capture, no questions asked) judged passed by the user
- [ ] Recipes and playbook adjusted from what the runs taught, with tests updated

**Dependencies**: Task 29

### Task 31: Coverage

**Goal**: deterministic code is well covered and gaps are deliberate.

**Files**:
- Modify: `pyproject.toml` (coverage config, excluding spike scripts)
- Test: additions where gaps are found

**Steps**: run coverage; add tests for uncovered common paths; document deliberate exclusions
(engine/gpu-only paths).

**Verify**: `uv run pytest --cov=reconstruct_anything --cov-report=term-missing --cov-fail-under=85`

**Acceptance Criteria**:
- [ ] ≥85% line coverage on deterministic modules
- [ ] Exclusions listed in `pyproject.toml` with a reason each

**Dependencies**: Tasks 8–29
