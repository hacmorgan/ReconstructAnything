# Spike 2: headless graph execution to a stage

Date: 2026-10-23. Host: `enzo`. Engine: Meshroom 2025.1.0 (AliceVision 3.3.0), see Spike 0.
Script: `scripts/spikes/run_to_sfm.py`. Fixture: `tests/fixtures/sample_sfm/`.

## Summary

- **Generation:** we write a minimal **template-style `.mg`** (stdlib JSON, links and non-default
  values only). Meshroom's own graph code from the `v2025.1.0` source tag, imported under
  Python 3.12 as in Spike 1, then loads it, fills every default, computes each node's uid and
  saves the full project. The installed `meshroom_compute` runs that project unchanged: its own
  re-save is identical to ours, key for key.
- **Output folders without logs:** every node writes to `<cache>/<nodeType>/<uid>`. The uid
  comes from the graph alone, before anything runs, and does not depend on the cache path. Our
  uids matched the engine's for all 12 nodes of the Spike 0 project and for every graph in this
  spike.
- **Cache location:** `meshroom_compute project.mg --cache <job>/cache` works. Nothing was
  written to `/tmp/MeshroomCache`.
- **Cache reuse works as designed.** An unchanged rerun computes nothing (0.3 s). An SfM-only
  change recomputes only SfM and the converts. An upstream change cascades. A non-invalidating
  parameter recomputes nothing.
- **Failure:** `meshroom_compute` exits with 255, the failing chunk's status is `ERROR` with the
  tool's `returnCode`, and the downstream nodes go back to `NONE`. A plain rerun retries.
- **Cancel needs care.** AliceVision tools run in their own session, so signalling
  `meshroom_compute` alone orphans the tool, and SIGINT leaves the downstream nodes `SUBMITTED`,
  which blocks the next run. A clean recipe is under Cancel.
- **Verify run** (fresh job, run twice): run 1 computed all 7 nodes in 38.6 s. Run 2 reported
  all 7 as `cached`, with `Nodes to execute: []`.

## Graph generation and `.mg` essentials

Option (a), writing JSON directly, and option (b), Meshroom's Python API, are combined:

1. `build_graph()` writes `graph.mg`: a template with only links and overrides.
2. `resolve_graph()` loads it with `meshroom.core.graph.loadGraph` from the source tag (with
   `MESHROOM_NODES_PATH=<engine>/aliceVision/share/meshroom`, so the installed node definitions
   are used). It checks that every node is a real `Node` and not a `CompatibilityNode`, then
   saves `project.mg` with uids and all values, and returns `{node: internalFolder}`.
3. `meshroom_compute project.mg --cache …` executes the project.

The engine also accepts the minimal template directly. `meshroom_compute graph.mg --cache …`
found every node cached and rewrote the file in place as a full project, identical to our
`project.mg`. Step 2 is what gives us the folders up front.

### Format (fileVersion 2.0)

```json
{
  "header": {
    "releaseVersion": "2025.1.0",
    "fileVersion": "2.0",
    "template": true,
    "nodesVersions": {"CameraInit": "12.0", "FeatureExtraction": "1.3", "ImageMatching": "2.0",
                      "FeatureMatching": "2.0", "StructureFromMotion": "3.3", "ConvertSfMFormat": "2.0"}
  },
  "graph": {
    "FeatureExtraction_1": {
      "nodeType": "FeatureExtraction",
      "position": [200, 0],
      "inputs": {"input": "{CameraInit_1.output}", "describerPreset": "high"}
    },
    "ImageMatching_1": {
      "nodeType": "ImageMatching",
      "inputs": {"input": "{FeatureExtraction_1.input}", "featuresFolders": ["{FeatureExtraction_1.output}"]}
    }
  }
}
```

- **Required:** `header.fileVersion`, and per node `nodeType` and `inputs`. Node names are
  `<Type>_<n>`, and the loader orders nodes by that suffix.
- **`header.template: true` matters.** Without it the loader matches attribute names strictly,
  so every input must be present. A minimal file then gets a `DescriptionConflict` on most nodes,
  and each is "automatically upgraded" with warnings. It still worked, but it is noisy and fragile.
- **`nodesVersions`:** a missing entry means "the current version". A different major version is
  a `VersionConflict`. We write the pinned versions (from the catalogue `version`).
- **Optional:** `position` (GUI layout only, not part of the uid) and `releaseVersion`. `uid`,
  `internalFolder`, `parallelization`, `internalInputs` and `outputs` are written by the save.
- **Links:** an input whose value is the string `"{Node_1.attr}"` is an edge. List inputs take a
  list of links (`"matchesFolders": ["{FeatureMatching_1.output}"]`). Pass-through links follow
  the template (`ImageMatching.input = {FeatureExtraction_1.input}`).
- **Groups** serialize as nested objects (`"sgm": {"sgmScale": 3, …}`). Meshroom's own template
  serializer writes the **whole group** when any child differs. A partial group still loads
  with the right value and the right uid, but it logs a `DescriptionConflict` and an
  auto-upgrade (checked with `DepthMap` `sgm.sgmScale`). The graph writer should emit complete
  groups, filled from catalogue defaults.
- **List elements that are groups must be complete.** A CameraInit viewpoint written as only
  `{"path": …}` triggers the same conflict. We write all seven keys (`viewId`, `poseId`, `path`,
  `intrinsicId`, `rigId`, `subPoseId`, `metadata`), with `-1` and `""` defaults, and let
  `aliceVision_cameraInit` fill the ids and metadata at compute time. This skips the GUI-style
  `initialize()` (which runs cameraInit to pre-fill metadata) and gives a different CameraInit uid
  from `meshroom_batch -i` for the same images. That is fine, but do not mix the two styles in
  one job.
- **Values are coerced by the attribute type** (`IntParam` uses `int()`, `BoolParam` uses
  `strtobool`, and `ChoiceParam` values are kept), so `"3"` and `3` give the same uid. The
  `distutils.strtobool` shim must behave like the real one, because bool values feed the uid.
- **Invalid values:** a value that fails validation makes the node a `CompatibilityNode`.
  `resolve_graph` reports it and stops.
- **GUI:** the saved `project.mg` has exactly the shape of a `meshroom_batch -s` project, and the
  GUI uses the same loader. Opening it in the GUI was **not tested**: the GUI belongs to the
  user, and there is no display over ssh.

### How the uid is computed (`meshroom/core/node.py` `_computeUid`)

`sha1(str(sorted([(attrName, attr.uid()) for each enabled attribute with invalidate=True and
value != uidIgnoreValue]) + [nodeType]))`. An attribute's uid is `sha1(str(value))`. A list is
the hash of its element uids. A group is the hash of its enabled, invalidating children. A link
takes the uid of the linked attribute, and an output's uid is the hash of its value with the
`{cache}` part removed. As a result:

- Upstream changes propagate through links. Non-invalidating parameters (`maxThreads`, `nbGPUs`,
  `verboseLevel`…, `invalidate: false` in the catalogue) never change the uid.
- **Image paths are hashed as strings.** The same images under another path, including a
  symlink, give different uids for every node (checked). A job must refer to its images by a
  stable path.
- **The cache path is not hashed.** Two `--cache` dirs give identical uids (checked).
- Re-implementing this in pure Python would mean reproducing `str()` of Python values, lambda
  `enabled` flags and the per-attribute `uidIgnoreValue`. Use the source tag instead. A wrong
  uid fails safe: on load the engine compares the stored uid with its own, and a mismatch makes
  the node a non-computable `CompatibilityNode`.

## Running to a node

```sh
M=~/opt/meshroom-2025.1.0; J=~/.local/share/reconstruct-anything/spikes/spike2/job
$M/meshroom_compute $J/project.mg --cache $J/cache                       # the whole graph
$M/meshroom_compute $J/project.mg --cache $J/cache --toNode StructureFromMotion_1  # S1 only
$M/meshroom_compute $J/project.mg --cache $J/cache --node ConvertSfMFormat_1       # one node; deps must be done
```

- `--toNode` takes **one** node in `meshroom_compute`; `meshroom_batch --toNode` takes several.
  To end a stage on two leaves (the two converts), generate only that stage's nodes and run the
  whole graph.
- The script wraps this:
  `uv run python scripts/spikes/run_to_sfm.py --dataset ~/datasets/dataset_monstree/mini6
  --override FeatureExtraction.describerPreset=high
  --override StructureFromMotion.minNumberOfObservationsForTriangulation=3`
  (`--to-node`, `--no-compute`, `--export-fixture DIR`, `--work-dir` default
  `~/.local/share/reconstruct-anything/spikes/spike2/job`).
- **Overrides took effect.** `0.status` `commandLine` shows `--describerPreset "high"` and
  `status` shows `--minNumberOfObservationsForTriangulation 3`.

## Cache control and output folders

- Folder = `<cache>/<nodeType>/<uid>` (`internalFolder: "{cache}/{nodeType}/{uid}"`). Output
  files are the node's output attributes with `{nodeCacheFolder}` substituted, for example SfM
  `output = {nodeCacheFolder}/sfm.abc` and ConvertSfMFormat `output =
  {nodeCacheFolder}/sfm.{fileExt}`. They are also in the saved project's per-node `outputs`.
- `--cache DIR` on `meshroom_compute` is honoured. Without it, the cache is
  `<dir of project.mg>/MeshroomCache`.
- **Gotcha in the API:** `graph.save(path)` to a new path resets `graph.cacheDir` to
  `<path dir>/MeshroomCache`. Set `cacheDir` after saving, then call `graph.update()`
  (`meshroom_batch`'s `--cache` bug is the same class of mistake).
- Uids from this spike (mini6 at `/home/hamish/datasets/dataset_monstree/mini6`, preset
  `high`, minObs 3): CameraInit `d6b8996e…`, FeatureExtraction `4d6b1263…`, ImageMatching
  `ef5cdc76…`, FeatureMatching `190e755e…`, StructureFromMotion `7002bc1c…`,
  ConvertSfMFormat json `64d538d4…`, ply `25710979…`. They were identical across fresh job dirs.

## Cache reuse experiments

All runs used the same job dir in sequence. Run 1 was the two-override graph above.

| Change from the previous graph | Recomputed | Reused | Wall |
|---|---|---|---|
| (run 1, empty cache) | all 7 | none | 38.6 s |
| none (run 2) | none (`Nodes to execute: []`) | all 7 | 0.3 s |
| `StructureFromMotion.minNumberOfObservationsForTriangulation` 3 to 2 | SfM, both ConvertSfMFormat | CameraInit, FE, IM, FM | 11.3 s |
| `FeatureExtraction.maxThreads=4` (`invalidate: false`) | none | all 7 | 0.3 s |
| `FeatureExtraction.describerPreset` high to normal (`--to-node StructureFromMotion_1`) | FE, IM, FM, SfM | CameraInit | 31.5 s |
| dataset given via a symlink to the same folder (dry run) | every uid differs | none | – |
| different `--cache` dir (dry run) | uids identical | – | – |

Old results are not deleted: each variant keeps its own `<uid>` folder, so switching back to an
earlier configuration is instant. This is what parent/child experiments need, and the Runner
owns garbage collection.

**Not reproducible.** Two fresh runs of the identical graph (same uids) gave 4,126 and then
4,125 landmarks. Cache reuse is the only way to get the same SfM twice.

## Status, logs and progress

Each node folder has `status`, `log` and `statistics`. Chunked nodes (FeatureExtraction,
FeatureMatching) have `<i>.status`, `<i>.log` and `<i>.statistics`, even with a single chunk.
Status values: `NONE, SUBMITTED, RUNNING, ERROR, STOPPED, KILLED, SUCCESS` (`INPUT` is for
input-only nodes).

Lifecycle seen while polling every 0.2 s during run 1:

- At start, every node to execute is `SUBMITTED`: `execMode: LOCAL`, `sessionUid: null`,
  `submitterSessionUid: <run uuid>`, empty dates.
- When the node starts it is `RUNNING`: `sessionUid` and `hostname` are set, and
  `startDateTime: "2026-10-23 18:23:43.765152"`.
- When it ends it is `SUCCESS` or `ERROR`, with `endDateTime`, `elapsedTime` (s, float),
  `elapsedTimeStr`, `returnCode`, and `commandLine` (the full aliceVision command).

```json
{"nodeName": "CameraInit_1", "nodeType": "CameraInit", "packageName": "aliceVision",
 "packageVersion": null, "mrNodeType": "COMMANDLINE",
 "sessionUid": "ad75299e-…", "submitterSessionUid": "ad75299e-…", "execMode": "LOCAL",
 "status": "SUCCESS", "graph": "", "commandLine": "aliceVision_cameraInit …", "env": "",
 "startDateTime": "2026-10-23 18:23:43.679185", "endDateTime": "2026-10-23 18:23:43.741813",
 "elapsedTime": 0.0626, "hostname": "enzo", "returnCode": 0, "elapsedTimeStr": "0:00:00.062651"}
```

- **Progress:** the status files are the reliable live channel: count SUCCESS out of the nodes
  that were SUBMITTED. `meshroom_compute` stdout prints `Nodes to execute: [...]` and then
  `[n/N] NodeType` per node (`[n/N](c/C) NodeType` per chunk). When stdout goes to a file it is
  **block-buffered**: the INFO lines on stderr appeared before the `[n/N]` lines, so it is not
  live. `PYTHONUNBUFFERED=1` may help; that was not tested. Within a node, tail the chunk `log`.
  AliceVision prints `*` progress bars and per-view lines such as `Extracting dspsift features
  from view '…IMG_1024.JPG' [cpu]`.
- **Cached or computed:** a node is cached if its status was SUCCESS before the run and its
  `startDateTime` did not change. The script reports this. The `elapsedTime` of a cached node is
  the time of the run that produced it.
- **Metrics:** `StructureFromMotion/<uid>/stats.json` has views, validViews, poses, points,
  residual and track/observation histograms (all strings). `statistics` has CPU, RAM and GPU
  curves.

## Failure detection

Test: a one-image dataset, so FeatureMatching has no pairs ("No image pair to match.").

- `meshroom_compute` **exit code 255**, and `compute.log` shows `ERROR:root:Error on node
  computation: Error on node "FeatureMatching_1(0)"` followed by the tool log.
- The failed chunk `0.status` is `"status": "ERROR"` with `"returnCode": 1` (the tool's exit
  code). The tool's own output is in `0.log`.
- Downstream nodes are reset from SUBMITTED to `NONE` (status files with `execMode: NONE`).
- **A plain rerun retries** the ERROR node (`Nodes to execute: ['FeatureMatching_1', …]`), and
  no flag is needed.
- Detection rule for the runner: a nonzero exit code, or any node to execute that does not end
  in SUCCESS. Then report the first node in topological order whose status is
  ERROR/STOPPED/KILLED, with the tail of its log.

## Cancel behaviour

Test: FeatureExtraction with `describerPreset=ultra`, signalled 3 s after it became RUNNING.
`meshroom_compute` was started from Python with `start_new_session=True`. Each AliceVision tool
is launched by Meshroom with `start_new_session=True`, so it is **not** in `meshroom_compute`'s
process group.

| Signal | `meshroom_compute` | aliceVision child | FE status | Downstream | Next plain run |
|---|---|---|---|---|---|
| SIGINT to `meshroom_compute` | exits with 255 after 0.4 s | **keeps running**, orphaned, still writing into the node folder | `STOPPED` | `SUBMITTED` | **refused**: `RuntimeError: Some nodes are already submitted with status: SUBMITTED` |
| SIGINT, then SIGTERM to the child | exits with 255 after 0.5 s | dies | `STOPPED` | `SUBMITTED` | refused (same) |
| SIGTERM to `meshroom_compute` | dies at once (-15) | **orphaned**, keeps running | `RUNNING`, left stale | `SUBMITTED` | refused (`SUBMITTED, RUNNING`) |
| **SIGTERM to the child only** | exits with 255 after 0.3 s | dies | `ERROR`, `returnCode: -15` | reset to `NONE` | **works**: FE recomputed, CameraInit reused |

- **Recovery** from a refused state, once nothing is running:
  - `meshroom_compute … --forceStatus` works. It recomputes the STOPPED/RUNNING/SUBMITTED nodes
    and reuses SUCCESS ones.
  - Deleting every node folder whose status is not all SUCCESS also works, followed by a plain
    run. It is cleaner, because the CLI never clears a node folder before recomputing
    (`clearData` is GUI-only), so partial files would otherwise remain.
- **Partial outputs:** in these tests the killed FE folder held only `0.log`, `0.status` and
  `0.statistics`. A tool killed later would leave partial `.feat`/`.desc` files, overwritten by
  name on recompute.
- **SIGINT from a background job in a non-interactive shell is ignored.** bash starts `&` jobs
  with SIGINT set to SIG_IGN, so `meshroom_compute` ran to completion. Start it from Python.
- **Never match processes by path with `pgrep -f`/`pkill -f`.** The calling shell's command line
  contains the same path, and doing so killed our own ssh shell. Use PIDs from `pgrep -P
  <meshroom_compute pid>` or `/proc/<pid>/task/*/children`.

## Output formats and fixture

- **StructureFromMotion** writes `sfm.abc` (Alembic, the main output that downstream nodes
  read), `cameras.sfm` (JSON with views, intrinsics and poses, no structure),
  `cloud_and_poses.abc`, `stats.json`, `sfm_log.html`, `sfm_report.html`,
  `bundle_adjustment.csv`, `intrinsics_history.csv` and `residuals_histogram.svg`.
- **ConvertSfMFormat** with `fileExt` one of `abc, sfm, json, ply, baf` writes
  `<folder>/sfm.<ext>`. We use two instances, `json` and `ply`, both fed from
  `{StructureFromMotion_1.output}`, with `describerTypes` linked from SfM. Each takes about
  0.1–1.1 s. With the defaults (views, intrinsics, extrinsics, structure, observations all
  true), `sfm.json` holds everything, and `sfm.ply` holds the landmarks plus the camera centres
  as green points.
- **The JSON is AliceVision's property-tree output.** Every scalar is a string, `/` is escaped
  as `\/`, and `featuresFolders`/`matchesFolders` are relative (`../../FeatureExtraction/<uid>`).
  The intrinsic `serialNumber` embeds the dataset path.
- **Fixture** `tests/fixtures/sample_sfm/` (2.4 MB total), made by
  `run_to_sfm.py --export-fixture`:
  - `sfm.json`: 2,279,257 B. Compact JSON of the full SfM: 6 views, 1 intrinsic, 6 poses,
    4,125 landmarks, all kept.
  - `sfm.ply`: 163,078 B. ASCII, 4,131 vertices, byte-for-byte the engine output.
  - `cameras.sfm`: 19,463 B.
  - `project.mg`: 5,129 B. The generated template.
  - Host paths are replaced by `<DATASET>` and `<CACHE>`. Provenance and format notes are in its
    `README.md`.

## GPU

The S1 defaults are **CPU only**: `FeatureExtraction.describerTypes=dspsift` and
`forceCpuExtraction=true`. The log prints `Supported CUDA-Enabled GPU detected`, but each view
prints `[cpu]`. With `describerTypes=["sift"]` and `forceCpuExtraction=false`, all 6 views
printed `[gpu]`. FE took 2.3 s instead of about 20–22 s, and the whole S1 to the converts
succeeded. **Peak VRAM rose from 1,962 to 3,353 MiB, out of 4,096.** That leaves less headroom
than DepthMap had in Spike 0, so it must not run concurrently with a GPU DepthMap. It is
probably unsafe if the desktop grows. SIFT and DSP-SIFT are different describers, so
switching changes every downstream uid.

## Gotchas

1. `header.template: true` is needed for a minimal `.mg`. Groups and group list elements
   should be written complete.
2. `graph.save(newPath)` resets `cacheDir`. Set it afterwards.
3. Image paths are part of every uid. Moving or symlinking the dataset invalidates the whole
   cache.
4. `meshroom_compute` rewrites the project file it is given (`executeGraph` calls
   `graph.save()`). Do not hand it a file you consider immutable.
5. SIGINT or SIGTERM on `meshroom_compute` orphans the running AliceVision tool and leaves
   SUBMITTED/RUNNING status files that block the next run.
6. stdout is block-buffered when redirected. Use the status files for progress.
7. The SfM results are not bit-reproducible run to run.
8. `meshroom_compute --toNode` accepts one node.
9. `meshroom_compute` refuses to start when status files say SUBMITTED/RUNNING. That is the
   only guard against two computes on one job, and it is keyed on stale files. The runner needs
   its own per-job lock.

## Recommendations

**Task 15 (graph writer / Pipeline Configuration):**

- Emit template-style `.mg` from the catalogue: pinned `nodesVersions`, only the nodes the
  target stage needs plus ConvertSfMFormat (`json`, `ply`) for readable S1 outputs, links as
  in `photogrammetry.mg`, and overrides as values with complete groups.
- Resolve uids with the source-tag graph code, a small subprocess or module reused from
  `run_to_sfm.resolve_graph`. Store the full `project.mg` and the `{node: folder}` map with the
  experiment. Treat a `CompatibilityNode` as a validation error for the configuration.
- Keep node names stable (`<Type>_1`) across parent and child configurations. Names are not
  in the uid, but the runner and the user address nodes by name.
- Use stable image paths, for example the job's own image list at a fixed path, never a temp
  dir.

**Task 18 (runner):**

- One job, one cache: `meshroom_compute <exp>/project.mg --cache <job>/cache --toNode <stage
  leaf>`, or the whole stage graph. Child experiments share the job cache, so unchanged
  upstream nodes are reused automatically.
- Launch with `subprocess.Popen(start_new_session=True)`, stdout and stderr to a per-run log.
  Before launching, hold a per-job lock and refuse if any of the job's folders are RUNNING
  with a live PID.
- **Progress:** poll `*status` in the precomputed folders. A node is done when every chunk is
  SUCCESS, and it was cached if it was SUCCESS before launch.
- **Failure:** a nonzero exit code, or a node that did not end in SUCCESS. Report the first such
  node, its `returnCode`, and the tail of its `log` or `<i>.log`.
- **Cancel:** SIGTERM the AliceVision child or children of `meshroom_compute` (`pgrep -P`).
  `meshroom_compute` then marks the chunk ERROR, resets the downstream nodes and exits 255. If
  there is no child (it is between nodes), send SIGINT to `meshroom_compute`. Wait for it,
  record "cancelled" yourself (the status says ERROR or STOPPED), then delete every non-SUCCESS
  node folder of that run, so the next run starts clean without `--forceStatus`.
- Read metrics from `StructureFromMotion/<uid>/stats.json` and parse SfM JSON as strings. The
  fixture covers both shapes (`sfm.json`, `cameras.sfm`).
- **GPU:** S1 is CPU by default. GPU SIFT is a possible speed option, but it needs about
  1.4 GiB of VRAM, so it must go through the same VRAM admission as DepthMap.

## Artefacts on enzo

`~/.local/share/reconstruct-anything/spikes/spike2/` (56 MB):

- `job/`: the verify job (`graph.mg`, `project.mg`, `cache/`, `compute.log`).
- `snapshots/`: status files for each state, `compute-run1.log`/`run2.log`, and the resolved
  vs engine-saved `project.mg`.
- `logs/`: the cache-experiment compute logs.
- `fixture/`.
- `gpu-vram.txt`.

The cancel, failure and GPU work dirs were deleted, and `/tmp/MeshroomCache` was never created.
