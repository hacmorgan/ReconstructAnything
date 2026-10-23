# Spike 0: engine version on the GTX 980

Date: 2026-10-23. Host: `enzo`.

## Summary and decision

**Pin Meshroom 2025.1.0, the official prebuilt Linux release (AliceVision 3.3.0, CUDA 12.1).**
It is installed at `~/opt/meshroom-2025.1.0` on enzo. Its GPU depth maps run on the GTX 980
(sm_52) with the default DepthMap settings. The full `photogrammetry` pipeline ran headless over
SSH on `dataset_monstree/mini6` (6 images, 4032x3024) in about 2.3 minutes. Peak VRAM was
+1,212 MiB above the desktop baseline, so it fits in the ~2 GiB that is free. No settings had to
change.

Option 1 worked, so options 2 (meshroom-bin 2021.1) and 3 (a CUDA 12 container build) were not
exercised.

## Environment

| Item | Value |
|---|---|
| GPU | GTX 980, 4,096 MiB, compute capability 5.2 (sm_52) |
| Driver | 580.159.04 (supports CUDA 13.0) |
| VRAM used by the desktop before runs | 1,966 MiB (AliceVision reports "device memory available: 1993 MB") |
| CPU / RAM | 24 threads / 62 GiB |
| OS | Arch Linux |
| Other engines on the host (not used) | `meshroom-bin` 2021.1.0 (AUR, `/usr/share/meshroom-bin`); system `alice-vision` 3.2.0 (no depth maps); CUDA toolkit 13.3 at `/opt/cuda` |

## What was tried

### Option 1: official prebuilt release (chosen)

The latest stable release is `v2025.1.0` (2025-08-19). The release notes say the binaries are
"built with CUDA-12 and are compatible with compute capability >= 5.0". The tarball is hosted on
Zenodo, not on GitHub: `https://zenodo.org/records/16887472/files/Meshroom-2025.1.0-Linux.tar.gz`,
14,318,033,633 bytes, md5 `eb8124515bfdd5368faf6929b28c85ba` (from the Zenodo API, and verified).

- **Download.** Zenodo throttles each connection to about 0.3–1 MB/s. A single stream would
  have taken about 3 hours. Downloading 24 ranged chunks in parallel with `curl -r` reached about
  7 MB/s, which took about 35 minutes. The chunks were then concatenated, md5-checked and piped
  into `tar xz` in one pass.
- **Size.** 23 GB extracted. Most of it is `plugins/mrSegmentation` (13 GB: AI segmentation
  models and a Torch env), which the photogrammetry pipeline does not use. `lib/` is 8.3 GB (the
  frozen Python/Qt app) and `aliceVision/` is 2.2 GB.
- **Architectures.** Checked with `scripts/spikes/check_cuda_arch.sh ~/opt/meshroom-2025.1.0/aliceVision`:

  | Library | SASS | PTX |
  |---|---|---|
  | `libaliceVision_depthMap.so.3.3` | sm_50 **sm_52** sm_60 … sm_90 | sm_90 |
  | `libpopsift.so.1.0.0`, `libCCTag.so.1.0.4` | sm_50 **sm_52** … sm_90 | sm_90 |
  | `libcusparse.so.12.1.0.106` | sm_50 **sm_52** … sm_90 | sm_52 sm_80 sm_90 |
  | `libcublas(Lt).so.12.1.3.1`, `libcusolver.so.11.4.5.107` | sm_50 sm_60 … sm_90 | sm_80+ |

  The depth-map library has native sm_52 SASS. cuBLAS has sm_50 SASS, which also runs on sm_52.
  The bundled `libcudart.so.12.1.105` is older than the driver's CUDA 13.0, so it is compatible.
  CUDA 13's `cuobjdump` aborts with "Invalid ELF" on these CUDA 12 fatbins after listing a few
  entries. The script therefore falls back to parsing the fatbin headers. For comparison, the
  meshroom-bin 2021.1 `libaliceVision_depthMap.so.2.4` has SASS from sm_30 to sm_75.
- **Run.** It worked on the first attempt with defaults; see the results below. AliceVision's
  log confirms the GPU path: `Supported CUDA-Enabled GPU detected`, `CUDA build version: 12.1`.

### Option 2: meshroom-bin 2021.1 (known fallback, not exercised)

This is not needed. It remains the fallback: it is known to work on this GPU through the GUI.
Its headless CLI is `/usr/share/meshroom-bin/meshroom_batch`, which has the same core flags as
2025.1.0 plus `--scale` for the DepthMap downscale. **Note:** the `/usr/bin/meshroom_photogrammetry`
wrapper is broken, because it calls `/usr/share/meshroom-bin/meshroom_photogrammetry`, which does
not exist. That tool was renamed to `meshroom_batch` in 2021.1. `/usr/bin/meshroom_compute` was
not checked.

### Option 3: CUDA 12 container build

Not reached.

## Chosen engine

- **Version:** Meshroom 2025.1.0 (graph `fileVersion` 2.0), AliceVision 3.3.0, CUDA runtime 12.1.105.
- **Install path:** `~/opt/meshroom-2025.1.0` (the tarball's top-level `Meshroom-2025.1.0/`, renamed).
- **Env:** none. The entry points are frozen ELF executables (cx_Freeze, Python 3.11) that set up
  their own library paths. No `ALICEVISION_ROOT` or `LD_LIBRARY_PATH` was needed over plain SSH,
  and no display was needed. A harmless `distutils` DeprecationWarning goes to stderr.
- **Pipeline templates:** `~/opt/meshroom-2025.1.0/aliceVision/share/meshroom/*.mg`
  (`photogrammetry.mg`, `photogrammetryDraft.mg`, …).
- **Node definitions** (Python, readable source):
  `~/opt/meshroom-2025.1.0/aliceVision/share/meshroom/aliceVision/<NodeType>.py`. Spike 1 can
  build its catalogue from these files.
- **AliceVision binaries:** `~/opt/meshroom-2025.1.0/aliceVision/bin/aliceVision_*` (216 files).

### Headless entry points

`meshroom_batch`: creates a graph from a template or `.mg` file, optionally saves it, and computes it.

| Flag | Meaning |
|---|---|
| `-i/--input [NODE:]"PATHS;…"` | Images, an image folder, or a `.sfm`/`.json`. Optionally prefixed with a CameraInit instance name |
| `-I/--inputRecursive` | Image folders, searched recursively |
| `-p/--pipeline NAME\|FILE.mg` | Template name (`photogrammetry`, `photogrammetryDraft`, …; 23 are listed in `--help`) or a custom `.mg`. The graph needs one CameraInit, plus one Publish if `-o` is set |
| `-o/--output DIR` | Publish node destination |
| `-s/--save FILE.mg` | Save the configured graph. Without `--cache`, the cache becomes `<dir of FILE>/MeshroomCache` |
| `--cache DIR` | **Ignored in 2025.1.0. See Open issues.** |
| `--paramOverrides NodeType:param=v NodeName.param=v` | Per-type or per-instance overrides |
| `--overrides FILE.json` | `{nodeName: {attr: value}}` |
| `--toNode NODE…` | Stop after these nodes. Their dependencies are computed too |
| `--compute no` | Build and save only |
| `--forceCompute`, `--forceStatus` | Recompute everything / ignore RUNNING or SUBMITTED status |
| `-v LEVEL` | fatal…trace |

`meshroom_compute GRAPH.mg`: executes a saved graph. Spike 2 should use this.

| Flag | Meaning |
|---|---|
| `--toNode NODE` | Compute the node and its dependencies (the stop-at-node option) |
| `--node NODE` | Compute this node only. It fails if the dependencies are not computed |
| `--cache DIR` | Override the cache folder. **Works**, unlike `meshroom_batch --cache` |
| `--forceCompute`, `--forceStatus`, `--inCurrentEnv`, `--extern`, `-i ITERATION`, `-v LEVEL` | as named |

Also shipped: `meshroom_status`, `meshroom_statistics`, `meshroom_submit`, `meshroom_newNodeType`.

### Commands that produced the results

```sh
M=~/opt/meshroom-2025.1.0; D=~/.local/share/reconstruct-anything/spikes/spike0/full
$M/meshroom_batch -p photogrammetry -i ~/datasets/dataset_monstree/mini6 \
    -o $D/out -s $D/project.mg --compute no          # cache -> $D/MeshroomCache
$M/meshroom_compute $D/project.mg --toNode DepthMap_1  # 79 s
$M/meshroom_compute $D/project.mg                      # remaining nodes, 56 s
```

These produced 6 `*_depthMap.exr` files in `$D/MeshroomCache/DepthMap/45900fce…/`. The run
scripts with VRAM sampling are `run.sh` and `run2.sh` in `~/.local/share/reconstruct-anything/spikes/spike0/`.
The first, one-step run (`meshroom_batch … -s … --cache … --toNode DepthMap_1`, 79 s) also
produced depth maps, but in `/tmp/MeshroomCache`.

## Sample-dataset results

Dataset: `alicevision/dataset_monstree`, subset `mini6` (6 JPEGs, 4032x3024), cloned to
`~/datasets/dataset_monstree`. Template: `photogrammetry`, all defaults (DepthMap `downscale=2`,
`tileBufferWidth/Height=1024`, `maxTCams=10`, `sgmMaxDepths=1500`, `nbGPUs=0` = all). The
wall-clock times come from each node's `status` `elapsedTime`. VRAM was sampled every 500 ms with
`nvidia-smi --query-gpu=memory.used`, against a baseline of 1,966 MiB.

| Stage | Wall-clock | Peak VRAM above baseline |
|---|---|---|
| CameraInit | 0.1 s | 0 |
| FeatureExtraction (dspsift, CPU) | 19.1 s | 74 MiB |
| ImageMatching | 0.1 s | 0 |
| FeatureMatching | 4.7 s | 0 |
| StructureFromMotion | 6.4 s | 0 |
| PrepareDenseScene | 3.5 s | 0 |
| **DepthMap** | **45.0 s** | **1,212 MiB** |
| DepthMapFilter | 7.0 s | 0 |
| Meshing | 25.6 s | 0 |
| MeshFiltering | 3.1 s | 0 |
| Texturing | 19.4 s | 0 |
| Publish | 0.0 s | 0 |
| **Total** | **~134 s of node time** (79 s + 56 s, including process start-up) | **peak 3,178 / 4,096 MiB** |

- **Settings changed to fit VRAM:** none. The DepthMap defaults left about 900 MiB of headroom.
  DepthMap ran twice (once per run) with the same peak, 3,178 MiB.
- The 0 entries mean no change beyond ±1 MiB sampling noise. Only DepthMap uses the GPU in this
  template.
- Larger images, more neighbour cameras (`maxTCams`) or `downscale=1` will raise the DepthMap
  peak. If it overflows, try `downscale=4` or smaller `tileBufferWidth/Height` first.

## Output layout notes (for Spike 2)

- **Cache structure:** each node writes to `<cache>/<NodeType>/<uid>/`, and the graph sets this
  as `internalFolder: "{cache}/{nodeType}/{uid}"`. The uid is a hash of the node's inputs and
  parameters, not of the cache path. The same inputs gave identical uids in `/tmp/MeshroomCache`
  and in the project cache.
- **Node status and logs:** nodes that run in one chunk write `status`, `log` and `statistics`.
  Chunked nodes (FeatureExtraction, FeatureMatching, PrepareDenseScene, DepthMap,
  DepthMapFilter) write `0.status`, `0.log`, `0.statistics`, one set per chunk. `status` is JSON
  with `status` (`SUCCESS`, …), `elapsedTime`, `elapsedTimeStr`, `startDateTime`, `endDateTime`,
  `commandLine`, `returnCode` and `hostname`.
- **Outputs by node:**
  - CameraInit: `cameraInit.sfm`, `viewpoints.sfm`.
  - FeatureExtraction: `<viewId>.dspsift.feat|.desc`.
  - FeatureMatching: `0.matches.txt`.
  - **StructureFromMotion:** `sfm.abc` (Alembic; the main output), `cameras.sfm` (JSON views and
    poses), `cloud_and_poses.abc`, `sfm_log.html`, `bundle_adjustment.csv`,
    `residuals_histogram.svg`.
  - PrepareDenseScene: `<viewId>.exr` undistorted images (about 47 MB each at this size).
  - **DepthMap:** `<viewId>_depthMap.exr` and `<viewId>_simMap.exr` (about 11 MB and 5.5 MB per
    view at downscale 2).
  - DepthMapFilter: the same depth and sim EXRs plus `<viewId>_nmodMap.png`.
  - Meshing: `densePointCloud.abc`, `mesh.obj`.
  - MeshFiltering: `mesh.obj`.
  - Texturing: `texturedMesh.obj`, `.mtl`, `texture_1001.exr`.
  - Publish copies the Texturing outputs to `-o`.
- **Commands per node:** each node runs an `aliceVision_<tool>` command line, which is printed in
  the batch log and in `status.commandLine`. Publish runs through
  `meshroom_compute … --node Publish_1 --extern --inCurrentEnv`.
- **The `.mg` format:** JSON with `header` (`releaseVersion`, `fileVersion`, `nodesVersions`) and
  `graph` (`NodeName_N: {nodeType, inputs, internalFolder, …}`). Edges are string expressions
  such as `"{FeatureExtraction_1.output}"`. A generated graph has to carry matching
  `nodesVersions`; in 2025.1.0, DepthMap is 5.0 and StructureFromMotion is 3.3.
- **Stopping after SfM:** `meshroom_compute project.mg --toNode StructureFromMotion_1`, or
  `meshroom_batch … --toNode StructureFromMotion_1`.

## Open issues

1. **`meshroom_batch --cache` is ignored in 2025.1.0.** Node folders still resolve to the
   default `/tmp/MeshroomCache`, both with and without `-s`. Worse, a later `--cache` run reused
   results from `/tmp/MeshroomCache` because the uids matched, and computed nothing. On enzo,
   `/tmp` is tmpfs, so a large job would also fill RAM. Workarounds: use `-s project.mg` without
   `--cache` (the cache goes next to the project), or use `meshroom_compute project.mg --cache DIR`
   (verified). The source is `bin/meshroom_batch` at `v2025.1.0`, which sets `graph.cacheDir`
   after the nodes are built. This was not reported upstream.
2. **Footprint:** the install is 23 GB, above the ~20 GB guideline. Deleting
   `plugins/mrSegmentation` (13 GB) would probably bring it to about 10 GB without affecting
   photogrammetry, but this was not done or tested, so the release stays intact. It is the
   user's call.
3. Only `mini6` was measured. The VRAM headroom on `full` (more images, the same resolution)
   remains to be seen. The DepthMap peak depends mostly on tile size and the number of
   neighbour cameras, not on the image count.
4. If the desktop session grows above about 2.8 GiB of VRAM, DepthMap at the defaults would no
   longer fit.

## Recommendation on the `yay -S meshroom` build

The AUR `meshroom` source build (pid 784318, running for about 32 hours) links the system
`alice-vision` 3.2.0, which was built without depth-map support, so the result would have **no
GPU depth maps**. v1 pins the prebuilt 2025.1.0 instead. **I recommend cancelling it.** This is
the user's decision, and the build was not touched.
