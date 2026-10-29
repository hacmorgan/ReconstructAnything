# Spike: OpenMVS as the second dense engine (Task 32)

Date: 2026-10-29. Host: enzo (Ryzen 9 3900X, 24 threads, 62 GB RAM, GTX 980 4 GiB, NVIDIA
driver 580.196.07, Docker with the NVIDIA container toolkit). Data: the redux xylophone capture
(job `20261028-224239-images-redux`: 95 views, 4000x3000, Meshroom 2025.1.0 SfM and
PrepareDenseScene), exported to a COLMAP workspace with the prototype that became
`engine/openmvs/export.py`; the same `images/` and `sparse/` for every build. Outputs under
`~/ra-outputs/openmvs-spike/` on enzo (not committed). Scripts: `run_spike.sh` /
`run_spike_v2.sh` (there), `scripts/spikes/openmvs_compare.py` (renders).

## Decision

**OpenMVS v2.4.0 (commit 58117204), CPU build**, from `docker/openmvs/Dockerfile`
(Ubuntu 24.04 by digest, CGAL 6.0.1, VCG pinned), image `reconstruct-anything/openmvs:2.4.0-cpu`.
Catalogue `engine/openmvs/catalogues/2.4.0-cpu.json` (default); the CUDA build has its own
catalogue (`2.4.0-cuda`) but is not wired in (below).

Parameter set: OpenMVS 2.4 defaults (`DensifyPointCloud --resolution-level 1`, its estimated
region of interest and crop, `RefineMesh --resolution-level 0`), except texturing:
`TextureMesh --global-seam-leveling 0 --local-seam-leveling 0` (`stages.OPENMVS_BASE_SETTINGS`).

Why: 2.4 meshes are better than the 2019 image's (thin legs and the vibraphone's stand come out
whole, no background floaters) at about the same time on the CPU; the CUDA build is ~6x faster
at depth-map estimation on the GTX 980 but ran out of GPU memory beside the desktop, and the
cost model has no OpenMVS VRAM figure to admit it with.

## Results on the redux capture

Same COLMAP workspace for every run. The 2019 run used 12 threads while Meshroom shared the
machine; the 2.4 CPU run used `--max-threads 20`, and shared the CPU with the Task 32 engine
tests for ~15 min of Densify and with the fused-cloud run during TextureMesh, so its times are
upper bounds. Memory: peak resident (`docker stats`, 3 s samples) and the tool's own `VmPeak`.

| Step | 2019 image (CPU) | 2.4.0 CPU | 2.4.0 CUDA (sm_52) |
|---|---|---|---|
| InterfaceCOLMAP | 2 s | 2 s | |
| DensifyPointCloud (level 1) | 53 min 13 s; 17.24 M points; VmPeak 15.8 GB | 63 min 10 s; 8.47 M points (590 k cut by the ROI); RSS 6.2 GB, VmPeak 9.0 GB | ~3.5 s per depth map against ~20 s on the CPU; out of memory at view 23 (card full: 3,938 MiB, desktop 3,365 MiB) |
| ReconstructMesh | 7 min 8 s; 7.2 M faces; VmPeak 16.9 GB | 5 min 59 s; RSS 15.4 GB | |
| RefineMesh (level 1) | 26 min 58 s; 735 k faces; VmPeak 25.3 GB | 26 min 35 s; 1.19 M faces; RSS 13.7 GB | |
| TextureMesh (OBJ) | 3 min 40 s | 6 min 12 s with seam leveling off; the default (global leveling on) crashed with SIGSEGV after 6 min 43 s | |
| Chain | 92 min | 102 min | |

On mini6 (6 x 12 MP), through the runner (Task 32 engine test, resolution-level 2 for Densify
and RefineMesh, CPU shared with the spike): export + InterfaceCOLMAP 16 s, Densify 79 s
(172 k points), ReconstructMesh 17 s, RefineMesh 33 s, TextureMesh 12 s.

Quality, from the project's fixed views framed on the Object Frame with the neighbour included
(`scripts/spikes/openmvs_compare.py`, enzo `~/ra-outputs/openmvs-spike/compare/`
`{meshes,clouds,fused}/compare-<view>.png`):

![meshes](img/openmvs-meshes-oblique.jpg)

Meshes (left to right: 2019 OpenMVS, 2.4 OpenMVS, Meshroom MeshFiltering): 2.4 keeps the
vibraphone's legs, its stand bars and the xylophone's frame as continuous thin parts where 2019
breaks them, and its region of interest drops the background fragment both others keep.
Meshroom's mesh is the noisiest. 2.4's half-size cloud (the ROI crop, and stricter fusion) does
not cost the mesh anything visible.

![clouds](img/openmvs-clouds-oblique.jpg)

Fused Meshroom depth maps (`evaluation/dense_cloud.py`, the DepthMapFilter output of redux
experiment 2): with at least 2 views per voxel (left) a halo of floaters surrounds the
instruments; at least 3 views, on the default voxel of 1.5 depth-map pixels at the median depth
(0.0031 here; second) or the prototype's 0.0015 (third), it is clean, and as complete as
OpenMVS's cloud (right) on the legs and resonators. The default is 3 views. Fusing 115 M samples
from 95 maps took about 2 min (12 M points at 2 views, 7 M at 3).


## Builds

| Build | Image | Size | Result |
|---|---|---|---|
| 2019 `openmvs/openmvs-ubuntu:latest` (`sha256:fcb172bd…`) | prebuilt | 1.68 GB | the manual redux run |
| v2.4.0 CPU | `ubuntu:24.04@sha256:24737cef…` | 546 MB | works |
| v2.4.0 CUDA, `sm_52` | `nvidia/cuda:12.6.3-{devel,runtime}-ubuntu24.04` by digest | 2.86 GB | runs on the GTX 980, OOM beside a busy desktop |

Build gotchas, all handled in the Dockerfile:

- OpenMVS 2.4 needs **CGAL 6** (`CGAL/AABB_traits_3.h`); Ubuntu 24.04 ships 5.6. CGAL is
  header-only, so v6.0.1 is installed from its tag.
- Ubuntu's **OpenCV 4.6 lacks `cv::IMWRITE_JPEGXL_QUALITY`** (4.11); only `.jxl` writing uses
  it, so it is replaced by its value (640).
- The official `docker/buildInDocker.sh` clones OpenMVS `develop` and VCG `master`; both are
  pinned here, and the build checks the commit.
- A **CUDA build links `libcuda.so.1` into every tool**, so every container needs `--gpus all`
  (even InterfaceCOLMAP and `--help`). The library check in the image ignores only libcuda.
- CUDA 12.6 still targets `sm_52` (CUDA 13 dropped Maxwell); OpenMVS's CMake defaults to
  `native`, so `CMAKE_CUDA_ARCHITECTURES=52` is set explicitly. `CUDA device 0 initialized:
  NVIDIA GeForce GTX 980 (compute capability 5.2)`.
- The image is labelled `org.reconstruct-anything.openmvs="<tag> <commit> cuda=<ON|OFF>
  arch=<n>"`; the runner refuses a run when the local image's label is not the catalogue's.

## Behaviour that shaped the driver

- **The mesh tools save no scene in 2.4**: `ReconstructMesh -o mesh.mvs` writes only
  `mesh.ply` (the 2019 build wrote `scene_dense_mesh.mvs` too). Each mesh tool therefore reads
  the dense scene and its upstream mesh: `RefineMesh -i scene_dense.mvs -m mesh.ply`,
  `TextureMesh -i scene_dense.mvs -m refined.ply --export-type obj`. (So the 2019 gotcha "
  TextureMesh cannot take a separate mesh file" no longer applies.)
- `--help` is printed to stdout interleaved with the log (a log line can start mid-line); the
  catalogue parser strips log text. Types come from defaults, which hide fractions
  (`--decimate (=0)`); options described as factors, ratios, weights, thresholds are floats.
- **The CUDA build's Densify defaults differ** (`--number-views 8`, `--iters 4` against 5 and
  3), and every tool gains `--cuda-device` (`-2` forces the CPU).
- The dense cloud PLY carries per-point `view_indices` and `view_weights` lists after the
  scalars; the reader skips them.
- **Texturing**: on the sample dataset, 2.4's global seam leveling left the inside of most
  texture patches black (97% of faces sampled black at their UV centre); local leveling alone
  drew black seam lines. Both off gives clean patches (`texmask-{a..e}` on enzo).
- Densify estimates a region of interest from the sparse points (`--estimate-roi 1.1`) and crops
  to it (`--crop-to-roi 1`): on the redux it removed 590k background points.
- Outputs are in the SfM frame (no OBJ flip); TextureMesh's MTL has `Tr 1.000000`, rewritten to
  `d 1.000000`.

## Follow-ups

- CUDA densify: ~3.5 s per depth map on the GTX 980 against ~20 s on 20 CPU threads, but it
  ran out of memory at view 23 with the desktop holding 3.4 GiB (CloudCompare 2.2 GiB). Wiring
  it in needs an OpenMVS VRAM requirement in the Cost Model's admission, measured with a free
  GPU; until then the CUDA catalogue exists but the service always configures the CPU build.
  `cuda-device` is a resource option, left out of node fingerprints like `max-threads`; with
  the CUDA build that is wrong when it moves Densify between GPU and CPU (`-2`), whose defaults
  and results differ: fingerprint it (or the device class) when the CUDA build is wired in.
- `fuse_run` and `fused_artefact` get their production callers in Tasks 27/28 (the agent asks
  for the fused cloud and records it in evidence); `EngineComparison` already reports a fused
  cloud recorded in a run's evidence (points, voxel).
- Fused clouds live in `<run>/evaluation/`, which pruning never touches (run dirs are kept);
  they can be regenerated from the depth maps, so pruning should delete them with the run's
  depth maps (deferred: Task 26's prune counts cache folders only).
- The Object Frame could bound OpenMVS too (its scene ROI), not only Meshroom's Meshing.
