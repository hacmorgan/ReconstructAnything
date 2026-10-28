# sample_mesh: S1–S4 outputs of one mini6 run, reduced

Real engine outputs from a single reconstruction, so the mesh, the dense cloud and the cameras
agree. Used by `tests/evaluation/test_metrics.py`. About 3 MB.

- **Run:** the Spike 0 run on enzo, 2026-10-23 (`docs/devtools/spikes/2026-10-spike0-engine.md`):
  Meshroom 2025.1.0 (AliceVision 3.3.0), `photogrammetry` template, all defaults (dspsift,
  DepthMap `downscale=2`). Cache: `~/.local/share/reconstruct-anything/spikes/spike0/full/MeshroomCache`.
- **Dataset:** `alicevision/dataset_monstree`, subset `mini6` (6 JPEGs, iPhone 7, 4032x3024), the
  public sample dataset. No other photos are in this fixture.
- **Built** 2026-10-28 by `make_fixture.py` (in this folder) from the files below, copied from
  the cache into a scratch `RAW_DIR`.

| File | What it is | Made from |
|---|---|---|
| `stats.json` | SfM statistics: 6 views, 6 poses, 9,202 points, residual 0.642 px | `StructureFromMotion/d888d4…/stats.json`, byte for byte |
| `sfm.json` | SfM JSON: all 6 views, the intrinsic and 6 poses; every 3rd landmark (3,068 of 9,202) with its observations | `StructureFromMotion/d888d4…/sfm.abc` converted with `aliceVision_convertSfMFormat --describerTypes dspsift` (as `ConvertSfMFormat_1` does) |
| `densePointCloud.ply` | ASCII PLY as the converter writes it: the 6 camera centres first (pure green), then 15,000 of the 238,337 dense points (seeded random subset, file order kept) | `Meshing/15b810…/densePointCloud.abc` converted with `--describerTypes unknown` |
| `mesh.obj` | MeshFiltering mesh decimated to 6,000 vertices, 11,752 triangles; still in the OBJ frame `(x, -y, -z)` | `MeshFiltering/177174…/mesh.obj` through `aliceVision_meshDecimate --nbVertices 6000` |
| `texturedMesh.obj`, `.mtl` | The 8,000 textured faces nearest a point on the trunk's unseen bottom rim, so a few are untextured; UVs unchanged; the MTL points at the PNG | `Texturing/c13ca8…/texturedMesh.obj` |
| `texture_1001.png` | The 4096² texture atlas at 512², nearest-neighbour, so unseen texels stay pure black | `Texturing/c13ca8…/texture_1001.exr` through `magick … -resize 1024x1024 -depth 8`, then the script |
| `make_fixture.py` | The reduction script | |

Conversion commands (run on enzo; CPU only):

```sh
AV=~/opt/meshroom-2025.1.0/aliceVision; C=~/.local/share/reconstruct-anything/spikes/spike0/full/MeshroomCache
export LD_LIBRARY_PATH=$AV/lib ALICEVISION_ROOT=$AV
$AV/bin/aliceVision_convertSfMFormat --input $C/StructureFromMotion/*/sfm.abc --output RAW/sfm.json --describerTypes dspsift
$AV/bin/aliceVision_convertSfMFormat --input $C/Meshing/*/densePointCloud.abc --output RAW/dense.ply --describerTypes unknown
$AV/bin/aliceVision_meshDecimate -i $C/MeshFiltering/*/mesh.obj -o RAW/mesh_dec.obj --nbVertices 6000
magick $C/Texturing/*/texture_1001.exr -resize 1024x1024 -depth 8 RAW/texture_1001.png
# plus stats.json, texturedMesh.obj and texturedMesh.mtl copied as is
uv run python tests/fixtures/sample_mesh/make_fixture.py RAW tests/fixtures/sample_mesh
```

## Changes from the raw engine files

- The dataset folder in view paths and the intrinsic `serialNumber` is replaced by `<DATASET>`.
  `sfm.json` is compact JSON (the raw file is indented and escapes `/` as `\/`).
- The pipeline's `ConvertSfMFormat_1` would have written `sfm.json` itself; this run predates
  that node, so it was converted afterwards with the same tool and describer type.
- The engine in this project writes PNG textures (`Texturing.colorMapping.colorMappingFileType=png`);
  this run wrote EXR, which the readers cannot open, hence the PNG conversion.

## Facts tests rely on

- Every scalar in the SfM JSON and `stats.json` is a string.
- `stats.json`'s `observationsHistogram` stops at 4 observations, while the SfM has tracks of up
  to 6; track lengths are taken from the SfM JSON.
- The converter writes the camera centres **ahead of** the dense points, not after them.
- Meshing's dense cloud has no colour: every dense point is white.
- The OBJ meshes (`mesh.obj`, `texturedMesh.obj`) are in the flipped OBJ frame; the dense cloud
  and the SfM are in the SfM frame.
