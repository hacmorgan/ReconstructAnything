# sample_sfm: S1 (sparse) outputs for mini6

Real engine outputs, committed so tests can parse SfM results without running the engine.
How they were made is in `docs/devtools/spikes/2026-10-spike2-graph.md`.

| File | What it is | Source in the cache |
|---|---|---|
| `sfm.json` | Full SfM data: 6 views, 1 intrinsic, 6 poses, 4,125 landmarks with observations | `ConvertSfMFormat_1` (`fileExt=json`) `sfm.json` |
| `sfm.ply` | ASCII PLY, 4,131 vertices: the 4,125 landmarks (RGB colour) plus the 6 camera centres (pure green `0 255 0`) | `ConvertSfMFormat_2` (`fileExt=ply`) `sfm.ply` |
| `cameras.sfm` | SfM JSON with views, intrinsics and poses only, no structure | `StructureFromMotion_1` `cameras.sfm` |
| `project.mg` | The generated graph (template-style `.mg`) that produced them | `graph.mg` written by the script |

- **Dataset:** `alicevision/dataset_monstree`, subset `mini6` (6 JPEGs, iPhone 7, 4032x3024).
- **Engine:** Meshroom 2025.1.0 (AliceVision 3.3.0), on enzo, 2026-10-23.
- **Parameters:** engine defaults, plus `FeatureExtraction.describerPreset=high` and
  `StructureFromMotion.minNumberOfObservationsForTriangulation=3`. Describer: `dspsift`, CPU.
- **Command:**
  ```sh
  uv run python scripts/spikes/run_to_sfm.py --dataset ~/datasets/dataset_monstree/mini6 \
      --override FeatureExtraction.describerPreset=high \
      --override StructureFromMotion.minNumberOfObservationsForTriangulation=3 \
      --export-fixture /tmp/sample_sfm
  ```

## Changes from the raw engine files

- Absolute host paths are replaced by placeholders: the dataset folder becomes `<DATASET>`, and
  the cache folder becomes `<CACHE>` (no `<CACHE>` occurs in these files, because AliceVision
  writes `featuresFolders`/`matchesFolders` relative to the file, as `../../FeatureExtraction/<uid>`).
  The intrinsic `serialNumber` includes the dataset path (`<DATASET>_Apple_iPhone 7`).
- `sfm.json` and `cameras.sfm` are re-serialized as compact JSON (no indentation), which takes
  `sfm.json` from 5.7 MB to 2.3 MB. Keys, order and values are unchanged. The raw files escape
  `/` as `\/`, and the compact files do not.
- `sfm.ply` is byte-for-byte the engine output. Nothing was subset, so all landmarks are present.

## Format notes for parsers

- **Every scalar in the SfM JSON is a string.** For example `"viewId": "278063275"`,
  `"width": "4032"`, `"locked": "false"`, and `"X": ["0.29", "-1.67", "1.39"]`. This is how
  AliceVision's JSON writer works. Parse the values explicitly.
- `version` is `["1", "2", "12"]`.
- A view has `viewId`, `poseId`, `frameId`, `intrinsicId`, `resectionId`, `path`, `width`,
  `height` and `metadata` (a dict of EXIF/GPS strings). A pose is
  `{"poseId", "pose": {"transform": {"rotation": [9 values], "center": [3]}, "locked", ...}}`.
- A landmark is `{"landmarkId", "descType", "color": [r, g, b], "X": [x, y, z], "observations":
  [{"observationId": <viewId>, "featureId", "x": [u, v], "scale"}]}`. Observations per
  landmark: min 2, max 6, mean 3.14.
- The uids in `featuresFolders`/`matchesFolders` hold only for the original absolute dataset path,
  because uids hash the image paths.
- The SfM step is not bit-reproducible. Two fresh runs with identical inputs (and identical uids)
  gave 4,126 and 4,125 landmarks. Treat these files as one sample, not as expected output.
