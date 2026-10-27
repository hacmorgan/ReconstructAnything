# Engine failure logs

Real logs from Meshroom 2025.1.0 (AliceVision 3.3.0) on enzo, 2026-10-28, each produced by the
Task 18 runner (`MeshroomRunner`) on a fresh job over `dataset_monstree/mini6` with one setting
pushed to make a node fail. Job paths are replaced by `<JOB>`, the home directory by `<HOME>`.

| File | Failing node | Configuration | Class |
|---|---|---|---|
| `depthmap-out-of-gpu-memory.log` | DepthMap_1 (`0.log`) | S3, `DepthMap.downscale=1`, `tiling.tileBufferWidth/Height=2000`, `sgm.sgmMaxDepths=5000` (GTX 980, ~1 GiB used by the desktop) | out-of-gpu-memory |
| `depthmap-out-of-gpu-memory.compute.log` | (engine log of the same run) | as above | out-of-gpu-memory |
| `sfm-no-valid-tracks.log` | StructureFromMotion_1 | S1, `StructureFromMotion.minNumberOfMatches=50000` | sfm-not-converged |
| `featurematching-one-image.log` | FeatureMatching_1 (`0.log`) | S1 over one image of mini6 | too-few-cameras |
| `meshing-empty-bounding-box.log` | Meshing_1 | S2, `Meshing.useBoundingBox=true`, `boundingBox.bboxScale=0.0001` on each axis | empty-dense-cloud |

Not reproduced, so their rules come from strings in the release's AliceVision libraries
(`strings libaliceVision_*.so.3.3`) and are tested with one-line synthetic logs in
`test_failures.py`: "Depth map fusion gives an empty result." (fuseCut), "No valid initial pair
found automatically." (sfm), and "No space left on device" (the C library's ENOSPC text).
Tightening the initial-pair angles (`minAngleInitialPair=10`, `maxAngleInitialPair=0.1`) and
filtering depth maps with 10 consistent cameras out of 6 both *succeeded*, so neither is a fixture.
