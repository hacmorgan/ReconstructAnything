# DepthMap device-memory plans

The head of a real DepthMap_1 `0.log`, down to the plan it logs before computing, from
Meshroom 2025.1.0 (AliceVision 3.3.0) on enzo (GTX 980), 2026-10-28. Job paths are replaced by
`<JOB>`, the home directory by `<HOME>`.

| File | Run | Plan |
|---|---|---|
| `s2-preview-mini6.depthmap.log` | Task 19's `tests/integration/test_sample_dataset.py`: an S2 preview at defaults (`DepthMap.downscale=4`, 1024 px tile buffer) over `dataset_monstree/mini6` (6 x 4032x3024) | One tile (1008x756 fits the buffer), so AliceVision overrides SGM stepXY 2 -> 1 and T cameras per tile 4 -> 10. First tile 947.798 MB: SGM 757.867, Refine 94, input images 95.9304 |

`test_cost_model.py` checks the Cost Model's DepthMap requirement against this plan, Spike 0's
(S3 defaults: input images 383.722, SGM 378.437, Refine 94 MB) and the forced OOM's
(`../failure_logs/depthmap-out-of-gpu-memory.log`). The arithmetic is AliceVision v3.3.0's
(`DepthMapEstimator::getNbSimultaneousTiles`, the `Sgm` and `Refine` constructors,
`mvsUtils::hasOnlyOneTile`, `main_depthMapEstimation.cpp`), with a 512-byte CUDA row pitch: the
one value that makes all three plans exact.
