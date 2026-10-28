# Spike: segmenter choice for Mask Sets (Task 23)

Date: 2026-10-29. Evaluation host: the development machine (CPU only, 16 threads); enzo was
inspected read-only (its GPU was busy with engine runs, so no GPU run was made). Script:
`scripts/spikes/segmenter_choice.py`. Data: the xylophone capture (40 solved views, 3000x4000,
EXIF orientation 1), its Object Frame derived with default `FrameParams`: the object is the
vibraphone, neighbour #1 (2,739 points) is the xylophone tucked under its overhang. Not committed.

## Decision

**Segment Anything ViT-H, with the checkpoint the Meshroom 2025.1.0 release ships, run in the
server process through our own adapter** (`capture/segmenter.py`, `SamSegmenter`,
`sam-vit-h`), on the CPU unless the GPU gate grants the GPU. Masking prompts it three ways per
target and keeps the candidate mask agreeing best with the target's sparse points, then unites it
with those points (`capture/masking.py`). SAM 2.1 (`sam2.1-hiera-large`, `-small`) runs through
the same adapter and is the fallback when speed matters more than quality. Both sit behind the
`Segmenter` protocol, so the choice is a model name.

Provisional on one GPU experiment (below); the quality ranking does not depend on the device.

## The release's segmentation nodes

From the catalogue (`engine/catalogues/2025.1.0.json`) and the node sources on enzo
(`~/opt/meshroom-2025.1.0/plugins/mrSegmentation`, 13 GB with its own Python 3.11 venv,
torch 2.5.1+cu121):

| Node | What it does | Fit for box-prompted object masks |
|---|---|---|
| `ImageSegmentation` (AliceVision, C++) | semantic classes from `fcn_resnet50.onnx` | no: class labels only ("person", ...), no prompts |
| `ImageSegmentationBox` | SAM ViT-H (`sam_vit_h_4b8939.pth`) from boxes in a JSON (`{image path: {"bboxes": [[x0,y0,x1,y1]]}}`) or clicks from a Nuke tracker `.nk` | the model is the best here; the node is not (below) |
| `ImageSegmentationPrompt` | RAM++ tags, GroundingDINO boxes, then SAM ViT-H, from a text prompt | no: needs the object to be nameable and recognised; our boxes are better |
| `ImageDetectionPrompt` | the box half of the above | no |
| `ImageBiRefNetMatting` | BiRefNet matte from boxes | no: weights are fetched from Hugging Face at run time, and the plugin sets `TRANSFORMERS_OFFLINE=TRUE` with no local copy |
| `FilterMasks` | temporal/spatial smoothing of a mask folder | not a segmenter |

`ImageMasking` (HSV/depth keying) and `MaskProcessing` (and/or of mask folders) are CPU utilities,
not segmenters.

Why not run `ImageSegmentationBox` as an engine node:

- It takes boxes, and clicks only through Nuke tracker files; it keeps only the top-scoring
  candidate. The reconstruction-guided choice below needs every candidate of several prompts.
- `gpu = INTENSIVE`, `useGpu` on by default: ViT-H in fp32 needs an estimated 4.5 GiB (2.4 GiB
  of weights alone), and enzo has about 2.1 GiB free beside the desktop, so it would fail with out-of-memory or must be set to the
  CPU, where it is the same model at the same speed as in our adapter.
- It applies EXIF orientation before prompting and undoes it when writing; our boxes are on the
  stored grid. Harmless for this capture (orientation 1), a trap for others.
- It would need a graph of its own outside the pipeline stages (`engine/stages.py`).

## Results (CPU)

Eight views spread around the ring; for each target, three prompts (frame box, points box,
points box with 4 positive and 4 negative clicks) times three candidates. "Missed" is the share
of the target's point discs (radius 1.2% of the long side) outside the mask: a recall proxy only;
a perfect mask still misses about 0.2 (discs overhang the object's edges). Visual checks of the
overlays agreed with the numbers.

Top-scoring candidate of the frame-box prompt (what `ImageSegmentationBox` returns):

| Model | Vibraphone, median missed | Xylophone, median missed | Views missing > 0.5 | Embed s/view |
|---|---|---|---|---|
| SAM ViT-H | 0.25 | 0.90 | 7 of 16 | 22 |
| SAM 2.1 large | 0.60 | 0.70 | 10 of 16 | 5.7 |
| SAM 2.1 small | 0.71 | 0.90 | 12 of 16 | 1.1 |

Reconstruction-guided choice (all prompts and candidates, the one with the highest IoU with the
target's discs inside the grown box):

| Model | Vibraphone, median missed | Xylophone, median missed | Worst view |
|---|---|---|---|
| SAM ViT-H | 0.36 | 0.24 | 0.55 |
| SAM 2.1 large | 0.44 | 0.28 | 0.67 |

Decoding a prompt takes 0.07 s, so extra prompts are free next to the image embedding.

What the overlays showed:

- The xylophone (compact, textured, warm against a dark floor) segments cleanly with ViT-H and
  SAM 2.1 large once the box is right. With the frame box alone, the box often holds the
  vibraphone too, and SAM picks the vibraphone or the floor.
- The vibraphone (dark frame and legs on a dark floor, see-through, filling close views) is hard
  for every model: from the frame box they often keep only the bars, or the floor, or the
  xylophone below the overhang. ViT-H most often gets the whole instrument, legs and casters
  included.
- Clicks from sparse points help some views and hurt others (a positive click on a near-floor
  point picks the floor): useful as one candidate, not as the only prompt.
- No model makes masks that can be trusted alone. The union with the projected points and the
  per-view fallback to the projection mask (`MaskParams.max_restored`) are what make refinement
  safe.

## GPU exclusion

The segmenter is not an engine node, so it does not go through the Runner. Instead both sides
share one machine-wide lock, `<jobs root>/.gpu.lock` (`JobPaths.gpu_lock_file`):

- `MeshroomRunner.start` takes its job's run lock, then the GPU lock **shared** (non-blocking),
  and holds it until the engine is launched. If a segmenter holds it, the start is refused with
  `GpuHeldError` ("a segmenter is using the GPU"), the experiment stays queued and the run lock
  is let go, so status, cancel and reattach see no run.
- `segmenter_device` takes the GPU lock **exclusive** (non-blocking) for the whole segmentation.
  If an engine start holds it shared, or any job under the jobs root has a live run lock, it
  uses the CPU (`auto`) or refuses (`cuda`); then free VRAM is checked against the model's need
  plus the Cost Model's 256 MiB margin.

Either order is safe: an engine that took the GPU lock first already holds its run lock when the
segmenter looks, and an engine that comes second is refused, whether its job is old, new or has
never run. Several engine runs (in different jobs) can still start side by side, since they share
the lock. On enzo, ViT-H will always fall back to the CPU: at the 22 s per view measured here,
40 views take about 15 minutes, acceptable for an optional refinement.

## GPU experiment still to run (on enzo, when no engine run is planned)

1. `uv sync --extra segment` in the enzo checkout (a project venv; torch 2.5.1 wheels from PyPI
   are CUDA 12.4 builds: confirm `torch.cuda.get_arch_list()` includes `sm_52`).
2. For `sam2.1-hiera-large`, `sam2.1-hiera-small` and `sam-vit-h`: embed and decode one
   3000x4000 view with `device="cuda"`, recording `torch.cuda.max_memory_allocated()` and the
   nvidia-smi peak above the desktop baseline, and seconds per view.
3. Set `SAM_MODELS[*].vram_bytes` from the measured peaks (they are estimates now: 4600, 2000 and
   1200 MiB), and record the speed-up. If SAM 2.1 large on the GPU is much faster than ViT-H on
   the CPU at similar quality, consider making it the default on enzo.

## Other notes

- Masks must be exactly the stored image's size: PrepareDenseScene logs "Invalid image mask size:
  mask is ignored." and carries on (string in `aliceVision_prepareDenseScene`). It looks for
  `<viewId>.<maskExtension>` then `<image stem>.<maskExtension>` (`tryLoadMask`); the default
  extension is `png`.
- Mask sets on this capture with both instruments as targets: the projection masks keep 46-78% of
  each image (mean 62%).
