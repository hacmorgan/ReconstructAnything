"""Compare box-prompted segmenters on a real capture, on the CPU (segmenter-choice spike).

For each sampled solved view and each target (the Object Frame's object and its largest
neighbour), every model is prompted three ways (frame box, points box, points box with clicks);
for each prompt kind the share of the target's point discs its first candidate misses is
reported, and so is the candidate agreeing best with the target's sparse points (how
`capture/masking.py` chooses). Writes `results.json` and one
overlay sheet per view and model into `--out`.

Needs the `segment` extra and the checkpoints in `--models` (`SAM_MODELS[*].filename`). Image
paths in the SfM JSON are replaced by `--images/<file name>`. Never run it on enzo's GPU: it
forces the CPU.

    uv run --extra segment python scripts/spikes/segmenter_choice.py \\
        --sfm sfm.json --images photos/ --models models/ --out out/
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from reconstruct_anything.alicevision import read_sfm_json
from reconstruct_anything.capture.masking import (
    MaskParams,
    _iou,
    _polygon_mask,
    box_outline,
    points_mask,
    prompt_for,
    target_regions,
)
from reconstruct_anything.capture.segmenter import SAM_MODELS, DeviceGrant, SamSegmenter
from reconstruct_anything.evaluation.object_frame import CameraRays, derive_object_frame
from reconstruct_anything.render.cameras import cameras_from_sfm

KINDS = ("frame", "points", "clicks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sfm", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--views", type=int, default=8)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--model", action="append", choices=sorted(SAM_MODELS))
    args = parser.parse_args()

    import torch

    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    sfm = read_sfm_json(args.sfm)
    frame = derive_object_frame(sfm.landmarks, CameraRays.from_sfm(sfm))
    targets: list[str | int] = ["object"]
    if frame.neighbours:
        targets.append(max(frame.neighbours, key=lambda n: n.points).id)
    cameras = sorted(cameras_from_sfm(sfm), key=lambda c: c.name)
    step = max(1, len(cameras) // args.views)
    cameras = cameras[step // 2 :: step][: args.views]
    params = MaskParams()
    grant = DeviceGrant(device="cpu", reason="spike: CPU only")
    results: dict[str, list[dict[str, object]]] = {}

    for model in args.model or sorted(SAM_MODELS):
        start = time.monotonic()
        segmenter = SamSegmenter(args.models / SAM_MODELS[model].filename, model=model, grant=grant)
        load_s = time.monotonic() - start
        for camera in cameras:
            image = np.asarray(
                Image.open(args.images / Path(camera.image_path or "").name).convert("RGB")
            )
            tiles = []
            for target in targets:
                regions, others = target_regions(frame, sfm.landmarks, [target])
                region = regions[0]
                outline = box_outline(camera, region, params.edge_samples)
                radius = params.point_radius * max(camera.width, camera.height)
                disc, _ = points_mask(camera, region.points, radius)
                grown = _polygon_mask(
                    (camera.width, camera.height),
                    outline,
                    params.box_margin * max(camera.width, camera.height),
                )
                prompts = [
                    prompt_for(camera, region, outline, others, disc, params, kind)
                    for kind in KINDS
                ]
                start = time.monotonic()
                stacks = segmenter.segment(image.copy(), [p for p in prompts if p is not None])
                seconds = time.monotonic() - start
                row: dict[str, object] = {
                    "view": camera.name,
                    "target": str(target),
                    "seconds": round(seconds, 2),
                    "load_s": round(load_s, 1),
                }
                best = (-1.0, "", None)
                for kind, stack in zip(KINDS, stacks, strict=True):
                    for c, candidate in enumerate(stack):
                        agreement = _iou(candidate & grown, disc)
                        if agreement > best[0]:
                            best = (agreement, f"{kind}#{c}", candidate & grown)
                    missed = (disc & ~stack[0]).sum() / max(1, disc.sum())
                    row[f"{kind}_first_missed"] = round(float(missed), 3)
                agreement, pick, mask = best
                assert mask is not None
                row["pick"] = pick
                row["agreement"] = round(agreement, 3)
                row["missed"] = round(float((disc & ~mask).sum() / max(1, disc.sum())), 3)
                results.setdefault(model, []).append(row)
                print(model, row, flush=True)
                tiles.append(_tile(image, mask, f"{model} {target} {pick} {agreement:.2f}"))
            sheet = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
            for k, tile in enumerate(tiles):
                sheet.paste(tile, (k * tiles[0].width, 0))
            sheet.save(args.out / f"{model}-{camera.name}.jpg", quality=85)
        segmenter.close()
    (args.out / "results.json").write_text(json.dumps(results, indent=1))


def _tile(image: np.ndarray, mask: np.ndarray, label: str, side: int = 400) -> Image.Image:
    shown = image.astype(np.float32)
    shown[~mask] *= 0.25
    tile = Image.fromarray(shown.astype(np.uint8))
    tile.thumbnail((side, side))
    draw = ImageDraw.Draw(tile)
    draw.rectangle((0, 0, draw.textlength(label) + 4, 12), fill=(0, 0, 0))
    draw.text((2, 0), label, fill=(255, 255, 255))
    return tile


if __name__ == "__main__":
    main()
