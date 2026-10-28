"""The segmenter port: box- and point-prompted object masks, and the GPU gate it runs behind.

The choice is in `docs/devtools/spikes/2026-10-segmenter-choice.md`: Segment Anything with the
ViT-H checkpoint the Meshroom release ships (`bundled_sam_checkpoint`), run in this process by
`SamSegmenter` (the optional `segment` extra) rather than as the release's
`ImageSegmentationBox` node, so masking can try several prompts and keep every candidate mask.
SAM 2.1 runs through the same adapter (`SAM_MODELS`). Masking only sees the `Segmenter` protocol;
a segmenter that runs as an engine node would instead go through the Runner and the Cost Model's
VRAM admission like every other node.

**GPU exclusion.** A segmenter only gets the GPU from `segmenter_device`, which holds the
machine's GPU lock exclusively while it runs. An engine start takes that lock shared (and is
refused with `GpuHeldError` while a segmenter holds it); a live engine run or a start in progress
keeps the segmenter off the GPU (masking falls back to the CPU, or stops when the GPU was
demanded). Free VRAM is then checked against the model's need plus the engine's margin, as the
Cost Model admits a GPU node.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, NonNegativeInt, model_validator

from ..experiments._procs import run_is_live, try_gpu_lock
from ..experiments.cost_model import (
    DEFAULT_VRAM_MARGIN_BYTES,
    MIB,
    VramProbe,
    VramProbeError,
    nvidia_smi_probe,
)
from ..job import Job, JobPaths

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")

Device = Literal["cpu", "cuda"]
DevicePolicy = Literal["auto", "cpu", "cuda"]
Pixel = tuple[float, float]


class SegmenterError(RuntimeError):
    """The segmenter cannot run; the message says why and what to do instead."""


class GpuUnavailableError(SegmenterError):
    """The GPU was demanded (`device="cuda"`) but cannot be granted now."""


class PixelBox(BaseModel):
    """A box in full-resolution pixels of the stored image: `x0 <= x1`, `y0 <= y1`."""

    model_config = _MODEL_CONFIG

    x0: float
    y0: float
    x1: float
    y1: float

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError(f"box corners out of order: {self.as_xyxy()}")
        return self

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x0, self.y0, self.x1, self.y1)


class SegmenterPrompt(BaseModel):
    """What to segment in one image: one object per box, with clicks inside and outside it."""

    model_config = _MODEL_CONFIG

    box: PixelBox
    positive: tuple[Pixel, ...] = ()
    negative: tuple[Pixel, ...] = ()


class SegmenterInfo(BaseModel):
    """Provenance of a segmenter's masks."""

    model_config = _MODEL_CONFIG

    method: str
    model: str
    device: Device
    # Why it runs on this device: the GPU gate's decision, in words.
    device_reason: str = ""


class Segmenter(Protocol):
    @property
    def info(self) -> SegmenterInfo: ...

    def segment(self, image: np.ndarray, prompts: Sequence[SegmenterPrompt]) -> list[np.ndarray]:
        """Per prompt, its candidate masks `(K, H, W)` bool, for an `(H, W, 3)` uint8 RGB image
        on its stored pixel grid. Masking picks among them."""
        ...

    def close(self) -> None:
        """Release the model (and its GPU memory)."""
        ...


# --- the GPU gate ---------------------------------------------------------------------------


class DeviceGrant(BaseModel):
    model_config = _MODEL_CONFIG

    device: Device
    reason: str
    free_vram_bytes: NonNegativeInt | None = None


def _live_engine_jobs(jobs_root: Path) -> list[str]:
    """Jobs under the root whose run lock a live engine run holds."""
    return sorted(
        d.name
        for d in jobs_root.iterdir()
        if d.is_dir() and JobPaths(d).job_file.is_file() and run_is_live(d / ".run.lock")
    )


@contextmanager
def _exclusive_gpu(job: Job) -> Iterator[bool]:
    fd = try_gpu_lock(job.paths.gpu_lock_file, exclusive=True)
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)


@contextmanager
def segmenter_device(
    job: Job,
    policy: DevicePolicy,
    *,
    vram_bytes: int,
    probe: VramProbe = nvidia_smi_probe,
    margin_bytes: int = DEFAULT_VRAM_MARGIN_BYTES,
) -> Iterator[DeviceGrant]:
    """The device a segmenter may use for the `with` block, and the lock that keeps it so.

    `cpu` never touches the GPU or its lock. `auto` and `cuda` take the machine's GPU lock
    (`JobPaths.gpu_lock_file`) exclusively for the whole block, then look for a live engine run
    in every job under the jobs root. An engine start takes the GPU lock shared after its run
    lock and holds it until the engine is launched, so either the start is refused while the
    segmenter holds the lock, or its run lock is already held when the segmenter looks. A live
    run, a start in progress or too little free VRAM gives the CPU under `auto` and raises
    GpuUnavailableError under `cuda`.
    """
    if policy == "cpu":
        yield DeviceGrant(device="cpu", reason="the CPU was asked for")
        return
    with _exclusive_gpu(job) as held:
        problem = None
        free = None
        live = _live_engine_jobs(job.paths.root.parent) if held else []
        if not held:
            problem = "an engine run is being started: the segmenter never shares the GPU"
        elif live:
            problem = f"an engine run is live (job {', '.join(live)}): the segmenter never "
            problem += "shares the GPU"
        else:
            try:
                memory = probe()
            except VramProbeError as err:
                problem = f"cannot measure free GPU memory: {err}"
            else:
                free = memory.free_bytes
                need = vram_bytes + margin_bytes
                if free < need:
                    problem = (
                        f"{free // MIB} MiB of GPU memory is free; the segmenter needs "
                        f"{need // MIB} MiB ({vram_bytes // MIB} MiB plus the "
                        f"{margin_bytes // MIB} MiB margin)"
                    )
        if problem is None:
            yield DeviceGrant(
                device="cuda",
                reason=f"no engine run live and {free // MIB} MiB free; engine starts are "
                "refused while it runs",
                free_vram_bytes=free,
            )
            return
        if policy == "cuda":
            raise GpuUnavailableError(f"the GPU cannot be used now: {problem}")
    yield DeviceGrant(device="cpu", reason=f"on the CPU because {problem}", free_vram_bytes=free)


# --- Segment Anything -----------------------------------------------------------------------


class SamModel(BaseModel):
    model_config = _MODEL_CONFIG

    family: Literal["sam", "sam2"]
    # The registry key (SAM) or config file (SAM 2) the checkpoint is built with.
    config: str
    filename: str
    # Where the checkpoint comes from.
    source: str
    # Peak GPU memory for one image embedding plus decoding, fp32. Estimates, not yet measured
    # on enzo's GTX 980 (the spike lists the run that would measure them).
    vram_bytes: NonNegativeInt


_SAM2_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
SAM_MODELS: dict[str, SamModel] = {
    "sam-vit-h": SamModel(
        family="sam",
        config="vit_h",
        filename="sam_vit_h_4b8939.pth",
        source="the Meshroom 2025.1.0 release (bundled_sam_checkpoint)",
        vram_bytes=4600 * MIB,
    ),
    "sam2.1-hiera-large": SamModel(
        family="sam2",
        config="configs/sam2.1/sam2.1_hiera_l.yaml",
        filename="sam2.1_hiera_large.pt",
        source=_SAM2_URL + "sam2.1_hiera_large.pt",
        vram_bytes=2000 * MIB,
    ),
    "sam2.1-hiera-small": SamModel(
        family="sam2",
        config="configs/sam2.1/sam2.1_hiera_s.yaml",
        filename="sam2.1_hiera_small.pt",
        source=_SAM2_URL + "sam2.1_hiera_small.pt",
        vram_bytes=1200 * MIB,
    ),
}
DEFAULT_SAM_MODEL = "sam-vit-h"


def bundled_sam_checkpoint(engine_root: Path) -> Path:
    """The SAM ViT-H weights in a Meshroom 2025.1.0 install (`MeshroomInstall.engine_root`)."""
    models = engine_root / "plugins" / "mrSegmentation" / "models"
    return models / SAM_MODELS["sam-vit-h"].filename


class SamSegmenter:
    """A Segment Anything image predictor: a box per prompt, clicks inside and outside it as
    points, and all three of its candidate masks returned.

    Needs the `segment` extra (`uv sync --extra segment`) and the model's checkpoint. Build it
    inside `segmenter_device` and close it before the block ends, so its GPU memory is released
    while engine starts are still held off.
    """

    def __init__(self, checkpoint: Path, *, model: str = DEFAULT_SAM_MODEL, grant: DeviceGrant):
        if model not in SAM_MODELS:
            raise SegmenterError(f"unknown model {model!r}; known: {sorted(SAM_MODELS)}")
        spec = SAM_MODELS[model]
        if not checkpoint.is_file():
            raise SegmenterError(f"{model} checkpoint {checkpoint} is missing; get {spec.source}")
        try:
            import torch

            if spec.family == "sam":
                from segment_anything import SamPredictor, sam_model_registry

                net = sam_model_registry[spec.config](checkpoint=str(checkpoint))
                predictor = SamPredictor(net.to(grant.device))
            else:
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor

                net = build_sam2(spec.config, str(checkpoint), device=grant.device)
                predictor = SAM2ImagePredictor(net)
        except ImportError as err:
            raise SegmenterError(
                f"{model} is not installed ({err}); install the 'segment' extra"
            ) from err
        self._torch = torch
        self._predictor = predictor
        self._info = SegmenterInfo(
            method=spec.family, model=model, device=grant.device, device_reason=grant.reason
        )

    @property
    def info(self) -> SegmenterInfo:
        return self._info

    def segment(self, image: np.ndarray, prompts: Sequence[SegmenterPrompt]) -> list[np.ndarray]:
        if not prompts:
            return []
        out = []
        with self._torch.inference_mode():
            self._predictor.set_image(image)
            for prompt in prompts:
                clicks = [*prompt.positive, *prompt.negative]
                labels = [1] * len(prompt.positive) + [0] * len(prompt.negative)
                masks, _, _ = self._predictor.predict(
                    point_coords=np.array(clicks, dtype=np.float32) if clicks else None,
                    point_labels=np.array(labels, dtype=np.int32) if clicks else None,
                    box=np.array(prompt.box.as_xyxy(), dtype=np.float32),
                    multimask_output=True,
                )
                out.append(np.asarray(masks) > 0)
        return out

    def close(self) -> None:
        del self._predictor
        if self._info.device == "cuda":
            self._torch.cuda.empty_cache()


@dataclass(frozen=True)
class SegmenterChoice:
    """How to build a segmenter once the GPU gate has decided its device."""

    build: Callable[[DeviceGrant], Segmenter]
    vram_bytes: int
    device: DevicePolicy = "auto"


def sam_choice(
    checkpoint: Path, *, model: str = DEFAULT_SAM_MODEL, device: DevicePolicy = "auto"
) -> SegmenterChoice:
    if model not in SAM_MODELS:
        raise SegmenterError(f"unknown model {model!r}; known: {sorted(SAM_MODELS)}")
    return SegmenterChoice(
        build=lambda grant: SamSegmenter(checkpoint, model=model, grant=grant),
        vram_bytes=SAM_MODELS[model].vram_bytes,
        device=device,
    )
