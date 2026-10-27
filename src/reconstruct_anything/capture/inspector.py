"""Capture Inspector: deterministic checks over an Image Set, producing Findings.

`inspect_capture` is a pure function of the Image Set and thresholds; all file reading happened when
the set was loaded. It never decides what the scene contains.

Outliers are judged against the set itself (median and MAD), not absolute limits, because
sharpness and brightness depend on the subject as much as on the capture.
"""

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .findings import AttentionItem, Finding, Severity
from .image_set import ImageFacts, ImageSet, LensKey

_MODEL_CONFIG = ConfigDict(frozen=True, extra="forbid", revalidate_instances="always")
_MAD_TO_SIGMA = 1.4826
_MIN_IMAGES_FOR_STATS = 3
_LISTED_IN_SUMMARY = 3
_OUTLIERS_PER_FINDING = 3
# Findings whose images are worth looking at; the rest are about files, not pixels.
_VISUAL_FINDINGS = frozenset({"lens-switch", "blur", "exposure-spread", "near-duplicates"})


class Thresholds(BaseModel):
    model_config = _MODEL_CONFIG

    # Blur: log-sharpness at least this many robust sigmas below the median ...
    blur_robust_z: float = Field(default=3.0, gt=0)
    # ... and sharpness below this fraction of the median, so a tight set does not flag noise.
    blur_max_ratio: float = Field(default=0.5, gt=0, le=1)
    # Below this median sharpness the set is mostly featureless and "softer than the set"
    # means nothing, so the blur check is skipped.
    blur_min_median_sharpness: float = Field(default=1.0, ge=0)
    # Exposure: brightness this many robust sigmas from the median ...
    exposure_robust_z: float = Field(default=3.0, gt=0)
    # ... and at least this far from it in log2 grey level (1.0 = half or double).
    exposure_min_log2_ratio: float = Field(default=0.6, gt=0)
    # Set-wide: the 5th-95th percentile brightness range, in log2 grey level, that is too wide
    # even when no single frame stands out (for example half the frames shot into the light).
    exposure_max_log2_spread: float = Field(default=1.5, gt=0)
    # Hamming distance between consecutive difference hashes, out of DHASH_SIZE² bits.
    near_duplicate_max_distance: int = Field(default=12, ge=0)
    # Flat frames all hash to zeros; pairs are compared only when both hashed images have at
    # least this grey-level standard deviation.
    near_duplicate_min_contrast: float = Field(default=2.0, ge=0)
    # Robust sigma floor for log-domain statistics, so identical values do not divide by zero.
    min_log_sigma: float = Field(default=0.05, gt=0)


class LensGroup(BaseModel):
    model_config = _MODEL_CONFIG

    key: LensKey
    count: int = Field(gt=0)
    images: tuple[str, ...]


class InspectionReport(BaseModel):
    model_config = _MODEL_CONFIG

    image_set: ImageSet
    thresholds: Thresholds
    lens_groups: tuple[LensGroup, ...]
    findings: tuple[Finding, ...]
    attention: tuple[AttentionItem, ...]


def inspect_capture(
    image_set: ImageSet, *, thresholds: Thresholds | None = None, max_attention: int = 12
) -> InspectionReport:
    if max_attention < 0:
        raise ValueError(f"max_attention must be >= 0, got {max_attention}")
    thresholds = thresholds or Thresholds()
    order = image_set.capture_order()
    by_id = {f.id: f for f in image_set.images}
    ordered = [by_id[i] for i in order]
    lens_groups = _lens_groups(ordered)

    # Each check returns its finding plus that finding's images, strongest outlier first.
    checks: list[tuple[Finding, list[str]] | None] = [
        _no_images(image_set),
        _lens_switch(lens_groups, len(ordered)),
        _blur(ordered, thresholds),
        _exposure(ordered, thresholds),
        _near_duplicates(ordered, thresholds),
        _motion_photos(ordered),
        _unreadable(image_set),
        _unsupported(image_set),
    ]
    results = [c for c in checks if c is not None]
    findings = tuple(f for f, _ in results)
    outliers = [(f.id, ranked) for f, ranked in results if f.id in _VISUAL_FINDINGS]
    return InspectionReport(
        image_set=image_set,
        thresholds=thresholds,
        lens_groups=lens_groups,
        findings=findings,
        attention=_attention(order, outliers, max_attention),
    )


def _lens_groups(ordered: Sequence[ImageFacts]) -> tuple[LensGroup, ...]:
    groups: dict[LensKey, list[str]] = defaultdict(list)
    for facts in ordered:
        groups[facts.lens_key].append(facts.id)
    ranked = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    return tuple(LensGroup(key=k, count=len(v), images=tuple(v)) for k, v in ranked)


def _no_images(image_set: ImageSet) -> tuple[Finding, list[str]] | None:
    if image_set.images:
        return None
    finding = Finding(
        id="no-images",
        severity=Severity.ERROR,
        summary=f"No readable JPEG/PNG/TIFF images in {image_set.root.name or image_set.root}.",
        evidence={
            "unreadable": len(image_set.unreadable),
            "unsupported": len(image_set.unsupported),
        },
    )
    return finding, []


def _lens_switch(groups: Sequence[LensGroup], total: int) -> tuple[Finding, list[str]] | None:
    if len(groups) < 2:
        return None
    main, minority = groups[0], groups[1:]
    affected = sorted(i for g in minority for i in g.images)
    aspects = _differing_aspects(main.key, [g.key for g in minority])
    others = "; ".join(
        f"{g.count}× {_describe(g.key, aspects)}" for g in minority[:_LISTED_IN_SUMMARY]
    )
    if len(minority) > _LISTED_IN_SUMMARY:
        others += f"; +{len(minority) - _LISTED_IN_SUMMARY} more"
    finding = Finding(
        id="lens-switch",
        severity=Severity.WARNING,
        summary=(
            f"{len(affected)} of {total} images differ in {'/'.join(aspects)} from the main "
            f"group ({main.count}× {_describe(main.key, aspects)}): {others}."
        ),
        images=tuple(affected),
        evidence={
            "groups": [
                {
                    "label": g.key.label,
                    "count": g.count,
                    "focal_length_mm": g.key.focal_length_mm,
                    "focal_length_35mm": g.key.focal_length_35mm,
                    "resolution": [g.key.long_side, g.key.short_side],
                    **({"images": list(g.images)} if i else {}),
                }
                for i, g in enumerate(groups)
            ]
        },
    )
    # One representative (the middle frame) per minority group before the rest.
    firsts = [g.images[len(g.images) // 2] for g in minority]
    return finding, firsts + [i for i in affected if i not in firsts]


def _differing_aspects(main: LensKey, others: Sequence[LensKey]) -> list[str]:
    def aspects_of(k: LensKey) -> dict[str, object]:
        return {
            "camera": (k.make, k.model),
            "lens": k.lens_model,
            "focal length": (k.focal_length_mm, k.focal_length_35mm),
            "resolution": (k.long_side, k.short_side),
        }

    reference = aspects_of(main)
    changes = [{a for a, v in aspects_of(k).items() if v != reference[a]} for k in others]
    # Phone lens models name their focal length, so the lens name adds nothing beside it.
    lens_implied = all("focal length" in c for c in changes if "lens" in c)
    return [
        a for a in reference if any(a in c for c in changes) and not (a == "lens" and lens_implied)
    ]


def _describe(key: LensKey, aspects: Sequence[str]) -> str:
    parts = []
    if "camera" in aspects:
        parts.append(" ".join(p for p in (key.make, key.model) if p) or "unknown camera")
    if "lens" in aspects:
        parts.append(key.lens_model or "unknown lens")
    if "focal length" in aspects:
        if key.focal_length_mm is None:
            parts.append("unknown focal")
        else:
            focal = f"{key.focal_length_mm:g}mm"
            if key.focal_length_35mm is not None:
                focal += f" ({key.focal_length_35mm}mm equiv.)"
            parts.append(focal)
    if "resolution" in aspects:
        parts.append(f"{key.long_side}x{key.short_side}")
    return ", ".join(parts)


def _robust(values: np.ndarray, floor: float) -> tuple[float, float]:
    median = float(np.median(values))
    sigma = _MAD_TO_SIGMA * float(np.median(np.abs(values - median)))
    return median, max(sigma, floor)


def _blur(ordered: Sequence[ImageFacts], t: Thresholds) -> tuple[Finding, list[str]] | None:
    if len(ordered) < _MIN_IMAGES_FOR_STATS:
        return None
    scores = np.array([f.signals.sharpness for f in ordered])
    if float(np.median(scores)) < t.blur_min_median_sharpness:
        return None
    logs = np.log(np.maximum(scores, 1e-6))
    median_log, sigma = _robust(logs, t.min_log_sigma)
    median = math.exp(median_log)
    log_threshold = min(
        median_log - t.blur_robust_z * sigma, median_log + math.log(t.blur_max_ratio)
    )
    threshold = math.exp(log_threshold)
    flagged = sorted(
        (s, f.id) for f, s, v in zip(ordered, scores, logs, strict=True) if v < log_threshold
    )
    if not flagged:
        return None
    ids = [i for _, i in flagged]
    finding = Finding(
        id="blur",
        severity=Severity.WARNING,
        summary=(
            f"{len(ids)} of {len(ordered)} images are much softer than the set "
            f"(sharpness below {threshold:.0f} vs median {median:.0f}): {_examples(ids)}."
        ),
        images=tuple(sorted(ids)),
        evidence={
            "metric": "variance of Laplacian on greyscale thumbnail",
            "median": round(median, 2),
            "threshold": round(threshold, 2),
            "scores": {i: round(float(s), 2) for s, i in flagged},
        },
    )
    return finding, ids


def _exposure(ordered: Sequence[ImageFacts], t: Thresholds) -> tuple[Finding, list[str]] | None:
    if len(ordered) < _MIN_IMAGES_FOR_STATS:
        return None
    brightness = np.array([f.signals.brightness for f in ordered])
    logs = np.log2(np.maximum(brightness, 1.0))
    median_log, sigma = _robust(logs, t.min_log_sigma)
    deviation = logs - median_log
    limit = max(t.exposure_robust_z * sigma, t.exposure_min_log2_ratio)
    p05, p95 = np.percentile(logs, [5, 95])
    spread = float(p95 - p05)
    outliers = sorted(
        (-abs(d), f.id, b)
        for f, d, b in zip(ordered, deviation, brightness, strict=True)
        if abs(d) >= limit
    )
    if outliers:
        flagged = outliers
    elif spread > t.exposure_max_log2_spread:
        flagged = sorted(
            (-abs(d), f.id, b)
            for f, d, b, v in zip(ordered, deviation, brightness, logs, strict=True)
            if v <= p05 or v >= p95
        )
    else:
        return None
    ids = [i for _, i, _ in flagged]
    median = 2**median_log
    evidence: dict = {
        "metric": "mean grey level (0-255) on greyscale thumbnail",
        "median_brightness": round(median, 1),
        "range": [round(median * 2**-limit, 1), round(median * 2**limit, 1)],
        "p05_p95": [round(2**p05, 1), round(2**p95, 1)],
        "log2_spread": round(spread, 2),
        "max_log2_spread": t.exposure_max_log2_spread,
        "brightness": {i: round(float(b), 1) for _, i, b in flagged},
    }
    for name, values in (
        ("exposure_time_s", [f.exposure_time_s for f in ordered]),
        ("iso", [f.iso for f in ordered]),
    ):
        present = [v for v in values if v is not None]
        if present:
            evidence[name] = {"min": min(present), "max": max(present)}
    if outliers:
        summary = (
            f"{len(ids)} of {len(ordered)} images are much darker or brighter than the set "
            f"(median grey {median:.0f}, expected {evidence['range'][0]:.0f}"
            f"-{evidence['range'][1]:.0f}): {_examples(ids)}."
        )
    else:
        summary = (
            f"Brightness varies widely across all {len(ordered)} images (5th-95th percentile "
            f"grey {2**p05:.0f}-{2**p95:.0f}); extremes: {_examples(ids)}."
        )
    finding = Finding(
        id="exposure-spread",
        severity=Severity.WARNING,
        summary=summary,
        images=tuple(sorted(ids)),
        evidence=evidence,
    )
    return finding, ids


def _hamming(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


def _near_duplicates(
    ordered: Sequence[ImageFacts], t: Thresholds
) -> tuple[Finding, list[str]] | None:
    runs: list[list[str]] = []
    distances: list[int] = []
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        contrast = min(prev.signals.dhash_contrast, cur.signals.dhash_contrast)
        if contrast < t.near_duplicate_min_contrast:
            continue
        distance = _hamming(prev.signals.dhash, cur.signals.dhash)
        if distance > t.near_duplicate_max_distance:
            continue
        distances.append(distance)
        if runs and runs[-1][-1] == prev.id:
            runs[-1].append(cur.id)
        else:
            runs.append([prev.id, cur.id])
    if not runs:
        return None
    members = [i for run in runs for i in run]
    finding = Finding(
        id="near-duplicates",
        severity=Severity.INFO,
        summary=(
            f"{len(runs)} run(s) of consecutive near-identical frames covering {len(members)} "
            f"of {len(ordered)} images: {_examples([' = '.join(r) for r in runs], 2)}."
        ),
        images=tuple(members),
        evidence={
            "metric": "Hamming distance between difference hashes of consecutive frames",
            "max_distance": t.near_duplicate_max_distance,
            "distances": distances,
            "runs": runs,
        },
    )
    return finding, [r[1] for r in runs]


def _motion_photos(ordered: Sequence[ImageFacts]) -> tuple[Finding, list[str]] | None:
    motion = [f for f in ordered if f.motion_photo]
    unscanned = sorted(f.id for f in ordered if f.trailer_scan_failed)
    if not motion and not unscanned:
        return None
    located = [f for f in motion if f.motion_photo_payload_bytes is not None]
    unlocated = sorted(f.id for f in motion if f.motion_photo_payload_bytes is None)
    payload = sum(f.motion_photo_payload_bytes or 0 for f in located)
    parts = []
    if located:
        parts.append(
            f"{len(located)} of {len(ordered)} images are motion photos carrying "
            f"{payload / 1e6:.1f} MB of embedded video"
        )
    if unlocated:
        parts.append(
            f"{len(unlocated)} of {len(ordered)} images are marked as motion photos in XMP "
            "but no embedded video found"
        )
    if unscanned:
        parts.append(f"{len(unscanned)} JPEG(s) could not be scanned for an embedded video")
    finding = Finding(
        id="motion-photo",
        severity=Severity.INFO,
        summary="; ".join(parts) + ".",
        images=tuple(sorted({f.id for f in motion} | set(unscanned))),
        evidence={
            "payload_bytes": payload,
            "without_located_payload": unlocated,
            "trailer_scan_failed": unscanned,
        },
    )
    return finding, []


def _unreadable(image_set: ImageSet) -> tuple[Finding, list[str]] | None:
    if not image_set.unreadable:
        return None
    ids = [u.id for u in image_set.unreadable]
    finding = Finding(
        id="unreadable-files",
        severity=Severity.WARNING,
        summary=f"{len(ids)} image file(s) could not be decoded and are left out: "
        f"{_examples(ids)}.",
        images=tuple(ids),
        evidence={"reasons": {u.id: u.reason for u in image_set.unreadable}},
    )
    return finding, []


def _unsupported(image_set: ImageSet) -> tuple[Finding, list[str]] | None:
    if not image_set.unsupported:
        return None
    suffixes: dict[str, int] = defaultdict(int)
    for name in image_set.unsupported:
        suffixes[name.rsplit(".", 1)[-1].lower() if "." in name else "(none)"] += 1
    kinds = ", ".join(f"{n}× .{s}" for s, n in sorted(suffixes.items()))
    finding = Finding(
        id="unsupported-files",
        severity=Severity.INFO,
        summary=f"{len(image_set.unsupported)} file(s) are not JPEG/PNG/TIFF and are ignored: "
        f"{kinds}.",
        images=image_set.unsupported,
        evidence={"by_suffix": dict(suffixes)},
    )
    return finding, []


def _examples(items: Sequence[str], limit: int = _LISTED_IN_SUMMARY) -> str:
    shown = ", ".join(items[:limit])
    return shown + (f" (+{len(items) - limit} more)" if len(items) > limit else "")


def _attention(
    order: Sequence[str], outliers: Sequence[tuple[str, list[str]]], limit: int
) -> tuple[AttentionItem, ...]:
    """The strongest few outliers of each finding, round-robin, up to half the budget; the rest
    an even spread over capture order for a contact sheet."""
    reasons: dict[str, list[str]] = defaultdict(list)
    outlier_budget = limit // 2
    queues = [(fid, list(ranked[:_OUTLIERS_PER_FINDING])) for fid, ranked in outliers]
    while len(reasons) < outlier_budget and any(q for _, q in queues):
        for fid, queue in queues:
            if queue and len(reasons) < outlier_budget:
                reasons[queue.pop(0)].append(f"outlier: {fid}")

    spread = min(limit - len(reasons), len(order))
    if spread > 0:
        picks = {round(k * (len(order) - 1) / max(spread - 1, 1)) for k in range(spread)}
        for k in sorted(picks):
            reasons[order[k]].append("contact sheet")
    position = {image: k for k, image in enumerate(order)}
    return tuple(
        AttentionItem(image=i, reasons=tuple(reasons[i])) for i in sorted(reasons, key=position.get)
    )
