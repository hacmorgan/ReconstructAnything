// Which items of a tuning package the chosen knob values keep. No DOM, so Node can test it.
// The rules must match the Python ones exactly (tuning/depth_filter.py `filter_keeps`, and
// the package builders' histograms): tests/tuning/test_filter_js.py checks them.

// The fields of tuning/knobs.py KNOBS that the page uses; a test checks they match.
export const KNOBS = {
  "min-consistent-cams": {
    label: "Minimum consistent cameras",
    kind: "exact",
    keep: "at-least",
    score: "nmod",
    target: "engine-override",
    translation: null,
    integer: true,
    step: 1,
  },
  "min-consistent-cams-low-sim": {
    label: "Minimum consistent cameras for weak matches",
    kind: "exact",
    keep: "at-least",
    score: "nmod",
    target: "engine-override",
    translation: null,
    integer: true,
    step: 1,
  },
  "max-sim": {
    label: "Maximum similarity",
    kind: "exact",
    keep: "at-most",
    score: "sim",
    target: "fused-cloud",
    translation: null,
    integer: false,
    step: 0.01,
  },
  "min-views": {
    label: "Minimum views",
    kind: "exact",
    keep: "at-least",
    score: "views",
    target: "engine-override",
    translation:
      "filters the fused cloud by its view count; " +
      "the engine instead needs this many agreeing views during fusion",
    integer: true,
    step: 1,
  },
  "large-triangles": {
    label: "Large triangle factor",
    kind: "exact",
    keep: "below",
    score: "edge_ratio",
    target: "engine-override",
    translation: null,
    integer: false,
    step: 0.1,
  },
  "cloud-distance": {
    label: "Distance from the dense cloud",
    kind: "estimate",
    keep: "at-most",
    score: "cloud_distance",
    target: "cut",
    translation: null,
    integer: false,
    step: 0.001,
  },
};

const CAMS = "min-consistent-cams";
const CAMS_LOW = "min-consistent-cams-low-sim";

const TYPED = {
  float32: Float32Array,
  uint8: Uint8Array,
  uint32: Uint32Array,
  int32: Int32Array,
};

// Typed-array views of the package's arrays file, by name. Each array starts 8-byte aligned.
export function viewArrays(manifest, buffer) {
  const arrays = {};
  for (const a of manifest.arrays) {
    arrays[a.name] = new TYPED[a.dtype](buffer, a.offset, a.count * a.width);
  }
  return arrays;
}

// The number of items a knob acts on: points, or faces of a mesh.
export function itemCount(manifest, arrays) {
  return manifest.kind === "mesh" ? arrays.index.length / 3 : arrays.position.length / 3;
}

// 1 for each item every knob keeps, else 0. `values` maps knob id to value; a knob left out
// takes its stock value, and a value of null turns the knob off. Scores are float32 and
// values doubles, so each comparison is in float64, as numpy compares them in Python.
export function keepMask(manifest, arrays, values) {
  const n = itemCount(manifest, arrays);
  const keep = new Uint8Array(n).fill(1);
  const chosen = {};
  for (const info of manifest.knobs) {
    chosen[info.knob] = info.knob in values ? values[info.knob] : info.stock;
  }
  if (CAMS in chosen) {
    keepConsistentCameras(keep, arrays.sim, arrays.nmod, chosen[CAMS] ?? 0, chosen[CAMS_LOW] ?? 0);
  }
  for (const [id, value] of Object.entries(chosen)) {
    if (id === CAMS || id === CAMS_LOW || value === null) continue;
    const { keep: rule, score } = KNOBS[id];
    keepByScore(keep, arrays[score], rule, value);
  }
  return keep;
}

// AliceVision's DepthMapFilter rule: a weak match (similarity 1 or more) is promoted by 2 when
// it has enough consistent cameras, and counts as strong only if its lowered similarity is
// below 1. A weak match goes with 1 consistent camera or fewer; a strong one with fewer than
// minCc - 1.
function keepConsistentCameras(keep, sim, nmod, minCc, minCcLow) {
  for (let i = 0; i < keep.length; i++) {
    const promoted = nmod[i] >= minCcLow - 1 && sim[i] >= 1;
    const lowered = promoted ? sim[i] - 2 : sim[i];
    const weak = lowered >= 1;
    if (weak ? nmod[i] <= 1 : nmod[i] < minCc - 1) keep[i] = 0;
  }
}

function keepByScore(keep, score, rule, value) {
  if (rule === "at-most") {
    for (let i = 0; i < keep.length; i++) if (!(score[i] <= value)) keep[i] = 0;
  } else if (rule === "at-least") {
    for (let i = 0; i < keep.length; i++) if (!(score[i] >= value)) keep[i] = 0;
  } else if (value > 0) {
    // `below`: a factor of 0 or less is off.
    for (let i = 0; i < keep.length; i++) if (!(score[i] < value)) keep[i] = 0;
  }
}
