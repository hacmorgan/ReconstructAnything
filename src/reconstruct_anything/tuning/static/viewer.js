// The tuning viewer: draws one package, with a slider per knob, and sends one commit or cancel.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// A module import cannot send the token header, so it carries this script's query.
const { KNOBS, viewArrays, keepMask, itemCount } = await import(
  `./filter.js${new URL(import.meta.url).search}`
);

const TOKEN = new URLSearchParams(location.search).get("token") ?? "";
const REMOVED_COLOUR = 0xff1f8f;
const DEBOUNCE_MS = 30;
// Keeps the session's idle timer from running out while the user is still working.
const PING_MS = 5 * 60 * 1000;
const ENDED =
  "This tuning session has ended. Ask the agent to open a new one to tune again.";
const UNREACHABLE =
  "The tuning server cannot be reached: the session has ended, or the ssh tunnel is down. " +
  "Check the tunnel and reload, or ask the agent to open a new session.";
const COMMITS_AS = {
  "engine-override": "Commits as an engine setting for a child experiment.",
  "fused-cloud": "Commits as a setting of the tool's fused cloud. It does not reach Meshing.",
  cut: "Commits as a face filter in the deliverable cut.",
};

const $ = (id) => document.getElementById(id);
const fmt = (n) => n.toLocaleString("en");

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined));
  return node;
}

// --- talking to the session -----------------------------------------------------------------

// The server says the session is no longer open.
class SessionEnded extends Error {}
// The server could not be reached, or its reply broke off: the session may still be open.
class Unreachable extends Error {}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      ...options,
      cache: "no-store",
      headers: { ...options.headers, "X-Tuning-Token": TOKEN },
    });
  } catch (err) {
    console.error(`tuning viewer: ${path} could not be reached`, err);
    throw new Unreachable(err.message, { cause: err });
  }
  if (response.status === 410) throw new SessionEnded();
  return response;
}

async function bodyText(response) {
  try {
    return await response.text();
  } catch (err) {
    console.error("tuning viewer: the reply broke off", err);
    throw new Unreachable(err.message, { cause: err });
  }
}

// A 409 means "ended" only when it says the session is no longer open; the server's other
// 409s ("being recorded") leave it open.
function saysNotOpen(text) {
  return /^this tuning session is (committed|cancelled|ended)\b/.test(text);
}

async function errorText(response) {
  const text = await bodyText(response);
  try {
    return JSON.parse(text).error ?? text;
  } catch {
    return text;
  }
}

async function readArrays(response) {
  const total = Number(response.headers.get("Content-Length"));
  if (!total || !response.body) return response.arrayBuffer();
  const bytes = new Uint8Array(total);
  const reader = response.body.getReader();
  let done = 0;
  for (;;) {
    const chunk = await reader.read();
    if (chunk.done) break;
    bytes.set(chunk.value, done);
    done += chunk.value.length;
    status(`Loading the model: ${((100 * done) / total).toFixed(0)}% of ${(total / 1e6).toFixed(0)} MB`);
  }
  return bytes.buffer;
}

function status(text, isError = false) {
  const node = $("status");
  if (node === null) return;
  node.className = isError ? "message error" : "message";
  node.textContent = text;
}

// --- the page -------------------------------------------------------------------------------

let manifest;
let arrays;
let scene;
const values = {};
const sliders = {};
let redrawTimer = null;
let pingTimer = null;
// Whether the user has moved a control since the last ping.
let touched = false;

async function main() {
  try {
    const response = await request("/manifest");
    if (response.status === 403) {
      status("This link has no valid token. Open the exact link the agent gave you.", true);
      return;
    }
    if (!response.ok) {
      status(await errorText(response), true);
      return;
    }
    manifest = JSON.parse(await bodyText(response));
    const data = await request("/arrays");
    if (!data.ok) {
      status(await errorText(data), true);
      return;
    }
    let buffer;
    try {
      buffer = await readArrays(data);
    } catch (err) {
      console.error("tuning viewer: the model's download broke off", err);
      throw new Unreachable(err.message, { cause: err });
    }
    arrays = viewArrays(manifest, buffer);
  } catch (err) {
    if (err instanceof SessionEnded) return showEnded();
    if (err instanceof Unreachable) return finish(el("p", { textContent: UNREACHABLE }));
    throw err;
  }
  for (const info of manifest.knobs) values[info.knob] = info.stock;
  scene = buildScene();
  buildPanel();
  redraw();
  pingTimer = setInterval(ping, PING_MS);
}

// Only while the tab is shown and the user has moved a control since the last ping, so an
// abandoned page still lets the session time out.
async function ping() {
  if (document.visibilityState !== "visible" || !touched) return;
  touched = false;
  try {
    await request("/ping", { method: "POST" });
  } catch (err) {
    if (err instanceof SessionEnded) showEnded();
    // Unreachable: logged by request; the next commit or ping says more.
  }
}

function summary() {
  const noun = manifest.kind === "mesh" ? "faces" : "points";
  const where = manifest.stopping_point === "mesh" ? "final mesh" : "dense cloud";
  const shown = manifest.thinned
    ? `${fmt(manifest.items_shown)} of ${fmt(manifest.items_full)} ${noun} shown`
    : `${fmt(manifest.items_full)} ${noun}`;
  return `Experiment ${manifest.experiment} · ${manifest.engine} · ${where} · ${shown}`;
}

function buildPanel() {
  $("summary").textContent = summary();
  const knobs = manifest.knobs.map(knobCard);
  const showRemoved = el("input", { type: "checkbox", checked: true, id: "show-removed" });
  showRemoved.addEventListener("change", () => {
    scene.removed.visible = showRemoved.checked;
    scene.render();
  });
  const flip = el("button", { type: "button", textContent: "Turn upside down" });
  flip.addEventListener("click", () => {
    scene.pivot.rotation.x = scene.pivot.rotation.x === 0 ? Math.PI : 0;
    scene.render();
  });
  let pointSize = null;
  if (manifest.kind === "points") {
    const size = el("input", { type: "range", min: 1, max: 8, step: 1, value: 2 });
    size.addEventListener("input", () => {
      scene.kept.material.size = scene.removed.material.size = Number(size.value);
      scene.render();
    });
    pointSize = el("label", {}, "Point size ", size);
  }
  const reset = el("button", { type: "button", textContent: "Reset to stock", id: "reset" });
  reset.addEventListener("click", () => {
    for (const info of manifest.knobs) setValue(info.knob, info.stock);
    scheduleRedraw();
  });
  const commit = el("button", { type: "button", className: "primary", id: "commit" });
  commit.addEventListener("click", sendCommit);
  const cancel = el("button", { type: "button", textContent: "Cancel session", id: "cancel" });
  cancel.addEventListener("click", sendCancel);

  $("body").replaceChildren(
    el("ul", { className: "notes" }, ...manifest.notes.map((n) => el("li", { textContent: n }))),
    el("h2", { textContent: "Knobs" }),
    ...knobs,
    el(
      "div",
      { className: "row" },
      el("label", {}, showRemoved, " Show removed in ", el("span", { className: "swatch" }), " pink"),
      pointSize,
      flip,
    ),
    el("p", { className: "totals", id: "totals" }),
    el("h2", { textContent: "Commit" }),
    el("label", { htmlFor: "comment" }, "Comment (optional)"),
    el("textarea", { id: "comment", placeholder: "Why these values, what you saw" }),
    el("div", { className: "actions" }, commit, reset, cancel),
    el("p", { className: "message", id: "status" }),
  );
  for (const info of manifest.knobs) setValue(info.knob, values[info.knob]);
}

function knobCard(info) {
  const spec = KNOBS[info.knob];
  const slider = el("input", {
    type: "range",
    min: info.minimum,
    max: info.maximum,
    step: spec.integer ? 1 : "any",
  });
  const number = el("input", {
    type: "number",
    className: "num",
    min: info.minimum,
    max: info.maximum,
    step: spec.step,
  });
  const track = el("div", { className: "track" }, slider);
  if (info.stock !== null) {
    const at = (100 * (info.stock - info.minimum)) / (info.maximum - info.minimum || 1);
    track.append(el("span", { className: "tick", title: `stock ${info.stock}`, style: `left: ${at}%` }));
  }
  slider.addEventListener("input", () => {
    const raw = Number(slider.value);
    // With no stock value, the end that keeps everything is off, not a threshold.
    const off = info.stock === null && raw === offEnd(info);
    setValue(info.knob, off ? null : snap(info, raw), { keepSlider: true });
    touched = true;
    scheduleRedraw();
  });
  number.addEventListener("change", () => {
    const raw = number.value.trim();
    setValue(info.knob, raw === "" ? info.stock : snap(info, Number(raw)));
    touched = true;
    scheduleRedraw();
  });
  const meta = el("div", { className: "knob-meta" });
  const notes = [el("p", { className: "knob-note", textContent: COMMITS_AS[spec.target] })];
  if (spec.kind === "estimate") {
    notes.push(
      el("p", {
        className: "knob-note warn",
        textContent:
          "Estimate: the tool computes this score itself, as the engine keeps none. " +
          "The result after a commit may differ from this preview.",
      }),
    );
  }
  if (spec.translation) {
    notes.push(
      el("p", {
        className: "knob-note warn",
        textContent: `Translated setting: the preview ${spec.translation}.`,
      }),
    );
  }
  if (spec.score === "nmod") {
    notes.push(
      el("p", {
        className: "knob-note",
        textContent: "Its removed share holds the other camera knob at its stock value.",
      }),
    );
  }
  const card = el(
    "div",
    { className: "knob" },
    el(
      "div",
      { className: "knob-head" },
      el("span", { className: "knob-label", textContent: spec.label }),
      el("span", { className: `badge ${spec.kind}`, textContent: spec.kind }),
    ),
    el("div", { className: "slider-row" }, track, number),
    meta,
    ...notes,
  );
  sliders[info.knob] = { info, slider, number, meta, card };
  return card;
}

// A slider position as a value the commit accepts: on the knob's step, within its range.
function snap(info, raw) {
  const step = KNOBS[info.knob].step;
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  const stepped = Number((Math.round(raw / step) * step).toFixed(decimals));
  return Math.min(info.maximum, Math.max(info.minimum, stepped));
}

// The end of the track that keeps everything, where "off" sits.
function offEnd(info) {
  return KNOBS[info.knob].keep === "at-most" ? info.maximum : info.minimum;
}

function setValue(id, value, { keepSlider = false } = {}) {
  values[id] = value;
  const { info, slider, number, meta, card } = sliders[id];
  const rule = KNOBS[id].keep;
  if (!keepSlider) slider.value = String(value ?? offEnd(info));
  number.value = value === null ? "" : String(value);
  number.placeholder = value === null ? "off" : "";
  card.classList.toggle("moved", value !== info.stock);
  const shown = value === null || (rule === "below" && value <= 0) ? "off" : String(value);
  const stock = info.stock === null ? "no filter in this run" : `stock ${info.stock}`;
  meta.replaceChildren(
    el("strong", { textContent: shown }),
    ` (${stock}) · ${removedText(info, value)}`,
  );
}

// What the knob alone removes at this value, read from its full-resolution histogram.
function removedText(info, value) {
  const rule = KNOBS[info.knob].keep;
  if (value === null || (rule === "below" && value <= 0)) return "removes nothing";
  const h = info.histogram;
  if (h.length === 0) return "removed share not known";
  // Past either end of the histogram only a bound is known: removal grows with the value for
  // an at-least knob and shrinks for the others.
  const grows = rule === "at-least";
  let removed;
  let how = "about ";
  const hit = h.find(([t]) => Math.abs(t - value) <= 1e-9 * Math.max(1, Math.abs(value)));
  if (hit) {
    removed = hit[1];
    how = "";
  } else if (value < h[0][0]) {
    removed = h[0][1];
    how = grows ? "at most " : "at least ";
  } else if (value > h[h.length - 1][0]) {
    removed = h[h.length - 1][1];
    how = grows ? "at least " : "at most ";
  } else {
    const i = h.findIndex(([t]) => t > value);
    const [t0, n0] = h[i - 1];
    const [t1, n1] = h[i];
    removed = n0 + ((n1 - n0) * (value - t0)) / (t1 - t0);
  }
  return `removes ${how}${percent(removed / manifest.items_full)} at full resolution`;
}

function percent(share) {
  if (share > 0 && share < 0.001) return "under 0.1%";
  return `${(100 * share).toFixed(1)}%`;
}

function moved() {
  return manifest.knobs.filter((info) => values[info.knob] !== info.stock);
}

// --- drawing --------------------------------------------------------------------------------

function buildScene() {
  const canvas = $("scene");
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  } catch {
    throw new Error("this browser could not start WebGL, which the viewer needs to draw");
  }
  renderer.setPixelRatio(window.devicePixelRatio);
  const world = new THREE.Scene();
  world.background = new THREE.Color(0x202226);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.001, 1000);
  world.add(camera);
  // The model sits in `group`, shifted so its bulk is at the origin of `pivot`, which sits at
  // that centre. Turning `pivot` over then keeps the model on the orbit target.
  const { centre, radius } = bulk();
  const group = new THREE.Group();
  group.position.copy(centre).negate();
  const pivot = new THREE.Group();
  pivot.position.copy(centre);
  // The SfM frame has y pointing down; most models read better turned over.
  pivot.rotation.x = Math.PI;
  pivot.add(group);
  world.add(pivot);

  const n = itemCount(manifest, arrays);
  const per = manifest.kind === "mesh" ? 3 : 1;
  const position = new THREE.BufferAttribute(arrays.position, 3);
  const color = new THREE.BufferAttribute(arrays.color, 3, true);
  const keptIndex = new THREE.BufferAttribute(new Uint32Array(n * per), 1);
  const removedIndex = new THREE.BufferAttribute(new Uint32Array(n * per), 1);
  keptIndex.setUsage(THREE.DynamicDrawUsage);
  removedIndex.setUsage(THREE.DynamicDrawUsage);
  const geometry = (index, withColour) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", position);
    if (withColour) g.setAttribute("color", color);
    g.setIndex(index);
    g.setDrawRange(0, 0);
    return g;
  };

  let kept;
  let removed;
  if (manifest.kind === "mesh") {
    world.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.5));
    const light = new THREE.DirectionalLight(0xffffff, 1.5);
    light.position.set(1, 1, 2);
    camera.add(light);
    const common = { side: THREE.DoubleSide, flatShading: true };
    kept = new THREE.Mesh(
      geometry(keptIndex, true),
      new THREE.MeshStandardMaterial({ ...common, vertexColors: true, roughness: 0.8 }),
    );
    removed = new THREE.Mesh(
      geometry(removedIndex, false),
      new THREE.MeshStandardMaterial({
        ...common,
        color: REMOVED_COLOUR,
        emissive: REMOVED_COLOUR,
        emissiveIntensity: 0.35,
      }),
    );
  } else {
    const common = { size: 2, sizeAttenuation: false };
    kept = new THREE.Points(
      geometry(keptIndex, true),
      new THREE.PointsMaterial({ ...common, vertexColors: true }),
    );
    removed = new THREE.Points(
      geometry(removedIndex, false),
      new THREE.PointsMaterial({ ...common, color: REMOVED_COLOUR }),
    );
  }
  kept.frustumCulled = removed.frustumCulled = false;
  group.add(kept, removed);

  const controls = new OrbitControls(camera, canvas);
  const render = () => renderer.render(world, camera);
  controls.addEventListener("change", render);
  const resize = () => {
    const { clientWidth: w, clientHeight: h } = canvas;
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
    render();
  };
  window.addEventListener("resize", resize);
  camera.near = radius / 1000;
  camera.far = radius * 1000;
  camera.position.copy(centre).add(new THREE.Vector3(0, 0, radius * 2.5));
  controls.target.copy(centre);
  controls.update();
  resize();
  return { render, pivot, kept, removed, keptIndex, removedIndex, per };
}

// The centre and radius of the bulk of the model, so far-flung junk does not shrink it to a dot
// in the first view.
function bulk() {
  const p = arrays.position;
  const count = p.length / 3;
  const stride = Math.max(1, Math.floor(count / 20000));
  const axes = [[], [], []];
  for (let i = 0; i < count; i += stride) {
    for (let a = 0; a < 3; a++) axes[a].push(p[3 * i + a]);
  }
  const median = (xs) => xs.sort((x, y) => x - y)[Math.floor(xs.length / 2)];
  const centre = new THREE.Vector3(...axes.map((xs) => median([...xs])));
  const distances = axes[0].map((_, j) =>
    Math.hypot(axes[0][j] - centre.x, axes[1][j] - centre.y, axes[2][j] - centre.z),
  );
  const radius = distances.sort((x, y) => x - y)[Math.floor(distances.length * 0.95)] || 1;
  return { centre, radius };
}

function scheduleRedraw() {
  clearTimeout(redrawTimer);
  redrawTimer = setTimeout(redraw, DEBOUNCE_MS);
}

function redraw() {
  const start = performance.now();
  const keep = keepMask(manifest, arrays, values);
  const { keptIndex, removedIndex, per } = scene;
  const kept = keptIndex.array;
  const gone = removedIndex.array;
  let k = 0;
  let r = 0;
  if (per === 3) {
    const index = arrays.index;
    for (let f = 0; f < keep.length; f++) {
      const to = keep[f] ? kept : gone;
      const at = keep[f] ? k : r;
      to[at] = index[3 * f];
      to[at + 1] = index[3 * f + 1];
      to[at + 2] = index[3 * f + 2];
      if (keep[f]) k += 3;
      else r += 3;
    }
  } else {
    for (let i = 0; i < keep.length; i++) {
      if (keep[i]) kept[k++] = i;
      else gone[r++] = i;
    }
  }
  upload(scene.kept, keptIndex, k);
  upload(scene.removed, removedIndex, r);
  scene.removed.visible = $("show-removed").checked;
  scene.render();

  const total = keep.length;
  const removedCount = r / per;
  const noun = manifest.kind === "mesh" ? "faces" : "points";
  const share = percent(removedCount / total);
  $("totals").textContent =
    `All knobs together remove ${fmt(removedCount)} of the ${fmt(total)} ${noun} shown (${share}).`;
  $("readout").textContent =
    `Kept ${fmt(total - removedCount)} · removed ${fmt(removedCount)} (${share}) · ` +
    `redrawn in ${Math.round(performance.now() - start)} ms`;
  const count = moved().length;
  const commit = $("commit");
  commit.disabled = count === 0;
  commit.textContent = count === 0 ? "Commit" : `Commit ${count} value${count === 1 ? "" : "s"}`;
  commit.title = count === 0 ? "Move a slider away from its stock value to commit" : "";
}

function upload(object, attribute, count) {
  object.geometry.setDrawRange(0, count);
  if (count === 0) return;
  attribute.clearUpdateRanges();
  attribute.addUpdateRange(0, count);
  attribute.needsUpdate = true;
}

// --- the outcome ----------------------------------------------------------------------------

function setBusy(busy) {
  for (const node of $("body").querySelectorAll("input, textarea, button")) node.disabled = busy;
  if (!busy) redraw();
}

function finish(...content) {
  clearTimeout(redrawTimer);
  clearInterval(pingTimer);
  $("body").replaceChildren(el("div", { className: "outcome" }, ...content));
}

function showEnded() {
  finish(el("p", { textContent: ENDED }));
}

// Runs one commit or cancel with the controls disabled. Whatever goes wrong, the page ends
// up showing the outcome, the ended state, or working controls with an error.
async function whileBusy(waiting, what, action) {
  setBusy(true);
  status(waiting);
  try {
    await action();
  } catch (err) {
    if (err instanceof SessionEnded) return showEnded();
    console.error(`tuning viewer: the ${what} failed`, err);
    setBusy(false);
    if (err instanceof Unreachable) {
      status(
        `Could not reach the server. The ${what} may have been recorded: reload the page to ` +
          "check, or ask the agent.",
        true,
      );
      return;
    }
    status(
      `The server's reply could not be read (${err.message}). Reload the page to see ` +
        "whether the session is still open.",
      true,
    );
  }
}

function sendCommit() {
  const chosen = Object.fromEntries(moved().map((info) => [info.knob, values[info.knob]]));
  const comment = $("comment").value.trim() || null;
  return whileBusy("Recording the commit…", "commit", () => commitValues(chosen, comment));
}

async function commitValues(chosen, comment) {
  const response = await request("/commit", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ values: chosen, comment }),
  });
  if (response.ok) {
    const commit = JSON.parse(await bodyText(response));
    return finish(
      el("p", { textContent: `Committed as tuning commit #${commit.seq}. The agent has the result; you can close this page.` }),
      el(
        "ul",
        {},
        ...commit.values.map((v) =>
          el("li", {
            textContent: `${KNOBS[v.knob].label}: ${v.value} (stock ${v.stock ?? "off"})`,
          }),
        ),
      ),
      commit.comment ? el("p", { textContent: `Comment: ${commit.comment}` }) : null,
    );
  }
  const text = await errorText(response);
  if (response.status === 409 && saysNotOpen(text)) {
    return finish(el("p", { textContent: `${ENDED} (${text}.)` }));
  }
  setBusy(false);
  if (response.status === 409 && text.includes("being recorded")) {
    status("A commit is already being recorded. Wait a moment before trying again.", true);
  } else {
    status(`The commit was not recorded: ${text}`, true);
  }
}

function sendCancel() {
  if (!confirm("Cancel this tuning session? Nothing will be recorded.")) return;
  return whileBusy("Cancelling…", "cancel", cancelSession);
}

async function cancelSession() {
  const response = await request("/cancel", { method: "POST" });
  if (response.ok) {
    return finish(el("p", { textContent: "Cancelled. Nothing was recorded; you can close this page." }));
  }
  const text = await errorText(response);
  if (response.status === 409 && saysNotOpen(text)) {
    return finish(el("p", { textContent: `${ENDED} (${text}.)` }));
  }
  setBusy(false);
  status(`The session was not cancelled: ${text}`, true);
}

main().catch((err) => status(`Something went wrong: ${err.message}`, true));
