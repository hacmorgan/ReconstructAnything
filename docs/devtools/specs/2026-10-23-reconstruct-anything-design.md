# ReconstructAnything — design

Date: 2026-10-23
Status: draft for review

## 1. Purpose

ReconstructAnything pairs an LLM agent with deterministic photogrammetry software, in the spirit
of reverseEngineerAnything (agent + decompiler). Given a user prompt and a folder of photos, the
agent inspects the capture, decides what is likely to go wrong, configures and runs
AliceVision (through Meshroom pipeline graphs), inspects the results, and iterates until the
reconstruction is good enough, the budget runs out, or the capture itself is the limit.

**Audience.** Personal tool first, beta-tested by the author on their own captures; designed to be
published (open source) once it works.

**v1 success.** On a hard object-centric capture (the motivating case: a xylophone with thin metal
legs and reflective resonators over a patterned carpet) it either recovers the target parts or
concludes, with evidence, that the capture is the limit and says what to reshoot — with less
hands-on fiddling than tuning Meshroom by hand. On an easy capture it finishes without asking the
user anything.

## 2. Key decisions

| Decision | Choice |
|---|---|
| Agent harness | MCP server; any MCP client (Claude Code first) is the agent loop |
| Engine | AliceVision driven through Meshroom pipeline graphs, one pinned engine version per release; v1 version chosen by Spike 0 (section 10) |
| Division of labour | The server owns facts, execution and records; the agent owns every judgement (approach B: diagnostics + recipes + experiments) |
| Runtime, v1 | Agent and engine both on `enzo` (Arch Linux, GTX 980 4 GiB); engine execution behind a Runner port so remote / RTX 3090 placement is a later adapter |
| Evaluation | Metrics, rendered views, reprojection into photos and user-stated goal checks, combined by the agent; image-heavy evidence is sampled |
| Autonomy | Agent judgement: proceeds within budget when confident, raises doubts before expensive runs; hard limits enforced by the server |
| Levers, v1 | Engine parameters (via recipes), image curation, masking, capture advice |
| Storage | Hot working data on local NVMe, cold archive on a larger disk; disk checks are hard rules; failed and superseded experiments auto-pruned to evidence-only when a Job ends |
| Language | Python |
| Repository | `~/src/personal/ReconstructAnything` |

## 3. Domain components

The agent sits outside the system and calls MCP tools. Six areas inside it (Storage, 3.6, sits beside the five in the diagram and serves all of them):

```
                         ┌──────────────────────────┐
     user prompt ──────► │  AGENT (MCP client)      │ ◄──── sampled images / renders
     + data path         │  judgement & decisions   │
                         └────────────┬─────────────┘
                                      │ MCP tools
 ┌────────────────────────────────────┼────────────────────────────────────────┐
 │ JOB (aggregate root)  goals · budget · ledger of experiments · final report │
 │                                    │                                        │
 │  CAPTURE                 ENGINE                   EXPERIMENTATION           │
 │  ┌───────────────┐       ┌────────────────┐       ┌───────────────────┐     │
 │  │ Image Set     │       │ Engine         │       │ Experiment        │     │
 │  │ Inspector ────┼─find─►│ Catalogue      │◄─val──┤  config+hypothesis│     │
 │  │ Scene         │ ings  │ Recipe Library ├─────► │  lineage, status  │     │
 │  │  Assessment   │       │ Pipeline Config│       │ Runner (port)     │     │
 │  │ Curation      ├──────►│                │       │  └ local Meshroom │     │
 │  │ Masking ◄─────┼──┐    │                │       │  └ remote (later) │     │
 │  └───────────────┘  │    └────────────────┘       └─────────┬─────────┘     │
 │                     │ object frame                  outputs  │              │
 │  EVALUATION  ───────┘ ◄─────────────────────────────────────┘              │
 │  ┌──────────────────────────────────────────────────────────────────┐      │
 │  │ Object Frame · Metrics · Renders · Reprojection · Goal Checks    │      │
 │  │                         → Evidence                               │      │
 │  └──────────────────────────────────────────────────────────────────┘      │
 └─────────────────────────────────────────────────────────────────────────────┘
```

### 3.1 Job (aggregate root)

One reconstruction request: the user prompt, data path, optional **Goals**, a **Budget**, the
ledger of experiments, recorded approvals, and the final **Report**.

- Budget: iterations, wall-clock time and GPU-hours are hard limits enforced by the server; a
  token budget and an image budget are recorded and reported but advisory (the server cannot see
  the agent's token spend). The Job also holds an "ask before runs estimated above N hours"
  threshold and a plateau length (default 3).
- Default hard limits (20 iterations, 8 wall-clock hours, 4 GPU-hours) apply unless the user
  approves others. Creating a Job whose every hard limit is at or below its default needs no
  question. Limits above the defaults, or none, are the user's to approve (decided 2026-11-03),
  asked as other approvals are (6, Approvals); not approved, the Job is still created, with each
  raised limit at its default. A new Job also needs approval when it would bring a fresh budget
  round an existing one: a second open Job over the same photos (one not ended, or whose records
  cannot be read, which counts as open and is named), or a Job after the most recent one over
  them ended with a hard limit used up or with a declined approval as its last decision. Not
  approved, it is refused and the decline is recorded on that Job (the open one, else the ended
  one). No tool raises the limits of an existing Job. Each decision is recorded with the question
  shown, so the Report lists it; a new Job starts within the defaults and gets raised limits only
  after their approval is recorded. The checks and the creation hold a creation lock, so two
  creations over the same photos cannot both pass them.
- All Job state lives on disk under a job directory. A Job is resumable from a fresh agent session.

### 3.2 Capture

- **Image Set** — source photos plus per-image facts: EXIF focal length and lens identity,
  resolution, motion-photo flag, content hash. *Invariant: source files are never modified.*
- **Capture Inspector** — deterministic checks producing **Findings** (severity, affected images,
  evidence): blur, exposure spread, lens/focal switches, near-duplicates, coverage gaps, background
  dominance, motion-photo payloads. It also chooses which images are worth the agent's attention
  (a contact sheet plus outliers). It never decides what the scene contains.
- **Scene Assessment** — written by the agent: scene traits (thin structures, reflective, textured
  background, low texture, …), confidence and open doubts, each citing the findings and images
  that support it. This makes the agent's judgement explicit and auditable.
- **Curation** — named **Image Selections**: what is included, exclusion reasons, and normalised
  working copies (for example with motion-photo video payloads removed). Several selections can
  coexist.
- **Masking** — a **Mask Set** for a selection, with provenance (method, model, prompts) and
  coverage statistics. Seeded from the Object Frame (3.5); optionally refined by a SAM-style
  segmenter. To protect thin parts, a refined mask is always the union of the segmenter's mask and
  the dilated projection of the object's own reconstructed points. Optional per experiment.

### 3.3 Engine

- **Engine Catalogue** — node types, parameter names, types, defaults and ranges, and the engine
  version, read from the installed engine rather than from documentation or model memory.
  *Invariant: no pipeline configuration may reference a parameter the catalogue does not know.*
- **Recipe Library** — versioned, named parameter deltas (`thin-structures`, `reflective`,
  `textured-background`, `low-vram`, `draft`). Each declares the traits it targets, every
  parameter change with its rationale, expected effect on time / VRAM / noise, conflicts with
  other recipes, and the engine versions it supports. Recipes are data so others can contribute
  them.
- **Pipeline Configuration** — one concrete, validated graph: base pipeline + ordered recipes +
  one-off overrides + Image Selection + optional Mask Set + target stage. It has a fingerprint
  used for caching and for detecting repeated attempts.
- **Dense Engine** — S3/S4 run on Meshroom (default) or OpenMVS, both from Meshroom's SfM and
  undistorted images. OpenMVS options come from its own catalogue, read from the pinned build. The
  fused dense cloud from Meshroom's depth maps is an output of Meshroom dense runs only (the
  OpenMVS path makes no Meshroom depth maps); it compares with either engine's results on the
  same solve (added 2026-10-29).

### 3.4 Experimentation

- **Experiment** — a Pipeline Configuration plus the agent's hypothesis (what changed and what it
  expects), parent experiment (lineage forms a tree), stage reached, status, failure class,
  outputs and actual cost. *Invariants: immutable once run; reproducible from its record.*
- **Runner (port)** — executes a configuration up to a stage, reports progress and log excerpts,
  and classifies failures. v1 has a local adapter on `enzo`; a remote adapter (the RTX 3090
  machine) comes later.
- **Cost Model** — estimates time and VRAM per stage from image count, resolution and parameters,
  with an uncertainty that narrows as it learns from completed experiments.

### 3.5 Evaluation

- **Object Frame** — an oriented box around the object, derived after the sparse stage and
  confirmed by the agent (3.5.1). Versioned on the Job. Used to frame renders, scope metrics,
  bound meshing, and seed masks.
- **Metrics**, **Renders**, **Reprojection** and **Goal Checks** produce one **Evidence** bundle
  per experiment (section 5).

#### 3.5.1 Deriving the Object Frame without per-image segmentation

Worked out in 3D from the sparse reconstruction, deterministically:

1. Cameras in an object-centric capture orbit and aim at the object: the least-squares point
   nearest all optical axes gives the object centre, the camera ring radius its rough extent.
2. Fit the dominant plane (floor / carpet) and remove points within a small distance of it.
   Vertical parts such as legs survive; casters near the floor are handled with a reduced
   threshold close to the plane.
3. Take the connected cluster around the centre and fit a box oriented to the floor normal, padded.
4. The agent confirms with **one** annotated render sheet (top and side views with the box drawn),
   accepting it or adjusting it in words ("extend 10% at the low end").

Projecting the box into every photo yields coarse region-of-interest masks for free. If the sparse
reconstruction has no points on a part (e.g. the legs), the box visibly stops short of the floor;
the Object Frame reports this, which is a direct cue for capture advice.

A shiny part may survive in the sparse cloud only as small fragments, each too small to count as
a cluster. A fragment of at least a few points that lies mostly in the object's footprint and
within one link of the padded box is a loose part. It joins the object's own points, so it can
move any face of the box (a top face included), and the Object Frame reports it with the faces
it moved.

*Assumption: static object, moving camera.* Turntable captures are out of scope.

### 3.6 Storage

- **Storage Policy** — a hot root on fast local disk (engine cache and working data), an archive
  root on a larger, slower disk, a free-space floor, and an optional per-Job quota.
- **Disk checks** — the Cost Model also estimates disk use per stage. *Hard rule: the server
  refuses to start a run whose estimate would breach the free-space floor*, and monitors free space
  during a run, cancelling it cleanly (failure class: out of disk) if the floor is reached. Job
  status reports disk used per experiment and remaining headroom.
- **Retention classes** for each experiment's outputs:
  - *Kept* — the best experiment and anything the user pins: full outputs, moved to the archive
    root once cold.
  - *Evidence-only* — the record, metrics and renders (small) are kept forever; heavy
    intermediates (depth maps, dense intermediates) are deleted.
  - Outputs of an experiment pruned this way are marked *pruned*, not lost: the experiment remains
    reproducible from its record.
- **Auto-prune on Job end** — when a Job ends, failed and superseded experiments are pruned to
  evidence-only automatically. Any other deletion happens only on request.
- **Shared-cache safety** — the engine caches node outputs by parameter hash and child experiments
  reuse their parents' outputs. *Invariant: pruning never deletes an output that a kept, queued or
  running experiment depends on* (reference counting over cache entries).
- **Interfaces** — exposed as MCP tools (usage, prune) and as a plain command-line entry point the
  user can run without the agent; both offer a dry run listing what would go and its size.

## 4. Experiment lifecycle

### 4.1 Stages

| Stage | Contents | Indicative cost on a GTX 980 | Question answered |
|---|---|---|---|
| S0 Inspect | Capture Inspector only, no engine | seconds | Is the capture usable; what are the scene traits? |
| S1 Sparse | camera init, features, matching, structure from motion | minutes | Do cameras register; is there sparse structure on the target parts? |
| S2 Preview | dense at heavy downscale (optionally a camera subset), coarse mesh | tens of minutes | Do thin / reflective parts survive dense filtering at all? |
| S3 Full | dense at target resolution, mesh | hours | Real geometry |
| S4 Texture | texturing with JPEG/PNG textures | minutes to an hour | Viewable deliverable |

Costs are placeholders until the Cost Model has history. A child experiment reuses its parent's
outputs for every stage its configuration does not invalidate (relying on the engine's own
per-node caching); estimates cover only the stages that re-run.

### 4.2 States

```
 Proposed ──► Awaiting approval ──► Queued ──► Running ──► Succeeded ──► Evaluated
    │               │ (declined)                  │
    │               ▼                             ├──► Failed (classified) ──► Evaluated
    └──────────► Withdrawn                        └──► Cancelled
```

- Proposed: validated against the catalogue, with a cost estimate.
- One GPU slot in v1: one running experiment, the rest queued.
- Failures are classified (out of GPU memory, SfM did not converge, too few cameras registered,
  empty dense cloud, …) with *suggested* remedies. The server never retries on its own.
- Runs are asynchronous: starting returns at once; the agent waits with a timeout.

### 4.3 Proceed or ask

Hard rules, enforced by the server:

1. A run whose estimate exceeds the remaining budget requires a recorded approval. The budget
   itself is the user's: hard limits above the defaults, and a second open Job over the same
   photos, need the user's approval when the Job is created (3.1).
2. **No blind full runs**: an S3 run requires an evaluated S2 in the same lineage whose dense
   settings differ only in resolution or camera subset — unless the agent records an override
   reason.

Advisory rules, in the agent's playbook — ask first when:

- the Scene Assessment has low-confidence traits or open doubts;
- S1/S2 evidence is ambiguous (metrics fine, renders missing target parts);
- the configuration departs from recipes by several one-off overrides;
- the estimate exceeds the Job's ask threshold;
- the capture itself looks like the limit — then propose capture advice rather than spend GPU time.

Otherwise proceed and record why. Approvals and declines are stored with the evidence that was
shown at the time.

### 4.4 Stopping

- **Satisfied** — any stated goals pass and the agent judges the evidence sufficient.
- **Budget exhausted** — report the best experiment so far.
- **Plateau** — N consecutive experiments without meaningful improvement (default 3).
- **Capture-limited** — best result plus specific reshoot advice.

The Report gives the best experiment and its artefacts, the lineage narrative (each hypothesis and
whether it held), approvals, and capture advice.

## 5. Evaluation and sampling

### 5.1 Tiered evidence

The server computes everything deterministic over all the data at no token cost. The agent sees:

1. **Numbers** (always): stage metrics and deltas from the parent.
2. **One summary image**: a contact sheet of fixed-view renders, once per Object Frame and solve.
3. **Targeted images** (on request): reprojection overlays, close-ups, source photos.

The default tier follows the stage (decided 2026-11-03). For an experiment whose stage builds no
surface (the camera solve, S1) the default is numbers only (tier 1). For any experiment that
produced a mesh or dense cloud (S2, S3, S4, Meshroom or OpenMVS) the default adds the summary
image (tier 2), because numbers alone rarely show whether a surface holds the object. An explicit
tier always wins. While an engine run is live, rendering is refused unless the agent accepts the
risk of rendering on the GPU beside it; a default tier 2 then falls back to tier 1 with a note
saying so, rather than failing.

Images are always downscaled and composited server-side. Usage counts against the Job's image
budget.

### 5.2 Metrics

- **S1**: share of cameras registered and which failed; reprojection error; track-length spread;
  sparse point count; per-intrinsic focal estimates; share of points on the object versus
  background.
- **S2/S3**: dense point count and on-object share; mesh connected components and the largest
  one's share; holes; triangle count; bounding-box proportions.
- **S4**: texture coverage and untextured-face share.
- **Failures**: failure class plus the relevant log excerpt.

### 5.3 Renders

A fixed viewpoint set framed on the Object Frame (top, front, back, two sides, two obliques, one
low oblique at leg height), identical across a Job's experiments so parent and child compare
directly. Point cloud and mesh are rendered separately; mesh shading should make holes and thin
parts visible. Rendering must be headless on `enzo`.

### 5.4 Reprojection

The server renders the mesh from every solved camera and compares each with its photo. With masks
it scores silhouette agreement and a **"present in photo, missing in model"** score per camera —
the direct signal for lost legs or keys. Without masks it produces overlays only. The agent is
shown a sample: by default 4 cameras spread over viewing angles plus the 2 worst scorers,
composited into one image, with missing regions highlighted.

### 5.5 Goal checks

Only when the user states goals. The agent turns them into structured criteria on the Job; each
evaluates to pass, fail or cannot-evaluate, with its evidence.

- **Presence** ("legs and casters present") — agent verdict from targeted renders and overlays.
- **Completeness** ("no holes in the keys") — region metrics plus agent verdict.
- **Dimensions** — out of scope in v1 (no scale); report cannot-evaluate. Proportions may be
  checked.

### 5.6 Comparison and provenance

An evidence diff between any two experiments gives metric deltas and same-view render pairs. Every
Evidence bundle records what was sampled and why, so any decision can be traced to the images
actually shown.

## 6. MCP surface

**Transport**: stdio in v1; HTTP later for split agent/engine hosts.

**Prompt**: a `reconstruct` playbook carrying the agent's operating rules (tiers, when to ask,
hypotheses, stopping), so every client gets the same behaviour.

**Resources** (read-only): recipes, a Job's ledger, its report.

**Tools**, by area (names indicative; inputs defined in the plan):

- **Job** — create job (asking the user before limits above the defaults or a second open Job
  over the same photos, 3.1); open (resume) job, reattaching to any run in flight; job status
  (budget used/remaining, best experiment, ledger summary); request approval.
- **Capture** — inspect capture; sample images; record scene assessment; create selection; create
  mask set (with a composited spot-check of overlays).
- **Engine** — search catalogue (unknown names return nearest valid matches); list / describe
  recipes; propose experiment (validates, lists invalidated stages, estimates cost — never runs).
- **Storage** — disk usage (per Job and experiment, free space against the floor); prune (dry run
  by default; deletes only on request or via auto-prune at Job end); pin / unpin an experiment.
- **Experimentation** — start experiment (enforces hard rules, returns immediately); wait for
  experiment (with timeout: progress, current node, log excerpt); cancel; list experiments
  (lineage tree with hypotheses and headline metrics).
- **Evaluation** — propose / adjust / accept object frame; get evidence (default tier by stage,
  5.1); get reprojection; render view; compare experiments; set goals; record goal verdict.
- **Report** — write report (structured content, rendered to Markdown in the job directory).

Rules for every tool:

- Every mutation is written to the Job ledger with a timestamp and the agent's stated reason.
- Every image-returning tool reports image budget used and remaining.
- The server never decides: no automatic retries, recipe choice or escalation; suggestions are
  labelled as such.
- No general escape hatch: no arbitrary shell, no unvalidated parameters. Catalogue-validated
  overrides are the only way off the recipes, so experiments stay reproducible.
- Errors name what was wrong and the valid alternatives.

**Approvals.** If the client supports MCP elicitation, the server asks the user directly and
records the answer. Otherwise the agent relays the question in chat and records the reply verbatim,
and the ledger marks the approval "relayed by agent".

## 7. Scope

### In v1

Everything in sections 3–6, on `enzo`, with a starter recipe set, local Runner and Markdown report.

### Out of v1

- **v2: post-processing as suggested follow-ups** — levelling (from the Object Frame floor plane),
  cropping (to the Object Frame), scaling, and export in known units (e.g. millimetres for
  Onshape, JPEG/PNG textures for CloudCompare).
- **v2: Scale Reference** — reference type (a measured sheet of paper, a tape laid in the scene, a
  measured dimension of the object), points identified in 2D in several photos and triangulated
  with the solved cameras, a residual per point, and the resulting scale factor. A deterministic
  detector proposes sub-pixel corners or graduations; the user (via a small local point-picker
  page) or the agent confirms which are which. Two or more references where possible, so their
  disagreement serves as the error bar. No checkerboard or printed targets required.
- Remote Runner and the RTX 3090 machine; HTTP transport.
- Other engines (COLMAP). OpenMVS moved into v1 as a dense engine (Task 32, 2026-10-29).
- Non-object-centric captures (rooms, turntables, aerial).
- Concurrent experiments.

## 8. Test scenarios

Deterministic, no GPU (against stored fixtures of engine outputs):

1. An unknown or misspelt parameter is rejected, with the nearest valid names suggested.
2. Two conflicting recipes are rejected, naming the conflict.
3. Changing a dense-only parameter invalidates only dense-and-later stages, and the estimate covers
   only those.
4. A run over budget is refused without a recorded approval; an S3 run with no evaluated S2 in its
   lineage is refused without an override reason.
5. Source images are byte-identical after curation; working copies of motion photos open as plain
   JPEGs.
6. Ultra-wide frames mixed into a main-camera set are flagged as a lens switch.
7. Object Frame on a sparse cloud with legs reaches the floor; with the leg points removed it stops
   short and says so.
8. Removing part of a fixture mesh raises the "present in photo, missing in model" score for the
   cameras that see that part, and only those.
9. A server killed mid-run reopens the Job and reattaches to the run without restarting it.
10. Re-proposing an existing experiment yields the same fingerprint and hits the cache.
11. A run whose disk estimate breaches the free-space floor is refused; a run that reaches the floor
    mid-way is cancelled and classified as out of disk.
12. Ending a Job prunes its failed and superseded experiments to evidence-only, keeps the best and
    pinned ones, and never deletes a cache entry that a kept experiment depends on; a pruned
    experiment can be re-run from its record.

Engine integration, on `enzo`:

13. Meshroom's public sample dataset runs to S2 end to end within the default budget.
14. A forced out-of-memory failure is classified, a remedy suggested, and nothing retried.

End to end, judged by the author:

15. The xylophone capture: the agent flags textured background and thin structures, frames the
    object including its legs, and either recovers the legs or concludes the capture is the limit
    with specific reshoot advice.
16. An easy capture completes without asking the user anything.

## 9. Environment findings (enzo, 2026-10-23)

- `meshroom-bin` 2021.1.0 is installed: a frozen binary bundle with its own AliceVision and CUDA
  10.2 runtime (supports the GTX 980's Maxwell architecture). Its node definitions live inside a
  compiled `library.zip`, so there is no importable `meshroom` Python module; its CLIs are
  `meshroom_photogrammetry` and `meshroom_compute` (no `meshroom_batch`, which is newer).
- A separate system `alice-vision` 3.2.0 (Arch package) is installed **without GPU depth maps**: it
  ships no depth-map estimation binary or library, only headers. A Meshroom built on it would have
  no working DepthMap node (sparse-only draft meshing).
- Arch's CUDA is 13.3. CUDA 13 dropped compilation for Maxwell GPUs such as the GTX 980, so any
  build targeting the 980 needs a CUDA 12.x toolchain (in practice, a container build).
- A source build of current Meshroom (`yay -S meshroom`) was in progress at the time of writing; per
  the above it would lack GPU depth maps.
- Disks: 124 GB free on the NVMe root (ext4). A 3.6 TB NTFS disk (`sda2`, label "games", shared
  with a dual-booted Windows) already has an fstab entry at `/mnt/storage` (ntfs-3g, root-owned)
  and is the intended archive root. An unrelated ext4 partition (`nvme0n1p9`) is left alone.
- Python on `enzo` is 3.14.

### Phase 0 results (2026-10-23)

- **Engine pinned: Meshroom 2025.1.0** (AliceVision 3.3.0, bundled CUDA 12.1 runtime with native
  sm_52 code) at `~/opt/meshroom-2025.1.0`. Runs GPU depth maps on the GTX 980 at default settings
  (mini6 sample: DepthMap 45 s, +1.2 GiB VRAM over the desktop's ~2 GiB). 23 GB installed, 13 GB
  of it an image-segmentation plugin (kept pending Task 23).
- **Catalogue**: built from the installed node files imported against the v2025.1.0 source tag;
  103 nodes. Parameter enable/invalidate rules that are lambdas are recorded as dynamic.
- **Graphs**: template-style `.mg` run with `meshroom_compute --cache`; node cache folders are
  computable before a run; unchanged upstream nodes are reused. `meshroom_batch --cache` is ignored
  in this release. SfM is not bit-reproducible. Cancelling needs the engine's child process
  signalled directly.
- **Rendering**: moderngl on a standalone EGL context, ~2 ms per camera at quarter resolution;
  camera convention and a mesh-frame flip documented in the Spike 3 write-up.
- **Approvals**: Claude Code supports MCP elicitation; only the user (or the user's own hook) can
  answer.

### Xylophone captures (2026-10-29)

- First capture (40 photos): the vibraphone's polished keys are missing from Meshroom's depth maps
  themselves; filtering changes did not help. Second capture (95 photos, higher ring, instruments
  apart) recovered nearly all keys.
- On the same SfM, OpenMVS (2019 image, CPU) produced much cleaner meshes than Meshroom Meshing;
  fused Meshroom depth maps kept more thin parts than OpenMVS's dense cloud. Redux timings: S1
  21 min, Meshroom S3 38 min + S4 5.5 min; OpenMVS full chain 92 min on 12 shared threads.
- Two instruments separated cleanly by a line in plan view (floor normal), where box crops overlap.

## 10. Risks and first spikes

| Risk | Mitigation |
|---|---|
| Engine version on the 980 — **resolved: 2025.1.0** | **Spike 0**, in order: (1) the official prebuilt Meshroom release (self-contained, bundles its own CUDA runtime) — check its GPU code includes the 980's architecture, then run the sample dataset to S2; (2) fallback: pin `meshroom-bin` 2021.1 (proven on the xylophone; catalogue from the v2021.1.0 source tag; older parameter set); (3) last resort: build AliceVision with CUDA 12 in a container. The RTX 3090 removes the constraint later. |
| Catalogue source: node definitions may not be importable (they are not, for `meshroom-bin`) | **Spike 1**: build the catalogue for the pinned version — from the release's own Python node descriptors, or from the matching Meshroom source tag, falling back to the AliceVision CLIs' help output. |
| Driving graphs headlessly to a chosen stage with the pinned version | **Spike 2**: run a custom graph to S1 headless and locate its outputs. |
| Headless rendering on `enzo` | **Spike 3**, before building Evaluation. |
| Parameter names change between releases | Versioned catalogue; recipes declare supported versions; one pinned version per release. |
| Segmenter and AliceVision competing for 4 GiB VRAM | Never run both on the GPU at once; the segmenter may run on CPU (it is optional). |
| Client support for MCP elicitation unknown | Check during planning; fall back to "relayed by agent". |
| Long runs vs MCP tool timeouts | Asynchronous runs with wait-with-timeout (section 4.2). |
| Disk exhaustion on the 124 GB root | Storage component (3.6): hard disk-floor rule, auto-prune at Job end, archive to the NTFS disk. Hot data stays on NVMe: NTFS on a spinning disk is slow for the engine's many small files. |
| Archive disk is shared with Windows | ntfs-3g refuses a read-write mount of a hibernated (Fast Startup) volume; the archive is treated as optional — when it is not mounted, archiving is deferred, never written to the mountpoint directory. |
| Cost model cold start | Seed from sample-dataset timings; show wide uncertainty early. |
| Publishing: licensing and employer IP | AliceVision and Meshroom are MPL-2.0 and SAM 2 Apache-2.0 (to be confirmed); confirm the author's employment IP terms before publishing. |
