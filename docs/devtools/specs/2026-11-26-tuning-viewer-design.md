# Tuning viewer

Status: approved by the user, 2026-11-30.

## Intent

Some filters in a reconstruction drop points or faces whose score falls below a threshold. Today
the agent picks those thresholds blind, runs the engine and judges the result, so finding a good
value costs a run per guess. On hard objects (reflective surfaces, thin parts, patchy coverage)
no default is right, and what is right depends on what the user needs the model for.

The user wants a viewer with sliders. Moving a slider redraws the cloud or mesh at once, with the
points or faces that the threshold would drop removed. When the user is happy, the chosen values
go back into the job. The agent then reruns the following steps from there with those values, so
the next experiment is built on a value the user chose by eye, not on a guess.

The motivating case is the euphonium job (20261112-025521-euphonium): shiny silver plating, with
geometry missing at the valve block and the bottom bow. The user's goal there is dimensional
accuracy. The viewer helps by removing junk (floor, bridging triangles, floaters) without removing
real surface. It cannot add surface the engine never found; separate work on masking and image
preprocessing covers that.

## Goals

- A browser view of one experiment's cloud or mesh, with sliders that redraw live.
- Each slider says plainly how faithful it is (the three kinds below).
- Committed values feed back into the job, recorded and reproducible like any other decision.
- Usable from the user's laptop while the job lives on enzo.
- Opened by the agent when it is unsure of its own read, or whenever the user asks.

## Non-goals

- Live re-meshing. Meshroom's Meshing and OpenMVS's ReconstructMesh build the surface with a graph
  cut; a changed cloud needs a run to rebuild the mesh.
- Settings that only a full rerun can change (downscaling, matching, neighbour counts): the
  agent and user decide those together, as now.
- Measuring, editing or painting the model in the viewer.
- Several experiments side by side (later, perhaps).
- A project log that later jobs learn from. The commit records enough to build one later; the log
  is not built here.

## Anti-goals (a failure even if it works)

- A preview that differs from what the committed value produces, without saying so.
- A committed value that cannot be reproduced from the experiment's record: every commit becomes
  either a catalogue-validated engine override or a recorded setting of the tool's own steps.
- The viewer writing engine outputs, or changing anything in the job other than recording a
  commit.
- Reachable from the network. It listens on enzo's loopback only and is reached through ssh.
- An open viewer blocking MCP tool calls or the server shutting down cleanly.

## Three kinds of knob (decided by the user)

1. **Exact.** The engine computes a score and filters on it. The viewer reproduces the filter, so
   the preview is what a rerun with that value gives.
2. **Estimate.** A score the tool computes itself, as a stand-in where the engine keeps no score.
   The viewer marks it as approximate. Committing it either sets one of the tool's own steps,
   or needs translating into an engine setting that may not have the same effect, and the viewer
   says which.
3. **Not tunable live.** Ignored by the viewer.

## What the spike showed (euphonium job, 2026-11-12)

Full findings: the spike's `findings.md`, with scripts on enzo under `~/ra-outputs/spike-scores/`.

- AliceVision keeps the unfiltered DepthMap depth and similarity maps in its cache, plus
  DepthMapFilter's per-pixel count of consistent cameras. Re-applying the filter matched
  Meshroom's own output with 0 mismatches over 48.75M pixels, on two experiments.
- MeshFiltering's large-triangle filter is exact on the cached pre-filter mesh.
- OpenMVS keeps a per-point view count in its dense cloud and a per-pixel confidence in its depth
  maps. It keeps no per-face score.
- Of the scores the tool can compute, distance from a face to the dense cloud separates real
  surface from junk best. Triangle size works only on Meshroom meshes. Connected-piece size is
  dangerous on thin parts. Visibility counts are weak and slow.
- About 18 bytes per face in the browser; meshes are thinned to about 1M faces, and scores
  computed at full resolution are carried to the kept faces.
- There is no ground truth for junk. Defaults need checking by eye.

## First set of knobs

Two stopping points, each a view of one experiment.

**Dense cloud** (after the depth maps, before meshing):

| Knob | Engine | Kind | Commit becomes |
|---|---|---|---|
| Consistent cameras needed (`minNumOfConsistentCams`) | Meshroom | exact | DepthMapFilter override on a child experiment |
| Consistent cameras needed where similarity is weak (`minNumOfConsistentCamsWithLowSimilarity`) | Meshroom | exact | DepthMapFilter override on a child experiment |
| Highest similarity cost kept | Meshroom | exact for the tool's fused cloud | setting of the tool's fused cloud; no engine setting, so it does not reach Meshing |
| Views needed per point | OpenMVS | exact on the cloud, estimate for the mesh | DensifyPointCloud `number-views-fuse` on a child experiment, flagged as a translation |

The fused cloud's own `min_views` is not a slider in this version: it counts distinct views per
voxel after the other filters, so a thinned preview could not show it exactly. It stays a
setting the agent can change as now.

The Meshroom dense-cloud package holds sampled depth-map pixels (not fused voxels), each with its
view, consistent-camera count and similarity cost, so all three Meshroom knobs act per pixel and
stay exact on the sample. The OpenMVS package holds sampled points of its dense cloud, each with
its view count. Active knobs combine: an item is kept only when it passes every one. The viewer
shows what each knob and all knobs together remove as a share of the package's items.

**Final mesh** (after meshing and clean-up):

| Knob | Engine | Kind | Commit becomes |
|---|---|---|---|
| Large-triangle factor (`filterLargeTrianglesFactor`) | Meshroom | exact | MeshFiltering override on a child experiment (reruns only MeshFiltering onwards) |
| Distance to the dense cloud | both | estimate | setting of the deliverable cut |

The Meshroom dense-cloud preview shows the depth-map points that survive the filter. Meshing
fuses those points further, with its own rules. So the preview is exact about which depth
samples survive, not about Meshing's own dense cloud, and the viewer says so.

## Approach

1. **A browser viewer served from enzo.** Chosen by the user (2026-11-12). A small web server
   started by the MCP server on enzo's loopback; the user opens it on the laptop through
   `ssh -L`. The commit is recorded like an approval.
2. A local desktop viewer on enzo (Open3D or similar): simpler to draw, but only at enzo's own
   screen, which the user rarely sits at.
3. Exporting score-tagged files for CloudCompare: no new UI, but the user sets thresholds in
   another tool and types them back, and nothing ties the value to the job.

The user said a local-only viewer would be acceptable, but a browser UI was likely anyway, so
remote use comes cheaply.

## Domain components

```
 Agent ──MCP──► MCP server ──starts──► Tuning session (web server, 127.0.0.1:<port>)
                    │                         │  serves               ▲
                    │ builds                  ▼                       │ ssh -L
                    ▼                   Browser viewer ◄──────────── user's laptop
              Tuning package ◄─reads──  (sliders, live redraw)
              (points/faces +                 │ commit
               scores, per experiment         ▼
               and stopping point)      Ledger: tuning.committed ──► agent proposes child
                                                                     experiment / cut settings
```

- **Tuning package.** For one experiment and stopping point: the geometry thinned to the
  browser's budget, each point or face with its scores, plus what each knob means, its stock
  value (what the experiment ran with), its range and its kind. Built from the experiment's
  outputs and cache, read-only. Written once under the job's evaluation files and named by
  what made it, like the fused cloud. Small enough to keep with the evidence (tens of MB), so the
  heavy cache it came from can be pruned afterwards without losing the session.
- **Knob.** A named threshold over one score, with its kind (exact or estimate) and what a commit
  becomes. Knobs come from a fixed list in the tool, per engine and stopping point; the agent
  cannot invent one.
- **Tuning session.** A web server for one package, bound to loopback on a free port, with an
  unguessable token in its URL. It serves the viewer and the package and accepts one commit. One
  session at a time per MCP server. It ends on commit, on cancel, when the MCP server stops, or
  after a long idle timeout.
- **Viewer.** The page: the model, the sliders, and for each slider its kind, stock value and how
  many points or faces it removes. Removed geometry can be hidden or shown in a warning colour,
  so the user judges what goes, not only what stays. An estimate knob carries a visible warning.
- **Commit.** The values the user chose, with an optional comment. Recorded in the ledger as the
  user's, with the package it was made on, like an approval answered in a dialog. The agent then
  acts on it: proposes a child experiment with the overrides, or applies cut settings, through
  the normal tools and rules. A commit is not itself an approval to spend: a run it leads to goes
  through the usual budget rules.

## What a commit leads to

- **Engine overrides** (DepthMapFilter, MeshFiltering, DensifyPointCloud): the agent proposes a
  child experiment with them, through the normal propose and start tools.
- **Fused-cloud settings** (highest similarity cost): no child experiment. The tool rebuilds its
  fused cloud for that experiment on the CPU; the new setting enters the cloud's identity, so
  the old and new clouds are told apart.
- **Cut settings** (distance to the dense cloud): a new face filter in the deliverable cut, which
  drops mesh faces farther than the threshold from a reference cloud. The reference is the
  tool's fused cloud for a Meshroom mesh, and OpenMVS's dense cloud for an OpenMVS mesh. Both
  are kept outputs that the cut can read again, so the cut stays reproducible. The setting is
  recorded in the deliverable's versioned document.
- A commit may mix kinds. Each kind then gets its own follow-up, and the tool's reply to the
  agent lists them.

A new ledger event, `tuning.committed`, records each commit. Its source is the user, through the
viewer. Its contents are the values, each knob's kind, any translation, the package's identity
and the comment. The report lists commits next to approvals. An experiment or deliverable that
follows a commit refers to it by the event's sequence number, in a field of its own, as well as
in its stated reason.

One commit ends the session. Tuning again means opening a new session.

## Which experiments can be tuned

A session opens only on an experiment that has succeeded and reached the stopping point,
with the right engine for the knobs. If no package exists and its source cache was pruned, the
open is refused, and the error says to rerun the experiment from its record first. Opening never
starts an engine run. A knob's stock value comes from the experiment's recorded configuration,
or from the catalogue's default where the experiment did not set it.

## Flow

1. The agent decides tuning would help (playbook rules below), or the user asks.
2. The agent calls a tool to open a session for an experiment and stopping point. The server
   builds the package if needed, starts the session and returns the URL and the `ssh -L` command
   to show the user. Where the client supports URL-mode elicitation, the server may present the
   link itself.
3. The agent waits for the session with a timeout, as it waits for an experiment.
4. The user tunes and commits, or cancels. The result is recorded and returned to the agent.
5. The agent proposes what follows from the commit and explains it, including any translated
   (estimate) values.

## Requirements and invariants

- **Faithful.** For an exact knob, the set of points or faces the preview removes at a value is
  the set the engine or tool step removes at that value, on the geometry the package holds.
  Thinning for the browser may drop geometry evenly, but never changes which kept items a
  threshold removes.
- **Honest.** Every knob shows its kind. An estimate knob, and a commit that translates a value
  into an engine setting with a different meaning, is labelled as such in the viewer, in the
  ledger entry and in what the tool returns to the agent.
- **Read-only except the commit.** Building a package and serving a session never write engine
  outputs, never take the GPU lock, and never modify an experiment's record. The only job write
  is the package file and the commit entry.
- **Reproducible.** Every commit maps to catalogue-validated overrides or recorded tool settings.
  An experiment that follows a commit names it as its reason.
- **Safe on the network.** Loopback only, token in the URL, no endpoint that runs commands or reads
  files outside the package.
- **Cheap to open.** A package for a 70-photo job builds in a few minutes at most on enzo's CPU,
  needs no GPU, and the page loads in seconds over an ssh tunnel.
- **Gone means gone.** The session stops with the MCP server, and a stale URL gives a clear
  "session ended" page, not an error.
- **Pruning.** While a session is open, pruning refuses to remove the cache folders its package is
  built from. Once the package exists, the session no longer needs them.

## When the agent opens it (playbook)

By default, only when the agent is less confident in its own read: reflective surfaces, thin
structures or suboptimal coverage in the Scene Assessment, or evidence where the metrics look fine
but renders show junk or gaps. Not for easy reconstructions. The user can opt in at any time, for
a job or a single experiment.

## Test scenarios

- Faithfulness: on a synthetic depth-map set with known consistent-camera counts and similarity
  costs, the package's preview at each threshold removes exactly the pixels a reference filter
  removes. Same for large triangles on a synthetic mesh.
- Package building never changes the job directory except for its own file, and holds no locks.
- A commit records the values, kinds, package identity and comment; an estimate knob's commit is
  marked approximate; a translated OpenMVS value is marked as a translation.
- A commit with values outside a knob's range, or for an unknown knob, is refused.
- The session binds to loopback only; a request without the token is refused; a second session
  replaces or refuses (builder's call) without leaving two servers.
- The session ends when the MCP server stops; the agent's wait returns cancelled.
- Pruning refuses the package's source folders while its session is open.
- Live check with the user on the euphonium job: open a session from enzo, reach it over
  `ssh -L` from the laptop, tune the depth-map filter, commit, and have the agent propose the
  child experiment.

## Decided by the user

- Committed values feed back into the job, scoped to that reconstruction; a cross-project log may
  come later (2026-11-12).
- Opened by default when the agent is less confident; opt-in for users who care (2026-11-12).
- The three kinds of knob, and level 3 ignored (2026-11-12).
- A browser viewer served from enzo, used remotely over `ssh -L` (2026-11-12).
- The first version as proposed: the dense-cloud and final-mesh stopping points and their knobs
  (2026-11-26).
- Dimensional accuracy is the euphonium's goal; image-side fixes are preferred over geometry
  changes (2026-11-26).
- Both engines in the first version: Meshroom and OpenMVS, each with both stopping points
  (2026-11-30).

## My calls (for the user to check)

- The commit is not an approval to spend. A run that follows goes through the normal rules.
- The package is a small file kept with the evidence, not a new retention class for the heavy
  cache. Exactness is kept on the sampled geometry. A later rerun recomputes pruned cache as
  any rerun does.
- "Highest similarity cost kept" applies only to the tool's fused cloud, since Meshroom has no
  matching setting.
- The OpenMVS view-count knob commits as `number-views-fuse`, labelled as a translation, since
  fusing with a higher count is not the same as filtering the fused cloud afterwards.
- Removed geometry can be shown in a warning colour, not only hidden.
- One session at a time per MCP server.
- The fused cloud's `min_views` is left out of the sliders, since it can't be shown exactly on a
  thinned preview.
- Distance to the cloud commits as a new face filter in the deliverable cut, using the tool's
  fused cloud (Meshroom) or OpenMVS's dense cloud as reference.
- One commit per session, recorded as a new `tuning.committed` ledger event; follow-ups refer to
  it in a field of their own.
- The `ssh -L` command uses a host name from config (`[tuning] ssh_host`), defaulting to the
  machine's host name.

## Left to the builder

The web framework (the MCP SDK already brings Starlette and Uvicorn), the browser rendering library
and how it is loaded, the thinning method and the browser's point and face budget within the
figures above, the package format, the idle timeout, the port choice, the page's layout and
colours, the exact tool names and inputs, and where the pieces live in the package.

## Risks

- No ground truth for junk: the strongest spike numbers use Meshroom's own mesh as the reference.
- AliceVision's similarity mixes photo-consistency with surface roughness; the weak/strong cut at
  1.0 is hard-coded in the engine.
- The consistent-camera count depends on DepthMapFilter's neighbour and tolerance settings, which
  only a rerun changes.
- Frame conventions differ (Meshroom OBJ is (x, −y, −z) against SfM; AliceVision pixel centres are
  offset by 0.5).
- `scipy` is not yet a dependency (nearest-neighbour distances need it or an equivalent).
