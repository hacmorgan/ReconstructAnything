# ReconstructAnything

Give Claude a folder of phone photos. Get back a 3D model of each object, built with open-source
photogrammetry, checked with hard evidence, and kept inside a budget you set.

![95 phone photos of a xylophone and a vibraphone, an arrow, and the textured 3D model of both](docs/img/readme/hero.jpg)

> **Status: early, in development.** The engine, evaluation and MCP tools are built and tested.
> Full agent-driven runs are not done yet. The pictures below came from those engine pieces plus
> a few steps run by hand.

## How it works

ReconstructAnything is an [MCP](https://modelcontextprotocol.io) server. An agent such as Claude
calls its tools to run photogrammetry experiments, judge the results, and ask you before it
spends more than you allowed.

```mermaid
flowchart LR
    U(["You"]) <-->|"photos, goals"| C["Claude (agent)"]
    C <-->|"MCP tools"| S["ReconstructAnything<br/>MCP server"]
    S --> M["Meshroom / AliceVision<br/>camera solve, dense, mesh"]
    S --> O["OpenMVS in Docker<br/>dense, mesh, texture"]
    S --> E["Evaluation<br/>metrics, fixed-view renders,<br/>reprojection vs masks, goals"]
    S --> B{"Budget gate<br/>GPU-hours, iterations,<br/>wall-clock"}
    B -.->|"over a limit: approve?<br/>(Claude Code dialog)"| U
```

- **Cheap experiments first.** Each experiment states a hypothesis. The agent tests it on small
  runs (a subset of photos, a single stage) before it pays for a full build.
- **Budgets are hard limits.** GPU-hours, iterations and wall-clock are capped per job. Going
  over needs your approval in a Claude Code dialog.
- **Evidence, not vibes.** Results are judged on numbers, renders from fixed views, reprojection
  against masks, and goals you set.
- **Live progress.** Inside tmux, a pane beside Claude shows the run as it happens.
- **Work is reused.** Experiments share a cache, so a new one only redoes the stages it changes.
- **A choice of dense engine.** Meshroom or OpenMVS, compared side by side on the same camera
  solve.

## Case study: will the instruments fit the trailer?

The owner needed 3D models of a xylophone and a slightly larger vibraphone, to check in Onshape
that both fit a trailer. Input: 95 photos from a Pixel 10a phone, taken around both instruments.

**Two dense engines, same photos.** OpenMVS (right) keeps the thin legs and frame that Meshroom
(left) melts into blobs. Orange marks holes, where you see the inside of the surface.

![Meshroom mesh on the left, OpenMVS mesh on the right, same view](docs/img/readme/engines.jpg)

**One scene, two objects.** The vibraphone overhangs the xylophone, yet one line in plan view
separates them cleanly.

<img src="docs/img/readme/separation.jpg" alt="Plan view of the dense cloud: vibraphone points in blue, xylophone points in green" width="480">

**A textured model of each instrument.**

![Textured OpenMVS models: the xylophone on the left, the vibraphone on the right](docs/img/readme/models.jpg)

**Proportions for the trailer check.** Footprints (stands included) and heights, in units of the
xylophone's length. The model has no scale yet: one tape-measured length fixes it, and every other
size follows.

<img src="docs/img/readme/footprints.jpg" alt="Plan view of both textured models with footprint boxes: vibraphone 1.15 long, 0.65 wide, 0.73 tall; xylophone 1.00 long, 0.52 wide, 0.63 tall" width="640">

## Status

- **Built and tested:** jobs, budgets and the ledger; capture inspection; recipes and the engine
  catalogue; the Meshroom runner and the OpenMVS engine; metrics, renders, object frames, masks,
  reprojection and goals; storage pruning and archiving; the MCP server with approval dialogs;
  the agent playbook, the final report, and per-object cuts (each object's cloud and mesh, floor
  removed, separated from its neighbours).
- **Tuning viewer:** the agent opens a browser view of an experiment's dense cloud or mesh over
  `ssh -L`; the user sets filter thresholds by eye and commits them for the agent to apply.
- **Next:** end-to-end runs judged by a person.
- **Runs on:** one Linux machine with an NVIDIA GPU (a GTX 980 so far).

## Under the hood

Python 3.12, the MCP Python SDK, Meshroom/AliceVision, OpenMVS in Docker, and moderngl (headless
EGL) for renders.

Building, testing and running it: [docs/development.md](docs/development.md).

License: undecided (no license file yet; all rights reserved until one is chosen).
