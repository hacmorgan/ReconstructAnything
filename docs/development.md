# Developer notes

How to build, test and run ReconstructAnything. The project overview is in the [README](../README.md).

## Development

Python 3.12, managed by [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

## Hosts

- This machine: where code is edited. Unit tests run here.
- `diegbro_wifi` (Ubuntu 24.04, RTX PRO 500 Blackwell 6 GiB, the engine host from 2026-12-01):
  a git working copy at `~/src/personal/ReconstructAnything`, pushed to from the `diegbro`
  remote. Other sessions share this host: message them before long GPU or CPU runs.
- `enzo` (Arch Linux, GTX 980 4 GiB, the first engine host): the same layout, from the `enzo`
  remote.

Each engine host has Meshroom at `~/opt/meshroom-2025.1.0` and its source tag at
`~/opt/meshroom-src-2025.1.0` (diegbro's are copies of enzo's), and the OpenMVS image
`reconstruct-anything/openmvs:2.4.0-cpu` (diegbro's was loaded from enzo's with `docker save`).

`scripts/sync-host.sh <remote>` pushes the current branch (committed state only) to that host,
checks it out there and runs `uv sync`.

## Engine tests

Tests marked `engine` or `gpu` are skipped unless `RA_ENGINE_TESTS=1`. Run them on the engine host:

```sh
scripts/sync-host.sh diegbro
ssh diegbro_wifi 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 ~/.local/bin/uv run pytest -q'
```

## OpenMVS dense engine

S3/S4 can run on OpenMVS (`dense_engine="openmvs"`) from a pinned local Docker image, built once
on enzo (CPU build; see `docker/openmvs/Dockerfile` for the CUDA 12 build for the GTX 980):

```sh
docker build -t reconstruct-anything/openmvs:2.4.0-cpu docker/openmvs
```

The runner checks the image's build label against the shipped OpenMVS catalogue
(`engine/openmvs/catalogues/`); after changing the build, re-dump it with
`scripts/openmvs/dump_catalogue.py`.

## MCP server

`reconstruct-anything serve` runs the MCP server over stdio (official `mcp` SDK 2.x,
`MCPServer`). An MCP client launches it, for example Claude Code on enzo:

```sh
claude mcp add reconstruct-anything -- \
    uv run --directory ~/src/personal/ReconstructAnything reconstruct-anything serve
```

`--config` picks the storage policy (default `~/.config/reconstruct-anything/config.toml`) and
`--jobs-root` overrides its jobs root. Tools are stateless and take a job id; every tool that
changes a job takes a `reason`, recorded in the job's ledger. Tool groups:

- Job: `create_job` (asks the user before limits above the defaults or a second open job over
  the same photos), `list_jobs`, `open_job`, `get_job_status`.
- Capture: `inspect_capture`, `sample_images`, `record_scene_assessment`, `create_selection`,
  `create_mask_set`.
- Engine: `search_catalogue`, `list_recipes`, `describe_recipe`, `propose_experiment`.
- Storage: `disk_usage`, `prune`, `pin_experiment`, `unpin_experiment`.
- Experimentation: `start_experiment`, `wait_for_experiment`, `get_experiment_status`,
  `cancel_experiment`, `withdraw_experiment`, `rerun_from_record`, `list_experiments`,
  `describe_experiment`.
- Evaluation: `propose_object_frame`, `adjust_object_frame`, `accept_object_frame`,
  `list_object_frames`, `get_evidence` (by default numbers only for S1, plus the fixed-view
  sheet for a run that built a surface), `record_evaluation`,
  `get_reprojection`, `render_view`, `compare_experiments`, `show_render_pair`,
  `compare_engines`, `set_goals`, `check_goals`, `record_goal_verdict`.
- Approvals: `request_approval` (an elicitation dialog where the client supports it),
  `record_relayed_approval` (only for clients without elicitation).
- Tuning: `open_tuning_session` (builds the package, serves it on loopback and returns the
  `ssh -L` command and URL), `wait_for_tuning`, `cancel_tuning`. One session at a time; it
  stops once the agent sees its outcome, or when the server exits (which first waits up to
  10 s for a commit in flight). `[tuning] ssh_host` in the config file sets the host the ssh
  command names (default this machine's hostname).

Read-only resources: `recipes://library`, `recipes://{recipe_id}`, `jobs://{job_id}/ledger`,
`jobs://{job_id}/report`.

### Live check: approvals in Claude Code on enzo

With the user at enzo's desktop, after syncing (`scripts/sync-host.sh enzo`, clean tree, no run using
the checkout). Uses a throwaway jobs root and a folder of a few non-private photos.

1. `ssh enzo`, then `cd ~/src/personal/ReconstructAnything && uv run pytest tests/mcp -q`.
2. Confirm no Claude Code `Elicitation` hook is configured (look for `Elicitation` in
   `~/.claude/settings.json` and the project's `.claude/settings*.json`): a hook could answer
   the dialog instead of the user.
3. Register for this project only (`--scope local` writes the entry to `~/.claude.json`):
   `claude mcp add --scope local reconstruct-anything -- uv run --directory
   ~/src/personal/ReconstructAnything reconstruct-anything serve --jobs-root
   /tmp/ra-live-check/jobs` (one line), then `claude mcp list` shows it connected.
4. Start `claude --debug` in an empty directory and note the protocol version it negotiated
   with the server (the MCP lines of the debug log; 2025-11-25 is expected).
5. Ask the agent to create a job over the photo folder with `max_gpu_hours` 0, then propose an
   S1 experiment. `propose_experiment` notes that starting it needs an approval.
6. Smoke-test rendering from a server Claude Code launched: once an S1 run exists (step 10), or
   on any finished experiment, ask for `propose_object_frame`; an image must come back
   (`rendered_on: gpu`), which proves EGL works under Claude Code.
7. Ask the agent to start the experiment: `start_experiment` is refused with `[budget]`; the
   agent calls `request_approval`. Check the dialog appears, its multi-line message is
   readable (experiment, estimate, "of 0 GPU-hours", "exceeds the job's gpu_hours limit"), with
   an optional Comment field and Accept / Decline.
8. Press decline. The tool returns `declined`, state `withdrawn`, and `start_experiment` is
   refused; the ledger (`jobs://<job>/ledger`) ends with `approval.recorded`, actor `user`,
   `decision: declined`.
9. Propose again, request approval, and dismiss or cancel the dialog: declined, start blocked.
10. Propose again and accept: `start_experiment` must then queue it, its
    `approval` naming the approval just recorded (an index into the job's approvals). This
    launches a real S1 run, so do it only while no other run is in progress; cancel it straight
    away with `cancel_experiment` unless it is needed for step 6.
11. Ask the agent to call `record_relayed_approval` for a proposed experiment: it must be
    refused ("supports elicitation"). With an eliciting client an experiment is left awaiting
    approval only when the job changed while the dialog was open; the refusal comes before any
    state check, so it holds then too (tested in `tests/mcp/test_approvals.py`).
12. Limits dialog: copy the photos to a second folder under `/tmp/ra-live-check` (so no open
    job covers it) and ask the agent to create a job over it with `max_iterations` 50 and no
    GPU-hour limit. Check the dialog names the folder, each limit against its default
    ("iterations: 50 (default 20), above the default", "GPU-hours: unlimited (default 4)") and
    the agent's reason. Decline: the job is still created, with `raised_limits: "each raised
    limit at its default"`, the resulting `limits` and a note in the result, and its ledger ends with `approval.recorded`, actor `user`, `decision:
    declined`. Then ask for another job over the first folder with default limits: the dialog
    asks about a second open job and names the step-5 job. Decline: no job is created, the
    result points at the step-5 job, and the decline is in that job's ledger. A job with every
    limit at or below its default over a folder with no open job must create without a dialog.
13. Optional: repeat step 7 from a background subagent to see whether the dialog reaches the
    user there (undocumented; a cancel must still block the run).
14. Progress pane: run step 5 and the step-10 start inside tmux on enzo, with Claude Code in a
    pane. `create_job` opens a pane beside it without taking focus, showing the new job, and
    `start_experiment` shows the run in the same pane; it updates during the run and keeps
    updating while you switch tmux windows and back. Outside tmux nothing opens and no tool
    result changes. Ask for `end_job`: the pane closes. Quit Claude Code with a pane open: it
    closes with the server. Over plain ssh (no tmux),
    `reconstruct-anything watch --job <id>` shows the same view.
15. Tuning session (needs a succeeded S2 or later experiment, a Meshroom dense cloud being the
    first case): ask the agent to open a tuning session on it at `dense-cloud`. Check the result
    shows the `ssh -N -L` command naming the host your laptop reaches enzo by (set
    `[tuning] ssh_host` if the hostname is wrong), the URL and the knobs. Run the command on the
    laptop, open the URL there: the viewer loads. Move a knob, commit with a comment:
    `wait_for_tuning` returns `committed` with the values and `follow_ups`, the agent proposes
    the child experiment with `tuning_commit` and explains any translation or estimate, and the
    ledger has one `tuning.committed` entry, actor `user`. Reload the page: it shows "This
    tuning session has ended", since the finished session keeps serving that page (for 10
    minutes with no request, or until the next open or the server exits). Open again: the old
    URL stops answering. Ask the agent to cancel the new session: the result is `cancelled`, no
    ledger entry is added, and its page shows the ended message. Open a third time and quit
    Claude Code: the URL stops answering.
16. Tuning on a real job (run it on enzo with the user; it reads the euphonium job, so register
    the server for that job's jobs root instead of `/tmp/ra-live-check/jobs`). Job
    `20261112-025521-euphonium`:
    - OpenMVS experiment 7. Ask the agent to open a session at `dense-cloud`, then another (after
      cancelling the first) at `mesh`. For each: run the `ssh -N -L` command on the laptop and
      open the URL there. Flip the orientation and check the cloud or mesh turns the right way up.
      Read the redraw time shown on the page while you move a knob (`min-views` for the cloud,
      `cloud-distance` for the mesh): it should stay interactive, and note the figure.
    - A Meshroom experiment (5 or 6), at both `dense-cloud` and `mesh`. Same checks, with
      `min-consistent-cams` and `max-sim` on the cloud and `cloud-distance` on the mesh.
    - Commit once on the OpenMVS dense cloud with a comment. Check `wait_for_tuning` returns
      `committed`, and that the agent proposes the follow-up with
      `propose_experiment(stage=..., dense_engine="openmvs", parent=7, overrides=...,
      tuning_commit=<seq>)`, naming the experiment's own stage and engine. The agent must still
      ask before the run spends GPU time.
    - If the open is refused with "rerun", the experiment's cache was pruned before any
      package of it was built. That is the expected message, not a fault. A package built
      before the prune is reused, so the open then succeeds.
17. Afterwards: `claude mcp remove --scope local reconstruct-anything` (removes the entry from
    `~/.claude.json`) and `rm -r /tmp/ra-live-check`.

## Progress pane

When the MCP server runs inside tmux, `create_job` and `start_experiment` open a pane beside the
agent's with the live progress view of the job (without taking focus); it closes when the job
ends or the server exits. Outside tmux nothing opens. To turn it off, add this to the config
file:

```toml
[progress_pane]
enabled = false
```

The same view runs by hand, in any terminal: `reconstruct-anything watch [--job ID]`.

## Storage commands

`reconstruct-anything` manages a job's disk without the agent (`--job` takes a job directory or
a job id under the configured hot root):

```sh
uv run reconstruct-anything usage --job JOB
uv run reconstruct-anything prune --job JOB            # dry run: what would go, and its size
uv run reconstruct-anything prune --job JOB --apply    # prune failed (and, once ended, superseded) runs
uv run reconstruct-anything pin --job JOB 4 --reason "keep this mesh"
uv run reconstruct-anything archive --job JOB          # an ended job's kept outputs to the archive disk
uv run reconstruct-anything restore --job JOB
```
