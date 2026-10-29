# ReconstructAnything

An MCP server that lets an LLM agent drive AliceVision/Meshroom photogrammetry: capture
images, run reconstruction jobs, compare experiments and evaluate the results.

License: undecided (no license file yet; all rights reserved until one is chosen).

## Development

Python 3.12, managed by [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest
uv run ruff check .
```

## Hosts

- This machine: where code is edited. Unit tests run here.
- `enzo` (Arch Linux, GPU, photogrammetry engine): a git working copy at
  `~/src/personal/ReconstructAnything`, pushed to from the `enzo` remote.

`scripts/sync-enzo.sh` pushes the current branch (committed state only) to enzo, checks it out
there and runs `uv sync`.

## Engine tests

Tests marked `engine` or `gpu` are skipped unless `RA_ENGINE_TESTS=1`. Run them on enzo:

```sh
scripts/sync-enzo.sh
ssh enzo 'cd ~/src/personal/ReconstructAnything && RA_ENGINE_TESTS=1 uv run pytest -q'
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

- Job: `create_job`, `list_jobs`, `open_job`, `get_job_status`.
- Capture: `inspect_capture`, `sample_images`, `record_scene_assessment`, `create_selection`,
  `create_mask_set`.
- Engine: `search_catalogue`, `list_recipes`, `describe_recipe`, `propose_experiment`.
- Storage: `disk_usage`, `prune`, `pin_experiment`, `unpin_experiment`.
- Experimentation: `start_experiment`, `wait_for_experiment`, `get_experiment_status`,
  `cancel_experiment`, `withdraw_experiment`, `rerun_from_record`, `list_experiments`,
  `describe_experiment`.
- Evaluation: `propose_object_frame`, `adjust_object_frame`, `accept_object_frame`,
  `list_object_frames`, `get_evidence` (tier 1, numbers only, by default), `record_evaluation`,
  `get_reprojection`, `render_view`, `compare_experiments`, `show_render_pair`,
  `compare_engines`, `set_goals`, `check_goals`, `record_goal_verdict`.
- Approvals: `request_approval` (an elicitation dialog where the client supports it),
  `record_relayed_approval` (only for clients without elicitation).

Read-only resources: `recipes://library`, `recipes://{recipe_id}`, `jobs://{job_id}/ledger`,
`jobs://{job_id}/report`.

### Live check: approvals in Claude Code on enzo

With the user at enzo's desktop, after syncing (`scripts/sync-enzo.sh`, clean tree, no run using
the checkout). Uses a throwaway jobs root and a folder of a few non-private photos.

1. `ssh enzo`, then `cd ~/src/personal/ReconstructAnything && uv run pytest tests/mcp -q`.
2. Register for this project only:
   `claude mcp add --scope local reconstruct-anything -- uv run --directory
   ~/src/personal/ReconstructAnything reconstruct-anything serve --jobs-root
   /tmp/ra-live-check/jobs` (one line), then `claude mcp list` shows it connected.
3. Start `claude` in an empty directory and ask: create a job over the photo folder with
   `max_gpu_hours` 0, then propose an S1 experiment. `propose_experiment` notes that starting it
   needs an approval.
4. Ask the agent to start it: `start_experiment` is refused with `[budget]`; the agent calls
   `request_approval`. Check a dialog appears with the experiment, its estimate and "exceeds the
   job's gpu_hours limit", with an Approve tick box and a Comment field.
5. Press decline (Esc or the decline button). Check the tool returns `declined`, state
   `withdrawn`, and that `start_experiment` is refused; the ledger
   (`jobs://<job>/ledger`) ends with `approval.recorded`, actor `user`,
   `decision: declined`.
6. Propose it again, request approval, and this time dismiss the dialog without answering (or
   cancel it): it must also be recorded as declined and block the start.
7. Propose again and approve (tick Approve, accept): `start_experiment` must then queue it
   (`approval: 0`). This launches a real S1 run, so do it only while no other run is in
   progress, and cancel it straight away with `cancel_experiment`.
8. Ask the agent to call `record_relayed_approval`: it must be refused ("supports elicitation").
9. Optional: repeat step 4 from a background subagent to see whether the dialog reaches the
   user there (undocumented; a cancel must still block the run).
10. Afterwards: `claude mcp remove reconstruct-anything` and `rm -r /tmp/ra-live-check`.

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
