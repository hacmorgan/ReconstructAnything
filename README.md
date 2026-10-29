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
changes a job takes a `reason`, recorded in the job's ledger. Tool groups so far: Job
(`create_job`, `list_jobs`, `open_job`, `get_job_status`), Capture (`inspect_capture`,
`sample_images`, `record_scene_assessment`, `create_selection`, `create_mask_set`), Engine
(`search_catalogue`, `list_recipes`, `describe_recipe`, `propose_experiment`) and Storage
(`disk_usage`, `prune`, `pin_experiment`, `unpin_experiment`). Read-only resources:
`recipes://library`, `recipes://{recipe_id}`, `jobs://{job_id}/ledger`, `jobs://{job_id}/report`.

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
