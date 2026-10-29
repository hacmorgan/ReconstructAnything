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
