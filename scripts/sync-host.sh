#!/usr/bin/env bash
# Push the current branch (committed state only) to an engine host, check it out there, and
# `uv sync`. Usage: sync-host.sh <git remote>; the ssh host comes from the remote's URL
# (`diegbro` is diegbro_wifi:src/personal/ReconstructAnything).
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: $(basename "$0") <git remote>" >&2
    exit 2
fi
REMOTE=$1
HOST=$(git remote get-url "$REMOTE" | cut -d: -f1)
REMOTE_DIR='~/src/personal/ReconstructAnything'

branch=$(git branch --show-current)
if [[ -z "$branch" ]]; then
    echo "sync-host: detached HEAD; check out a branch first" >&2
    exit 1
fi

# updateInstead only protects the checked-out branch; this covers the case where the host has a
# different branch checked out and we are about to switch it.
ssh "$HOST" "cd $REMOTE_DIR && test -z \"\$(git status --porcelain)\"" || {
    echo "sync-host: $REMOTE working copy has uncommitted changes; refusing to touch it" >&2
    exit 1
}

# An unborn HEAD on the host cannot receive a push to the current branch under updateInstead, so
# push first (the branch lands as a plain ref), then point HEAD at it.
git push "$REMOTE" "$branch"

ssh "$HOST" bash -s -- "$branch" <<'REMOTE_SCRIPT'
set -euo pipefail
branch=$1
# A non-interactive ssh shell may not have uv's default install folder on PATH.
export PATH="$HOME/.local/bin:$PATH"
cd ~/src/personal/ReconstructAnything
if git rev-parse --verify -q HEAD >/dev/null; then
    git checkout -q "$branch"
else
    git symbolic-ref HEAD "refs/heads/$branch"
    git reset -q --hard
fi
uv sync
REMOTE_SCRIPT
