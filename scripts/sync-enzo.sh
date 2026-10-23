#!/usr/bin/env bash
# Push the current branch (committed state only) to enzo, check it out there, and `uv sync`.
set -euo pipefail

REMOTE=enzo
REMOTE_DIR='~/src/personal/ReconstructAnything'

branch=$(git branch --show-current)
if [[ -z "$branch" ]]; then
    echo "sync-enzo: detached HEAD; check out a branch first" >&2
    exit 1
fi

# updateInstead only protects the checked-out branch; this covers the case where enzo has a
# different branch checked out and we are about to switch it.
ssh "$REMOTE" "cd $REMOTE_DIR && test -z \"\$(git status --porcelain)\"" || {
    echo "sync-enzo: enzo working copy has uncommitted changes; refusing to touch it" >&2
    exit 1
}

# An unborn enzo HEAD cannot receive a push to the current branch under updateInstead, so push
# first (the branch lands as a plain ref), then point HEAD at it.
git push "$REMOTE" "$branch"

ssh "$REMOTE" bash -s -- "$branch" <<'REMOTE_SCRIPT'
set -euo pipefail
branch=$1
cd ~/src/personal/ReconstructAnything
if git rev-parse --verify -q HEAD >/dev/null; then
    git checkout -q "$branch"
else
    git symbolic-ref HEAD "refs/heads/$branch"
    git reset -q --hard
fi
uv sync
REMOTE_SCRIPT
