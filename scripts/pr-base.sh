#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The base of a pull request for `git diff BASE...HEAD` and `BASE..PR_HEAD` in CI: prints one commit, or nothing when
# EVENT is not pull_request (a push has no base).
# usage: scripts/pr-base.sh EVENT BASE_REF
# Not `github.event.pull_request.base.sha`: that SHA is the base tip when the pull request was opened or retargeted
# and goes stale once the base branch moves on and the branch merges it; `git diff` against it then lists the commits
# of the base branch as changes of the pull request (#293). The default checkout of a pull request is the test merge
# commit of GitHub, whose first parent is the base tip it merged against. Without a merge commit (a checkout of the
# head) the merge base with origin/BASE_REF is the same commit for a branch that is up to date with the base.
set -euo pipefail

[[ $# -eq 2 ]] || { echo "usage: $0 EVENT BASE_REF" >&2; exit 2; }
event=$1
base_ref=$2

[[ "$event" == pull_request ]] || exit 0

if git rev-parse --quiet --verify 'HEAD^2^{commit}' >/dev/null; then
    git rev-parse 'HEAD^1'
    exit 0
fi
if [[ -n "$base_ref" ]] && git rev-parse --quiet --verify "refs/remotes/origin/$base_ref^{commit}" >/dev/null; then
    git merge-base "refs/remotes/origin/$base_ref" HEAD
    exit 0
fi
echo "pr-base: HEAD is no merge commit and origin/$base_ref is not fetched" >&2
exit 1
