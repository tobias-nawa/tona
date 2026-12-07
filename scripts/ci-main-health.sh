#!/usr/bin/env bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# The state of main after a push run: `red` opens one issue per workflow, labelled main-red (or comments on the open
# one), `green` closes it. The last job of tests.yml and check.yml calls it on a push to main, so a break after a merge
# is seen at once (docs/contribute/testing.md#ci-tiers).
# usage: scripts/ci-main-health.sh red|green    environment: GH_TOKEN, REPO, WORKFLOW, SHA, RUN_URL
set -euo pipefail

[[ $# -eq 1 && ($1 == red || $1 == green) ]] || { echo "usage: $0 red|green" >&2; exit 2; }
: "${REPO:?}" "${WORKFLOW:?}" "${SHA:?}" "${RUN_URL:?}"

title="main is red: $WORKFLOW"
open=$(gh issue list --repo "$REPO" --label main-red --state open --json number,title \
    --jq ".[] | select(.title == \"$title\") | .number" | head -n 1)

if [[ $1 == red ]]; then
    body="The push run of \`$WORKFLOW\` failed on main at $SHA: $RUN_URL

Fix or revert before anything else merges (docs/contribute/testing.md#ci-tiers)."
    if [[ -n $open ]]; then
        gh issue comment "$open" --repo "$REPO" --body "$body"
    else
        gh label create main-red --repo "$REPO" --color B60205 --description "A push run on main failed" --force
        gh issue create --repo "$REPO" --title "$title" --label main-red --body "$body"
    fi
elif [[ -n $open ]]; then
    gh issue close "$open" --repo "$REPO" --comment "The push run of \`$WORKFLOW\` passed on main at $SHA: $RUN_URL"
fi
