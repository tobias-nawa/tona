<!-- One topic per PR. Fill in the core sections below on every PR.
     For docs, app, UI, or tooling PRs (`Change type: none`), delete everything below the divider or leave `n/a`.
     The title of this pull request is the commit on main and sets the version: `type(scope): subject (#n)`, types
     feat fix perf docs test refactor build ci chore revert, `!` or a `BREAKING CHANGE:` paragraph below for a breaking
     change (CONTRIBUTING.md, tools/gates/pr_title.py). -->

Closes #

<!-- feat, fix, perf and breaking changes: the number of the issue in the title. A feat or perf needs the label
     `accepted` on it (CONTRIBUTING.md). docs, test, ci, build, chore, refactor, revert: delete this line. -->

## What and why

<!-- What changes, and why this way. One topic per pull request; commit subjects end with `(#n)`. -->

Change type: <!-- exactly one word: bugfix | technique | backend | refactor | none (none only without engine code; refactor needs the bit-identical proof in the text; CI checks it) -->

## Checks

<!-- The `maintainer-verify` status stays pending until a maintainer reviews the pull request (and runs GPU checks when engine code changes). -->

- [ ] `just lint` is green (gates: file/function size, format, lint, scripts, secrets)
- [ ] `just test` (and `just test-gpu` when applicable; say which checks only the maintainer can run: `python3 tools/select_checks.py`)
- [ ] a bug fix has a test that fails without it; no test, gate, or golden reference was weakened
- [ ] affected docs (`README.md`, `docs/install.md`, user/backend docs, and screenshots) are updated
- [ ] no new dependency, or it has an accepted issue, a pin, and a row in docs/contribute/licenses.md

```text
<last lines of `just lint` and `just test`>
```

## AI use

<!-- Exactly one line `AI use:` below. Write `AI use: none`, or `AI use: <agent and model, what it did>`. With tools,
     include one line `Assisted-by: <agent>:<model>` per agent (example:
     `Assisted-by: Claude Code:claude-sonnet-5-5`); the squash merge keeps this text, not the commits' trailers.
     With `none`, no `Assisted-by:` line. Provenance, not a judgement. -->

AI use:

By opening this pull request I take responsibility for this change (verified by the required checks, tests, and
measurements), confirm that I may contribute it under the MIT license of this repository, and confirm that it
reproduces no third-party code that I cannot license that way (GitHub Terms of Service, section D.6: inbound = outbound;
[CONTRIBUTING.md](../CONTRIBUTING.md#rights-and-dependencies)).

---

<!-- Engine and performance sections below: required for engine, backend, model, or speed changes.
     Omit everything below (or leave `n/a`) for docs, app, UI, or tooling PRs with `Change type: none`. -->

## Prior art

<!-- Required for engine code, written by the skill `research-before-building` (tools/agent_files/). One bullet per
     paper, PR or issue: link, status (read, open, merged, closed, rejected), what you adopt and why not the rest.
     Or `nothing found`. Then one line:
     Search: tools/papers/scan.py topics v<N>; topics: <ids>; terms: <words>; window: <from>..<to> (<n> months)
     Windows: bugfix 3 months, technique and backend 12. A backend also names docs/backends/<name>.md.
     Change type none: omit or write n/a. Proposed rows for research/papers.md go below the bullets. -->

## Platform

- Backend: <!-- e.g. hip-gfx1200, cuda, metal, or engine/core/<name> -->
- [ ] hardware class and concept file checked (docs/hardware/)

## Test conditions

<!-- Required for measurements. Paste the output of `python3 tools/hw_report.py` (add `--model FILE` for the model)
     from the machine that measured, unedited, plus the result of `python3 tools/quiet_check.py` before and after the
     run. The same block opens every measurement file. Without it the numbers cannot be compared. -->

```text
<output of tools/hw_report.py and tools/quiet_check.py>
```

## Correctness

<!-- Refactor: identical tokens with TONA_DETERMINISTIC=1 (command and result).
     Tokens changed on purpose: re-record every affected golden reference in this PR and say so in the measurement file.
     Numerical change: quality check from docs/backends/README.md (−log p interval, KL, top-1). -->

## Models

<!-- One row per model you implemented or measured: at least one, more are welcome. Id as in data/modeldb/models/.
     List every model you did not measure under `Not measured:`; others can pick them up in the issue. Omit or write
     `n/a` for `Change type: none`. -->

| Model id | Quantization / file | Measured (golden/quality, decode, prefill) |
|---|---|---|
| | | |

Not measured: <!-- ids, or none; others can pick them up in the issue -->

Model work: n/a <!-- Model work only (a new model or a platform of one): replace `n/a` by `#<tracking issue>` and add the
     lines `Closes points: <standard>/<platform>, ...` (ids from docs/contribute/model-status.md) and
     `Open points: <standard>/<platform> (who can take it)`. State of the points: data/modeldb/status/<model id>/,
     steps: docs/contribute/add-a-model.md. A model also brings its cache formats: its row in `ModelFormats`, the start
     format per platform, each one measured. -->

## Measurements

<!-- Before and after, several runs, spread. Name every rate (decode / prefill). Add a row file
     research/measurements/<date>-<topic>.row.md (`date`, `question`, `setup`, `result`, `file`), run `just benchmarks`
     to update BENCHMARKS.md, and add a measurement file under research/measurements/ that opens with the plan written
     before the run: scope, size with the arithmetic behind it, expectation with tolerance, active tooling (AGENTS.md
     rule 2). A dropped gain needs its drop record (docs/contribute/measurement.md). -->

| Setup | Before | After | Runs |
|---|---|---|---|
| | | | |

## Profiles affected

- [ ] Backend code only: profiles named above, nothing shared changed
- [ ] Shared code changed: measured before/after on: <profile>, counter-candidate: <profile> (bench-set, same tokens, speed within spread; `tools/select_checks.py` names the profiles)
