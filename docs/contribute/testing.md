# Tests and coverage

Golden checks, kernels and speed proofs: [verification.md](verification.md).

## Where tests run

| Test | Needs | CI | Locally |
|---|---|---|---|
| C++ unit tests (ctest label `unit`) | a compiler | `engine-cpu-tests`, `ubuntu-no-gpu`, `engine-macos`, `engine-windows`, `engine-windows-cuda`, `engine-openssl4` | `just test` |
| mini-model token check (`tona-ref`, `cpu` backend) | a compiler | `mini-tokens`, `e2e-cpu` | `just test` |
| C++ unit tests with ASan and UBSan | nothing | `engine-sanitizers` | `just sanitize` |
| Python tests of gates and tools (`tools/tests`) | pinned tools | `coverage`, `coverage-py` | `just test` |
| installer tests (`installer/tests`) | nothing | `installer` in `check.yml` | `just test` |
| `tona-app` Go and browser UI tests | pinned Go / Chromium | `ui-app`, `app-windows` (Go only) | `just test`, `just test-ui` |
| Cross-platform contract golden vectors (`data/contracts/`) | Go, Python, Swift, Gradle | `ui-app`, `coverage-py`, `mobile.yml` | `just test`, `just test-mobile-ios`, `just test-mobile-android` |
| tests with the model (`model_shapes`, `cpu_experts`, `chat_vs_jinja`, `chat_tokens`, tokenizer and dequantization against llama.cpp) | model, partly llama.cpp | no | `just test-gpu` |
| golden checks, `expert_bitexact`, speed | GPU and model | no: the maintainer sets `maintainer-verify` | [verification.md](verification.md) |

Unit tests need no model, GPU or network and write only into a temporary directory. CI (`tests.yml`) runs them in a
pinned `fedora:44` container (GCC 16) with `-DTONA_MARCH=x86-64-v3`; the default is `znver5`. Other CMake options:
`TONA_SANITIZE`, `TONA_COVERAGE` (gcov at `-O0`). `just test` and `just sanitize` build in `work/build/cpu` and
`work/build/sanitize` with the CI flags (packages: `openssl-devel`, for sanitizers `libasan`, `libubsan`).

`TONA_DIAG=1` in the shell makes `toolchain/env.sh` write an allocation trace per GPU process and a GPU dump on a fault
into `work/diag` (no measurable cost; up to ~45 GB per fault; newest dump kept, traces 7 days). See
[environment.md](../use/environment.md).

## CI tiers

| Change | Pull request runs | After the merge (push to `main`) |
|---|---|---|
| shared engine code (`core/`, `models/`, `server/`, ...) | Linux: `engine-cpu-tests`, `ubuntu-no-gpu`, `lint-tidy`, `mini-tokens`, `coverage`, `clang-tidy` on the changed files; `engine-windows-hip` (Windows HIP build, one architecture) | every job, `clang-tidy` on all files |
| a Windows source (`*win32*`, `*windows*`) or a CMake file | the above plus `engine-windows`, `engine-windows-cuda`, `engine-windows-hip` | every job |
| Windows release packaging, `release/`, `toolchain/` (`win_release`) | `release-build-windows` (plus Linux, app, or Windows jobs for shared files) | every job |
| a macOS source (`*macos*`, `*.mm`) or a CMake file | the above plus `engine-macos` | every job |
| `installer/`, `engine/update/` | Linux jobs, `engine-windows`, `engine-openssl4` (update parsers: also sanitizers, fuzz) | every job |
| a backend (`backends/cuda`, `hip`, `metal`) | its build: `engine-windows-cuda`, `engine-windows-hip`, `engine-macos` | every job |
| `app/` | `ui-app` (Go unit/race/cross-compile and browser tests), `app-windows` (Go unit tests), `coverage-py`, `mini-tokens`, `e2e-cpu` | every job |
| engine-invoked gates (`tidy.py`, `coverage_gate.py`, `coverage-floor.json`, `openmp.py`) | Linux tier: `engine-cpu-tests`, `clang-tidy`, `ubuntu-no-gpu`, `lint-tidy`, `coverage`, `mini-tokens`, `e2e-cpu`, `fullstack-e2e` | every job |
| `tools/`, `bench/`, `scripts/*.py`, `.pre-commit-config.yaml`, non-engine workflows | `check.yml` gates, `coverage-py`, `mini-tokens`, `e2e-cpu` | every job |
| `mobile/` | `mobile.yml` (`android-tests`, `ios-tests`), `check.yml` gates (skips `tests.yml` C++ jobs) | every job |
| engine CI workflows (`tests.yml`, `fuzz.yml`, `release.yml`), CodeQL config, CI helpers (`ci`) | every job | every job |

Per area and job: the table at the top of `.github/workflows/tests.yml`. Locally, `tools/select_checks.py` classifies `mobile/` and `data/contracts/` changes as fast-tier `C1` (gates and Python/app/mobile contract tests, without engine golden runs). `fuzz.yml` (also for shared code) and CodeQL keep their own triggers.

- **Red main first.** A failed push run on `main` opens an issue labeled `main-red` (`scripts/ci-main-health.sh`, one
  per workflow; the next passing run closes it). It is fixed or reverted before anything else merges; the fix goes in
  as its own pull request.
- **Decision: more than two red push runs on `main` in a week moves the heavy jobs into a merge queue**, because then
  testing after the merge costs more than it saves (#263).
- **The full matrix for a branch:** `gh workflow run tests.yml --ref <branch>` (every job, on the branch head), before
  marking a risky change ready, e.g. one that touches `#ifdef _WIN32` code in a shared file.
- **Less load per pull request:** run `just ready` before the first push; push fixes as one batch, every push starts a
  new run; bring `main` into a branch only on a conflict or for a fix the branch needs (the ruleset does not require an
  up-to-date branch).

## Writing a test

- Add the file to `<module>/tests/`, register `tona_unit_test(<name> SOURCES ... LIBS ...)` in `<module>/module.cmake`.
  `tests/test_support.h` has `EXPECT`, `TempDir` and a GGUF writer.
- Test behavior, not implementation.
- Show every new test red once: undo the change in a copy of the file, run the test, see it fail, restore the file.
- A value read once per process (`static`) needs one process per setting (see `request_options`, `env_budget`).
- Every ctest test without the `gpu` label runs with its own `HOME`, `XDG_*`, `USERPROFILE` and `APPDATA` under
  `<build>/test-home/<test>` (`engine/cmake/test_home.cmake`), so it never reads or writes your own `~/.config/tona`. A
  test that builds a release `Env` still points `HOME` at its `TempDir` with `ScopedHome`, so it also holds when run
  outside ctest.
- Skipped on some machines: exit 77 and `SKIP_RETURN_CODE 77` (see `uring`).
- A bug you find: write the test, mark it `DISABLED` (ctest) or `xfail` (pytest), report it.
- tona-app UI without a browser: `app/internal/server/flows_test.go` serves the real UI files with the real handler and a fake engine (`just test`). It checks that every file the page names is served, every element the scripts look up is in the page, every route the scripts call exists, and runs the flows sign in/out, chat to delete with search, and the engine banner from down to an answer. A new view or route that a script uses is covered by the first three tests as it is; a new flow gets a test there.
- Python: `tools/tests/test_*.py`; scripts with a hyphen are imported with `load_script` (conftest.py).

## Install test in a clean container: `scripts/test-install-container.sh`

Tests `just install` like a new user: a throw-away rootless podman container (Ubuntu 26.04 LTS, pinned by digest) with an
empty home. The binaries are built outside (a CPU build with a test key in `work/container/build/engine`) and mounted
read-only. Steps, each PASS or FAIL: install with `scripts/install-local.sh`, `ldd` finds no missing library,
`tona setup --dry-run --json` and `--print` give the same hardware and recommendation as the host (sandbox `HOME`), `tona
setup --yes` installs a signed local release and the mini model without internet, the server answers one chat request.
The container is removed at the end. The first run builds the engine (about 8 minutes at `-j 2`); later runs take about
20 seconds.

```sh
scripts/test-install-container.sh --cpu                          # default: backend cpu, no GPU device
scripts/test-install-container.sh --gpu --yes-gpu [--vendor nvidia]  # uses the GPU; builds the GPU engine first
```

Ubuntu 26.04 ships a libstdc++ older than GCC 16 of the build machine (`GLIBCXX_3.4.36` missing), so the script copies
the build machine's `libstdc++.so.6` into the container (`LD_LIBRARY_PATH`); `TONA_CONTAINER_HOST_STDCXX=0` shows the
failure. Ubuntu 24.04 cannot run these binaries at all (glibc 2.43). NVIDIA (`--device nvidia.com/gpu=all`, CDI) and the
ROCm runtime in the container are not tested.

## UI tests

The wizard of `tona setup` is tested by keys, as a person uses it. Both run in CI on Linux, macOS and Windows (the
installer job, `ctest --test-dir build/installer`).

| Test | What it drives | Where |
|---|---|---|
| `tui_flows` | the `Wizard` in the process: a key list per flow, the screen as text after each key (model list, tasks, settings, help, confirm and Finish, cancel, failed download, not enough space, no GPU, Windows and Mac machines); no download, steps are stubbed | `installer/tests/test_tui_flows.cpp`, harness `tui_driver.h` |
| `tui_pty` | the same wizard in a real pseudo-terminal: raw key bytes and escape sequences, the event loop, the exit code (Linux and macOS; standard library only) | `installer/tests/test_tui_pty.py`, program `tui_main.cpp` |

Keys in `Session::keys("down space enter text:abc esc")` are those of `scripts/screenshot-tui.py`. A new page or state
gets a flow in `test_tui_flows.cpp`: invented hardware (`amd_pc`, `mac_pc`, `nvidia_pc`), keys, `SEE(session, "text")`.
A failed `SEE` prints the whole screen. The install root and HOME are in a temporary folder.

### Screen walker of `tona`

`screen_walk` (`engine/client/tests/test_screen_walk.cpp`, screens in `tests/walk/`) renders every page, dialog and server
state of `tona` after the install: 107 screens, each at 80x24, 120x40 and 200x60, with color and with `NO_COLOR`. The
server states come from a fake HTTP server read by the real poller (down, slow, 500, bad JSON, JSON that is not an object,
too big) and the real updater (release page answers 404). The checks are in `engine/testing/screen_check.h`, shared with
the setup walker: width, cuts without a mark, avoidable ellipsis, empty screen, internal ids, N/M scores, limits of 0,
self-pointing hints, error screens (what failed plus a next action), color-free text. Every key of the footer must act on
the screen, and every key that acts must be in the footer, on the help page or inline (`[v]`). A new tab, dialog, question,
use-policy state, server state or update state without a screen fails the test (`walk_coverage.cpp`).

Each screen at 120x40 is a text file under `engine/client/tests/screens/<group>/`. A difference shows as a line diff;
`TONA_UPDATE_SCREENS=1 ctest -R screen_walk` rewrites the files (review them in the diff). `TONA_WALK_DUMP=<screen>`
prints one screen at all sizes, for example `TONA_WALK_DUMP=models/list build/cpu/test_screen_walk engine/client/tests/data
engine/client/tests/screens`. A new screen is a line in `tests/walk/walk_screens_*.cpp`.

## Browser tests of tona-app

`just test-ui` runs the real tona-app (server and embedded UI) in a headless Chromium against a fake engine, at 1280 and
400 px: sign-in, chats (list, open, ask and answer, rename, delete), notes, search (Ctrl+K), settings, the engine banner
from down to an answer, no sideways scroll, and both light and dark themes. Each view is also
compared with a committed screenshot in `app/uitest/baselines/`. CI runs it as the job `ui-app`.

| Part | Where |
|---|---|
| fixture: the real server with seeded chats and notes, a fake engine switched over a second port, a fake `tona` that starts it | `app/cmd/uifixture/` |
| tests and screenshot comparison (in the browser, canvas: a pixel counts when a channel differs by more than 24, a picture passes at 0.1% differing pixels) | `app/uitest/views.py`, `harness.py`, `run.py` |
| packages: playwright 1.65.2 and greenlet, hash-pinned (`pip --require-hashes`) | `app/uitest/requirements.txt` |
| browser: Chrome for Testing headless shell 159.0.8154.6, one file with its SHA-256 | `app/uitest/browser.lock.toml`, `setup_browser.py` (into `work/browsers`) |

### Screenshots for a pull request: `just app-shots`

Every change to the UI of tona-app attaches these pictures. One command starts the same fixture and takes every view
at 1280 and 400 px into `work/app-shots/<view>-<desktop|phone>.png`. It works on any Linux without a GPU and does not
compare anything: the pictures are for your eyes and the pull request. The views are those of `views.py` plus the ones
of `shots_views.py` (Sources, canvas, engine loading, note editor, page history, new page, chat about the notes). A
new view goes into one of the two files.

```sh
just app-shots                     # work/app-shots/
DRAFT=<folder> just app-shots      # also <view>-<size>-compare.png: ours left, the design draft's picture right
```

`DRAFT` is a folder with the draft's pictures named like ours (`chat-open-phone.png`); a view without one is listed and
skipped. Look at the pictures, fix every deviation from the draft (colors and type are in `app/web/app.css`) or name
it in the pull request, and list the files there.

- The baselines belong to the CI image (`app/uitest/baselines/PLATFORM`, now ubuntu-24.04): text is drawn a little
  differently on every distribution. On another system `just test-ui` runs the content checks, says so, and takes no
  pictures; `--update` is refused there.
- A deliberate UI change changes pictures: let CI run, download the pictures of the failure (`gh run download -n ui-failures
  <run id>`), look at every file, rename `<name>.actual.png` to `baselines/<name>.png` and commit them with the change.
  A failed comparison writes the picture and a red diff to `work/ui-failures/` (CI uploads both).
- A new Chromium pin (playwright update) makes new baselines the same way.
- The page's CSP forbids script evaluation: wait with `wait_until` (Python polling), not `wait_for_function`.
- Linux only so far.

## Tool-calling eval of tona-app

`just test-app-tools` starts `tona-server` with `TONA_DETERMINISTIC=1` and `--ctx 65536` (the smallest context step the setup offers; `TONA_APP_TOOLS_CTX` overrides it) on a free port, runs `bench/agent/app_tools_eval.py` across the default models in `bench/agent/app_tools_baseline.json` (`inkling-2-mini` and `qwen4-35b-a3b`; pass `--all` to include `ornith-1.5-35b-a3b`), and fails if the server's `/health` `n_ctx` is below the requested context (the server also logs `context: N of M requested fit in VRAM`), if the agent-sized case (`schedule_reminder_tomorrow_de_agent_sized`: a 13.6k-token request of the chat system prompt, a tool reference, and the full tool list; the run fails below 8000 prompt tokens) does not reach the server at that size, or if any model drops below its recorded pass floor, language-retention cap, or raw tool-leak cap. A model that needs a drafter to start names its catalog entry (`catalog`) and the drafter kind (`drafter`: `mtp` or `dflash`) in the baseline; `bench/agent/app_tools_launch.py` reads the drafter file from `toolchain/models.toml` and passes it to `tona-server` (`qwen4-35b-a3b` loads its drafter with `--mtp`). `tools/select_checks.py` flags this run when a pull request modifies non-test Go files under `app/internal/agent/`, non-test chat templates or parsers under `engine/models/*/chat/` (and `engine/models/chat/`), or `bench/agent/app_tools_eval.py`, `bench/agent/app_tools_launch.py` and `bench/agent/app_tools_baseline.json`. Unrelated UI, docs, and engine pull requests skip it. The chat prompt and both chat tool sets (full workspace, empty workspace) come from `bench/agent/app_tools_chat.json`, which a Go test of `app/internal/agent` keeps equal to what the chat sends; after a tool or prompt change run `TONA_UPDATE_EVAL_TOOLS=1 scripts/go.sh -C app test ./internal/agent -run EvalTools`.

## Page-reading eval: `bench/ocr/run.py`

Reads the 40 pages of the comparison of 2026-12-20 (`research/measurements/2026-12-20-ocr-model-comparison.md`) through
`POST /v1/ocr` and scores the answers with the scorer of that run: character error per page, per category and overall,
plus the agreement of the block types with the reference blocks. It records answers and scores, no timings.

```sh
bench/ocr/run.py --mock                                   # CI: replays the recorded answers, no model and no server
bench/ocr/run.py work/models/mineru-2.5-pro               # starts tona-server on a free port with the files in that folder
bench/ocr/run.py work/models/mineru-2.5-pro --text-file work/models/mineru-2.5-pro/F16.gguf   # same command for another quantization
bench/ocr/run.py --url http://127.0.0.1:PORT              # a server that already runs
python3 -m unittest discover -s bench/ocr                 # tests of the harness (stub of the route, no model)
```

`just test-ocr <args>` runs `bench/ocr/run.py`, and `just test` runs the harness tests. The page images are not in the repository: `bench/ocr/make_pages.py --chromium PATH` renders them into `work/ocr-eval/pages` (the default of `--pages`), and each image is checked against the hash in `bench/quality/ocr/pages.json`. Results land in `work/ocr-eval/<label>/`
(`answers/`, `report.md`, `report.json`). Details: `bench/ocr/README.md`.

## Coverage

```sh
just coverage                  # build, unit tests, pytest, reports and floor check
just coverage origin/main      # also the changed lines against that base, as in a pull request
```

`tools/gates/coverage_gate.py` (CI too). Reports in `work/build/coverage/` (`cpp.xml`, `python.xml`, HTML). C++: line
coverage of `engine/` host code from the `unit` tests, without the tests (`<module>/tests/`, `engine/testing/`), `engine/third_party/`, `engine/backends/hip/`
and server code that needs ROCm. Python: `tools/` and `scripts/`.

| Gate | Rule |
|---|---|
| changed lines | at least 80% of new and changed lines covered (diff-cover against the PR base) |
| total (ratchet) | C++ and Python line coverage not below `tools/gates/coverage-floor.json` |
| floor | a PR must not lower a value in `coverage-floor.json` |

At 1.5 points or more above the floor the job prints the value to commit: the CI summary value cut to one decimal minus
0.5. Never lower the floor; add the test or change less code.

## Speed comparison: `scripts/ab.py`

Use it for every speed claim (AGENTS.md rule 2). It stops when the result is statistically clear (method: header of
`scripts/ab_stats.py`).

```sh
source toolchain/env.sh
scripts/ab.py --a merged --b w88 --b-env TONA_DIAG=1 --workload short,long,set \
    --expect 'decode:-0.5..+0.5%' --expect 'prefill:-0.5..+0.5%' --expect-source 'A/A of 2026-11-02-ab-tool.md'
```

| Option | Meaning |
|---|---|
| `--a`, `--b` | builds (`work/build/<name>` or a directory) |
| `--env`, `--a-env`, `--b-env` | variables per arm; your shell's `TONA_*` are not passed on |
| `--workload` | names from [measurement.md](measurement.md#workloads) |
| `--expect`, `--expect-source` | mandatory for every metric: the plan (saved as `<out>-plan.md`) and the check "within / OUTSIDE the expectation: finding" |
| `--why-size` | mandatory: why these lengths answer the question |
| `--min-rounds` / `--max-rounds` | 2 / 6; order alternates AB, BA; no round is dropped |
| `--margin` | 0.5% band for "equal" |
| `--alpha` | 0.05 error budget over the planned looks |
| `--primary decode` | only the named metrics decide the stop |
| `--no-warmup`, `--round-warmup auto\|on\|off` | the discarded start before round 1 / before each measured start (on by default on macOS) |
| `--no-noise`, `--noise FILE` | ignore / replace `bench/noise.toml` |
| `--no-expert-profile`, `--a-env TONA_EXPERT_PROFILE=none` | drop the shipped profile (`toolchain/profiles/<model id>.bin`) in both arms / one ([architecture/expert-tiers.md](../architecture/expert-tiers.md)) |
| `--port` | default 8097, never 8662 |
| `--load-log auto\|on` | per server start: CPU/GPU time of ours and the system's, page-ins, swap, backup (sums only; `scripts/ab_load.py`, Linux `scripts/ab_load_linux.py` ~33 ms of a core per sample; Linux `auto` stays off until an A/A shows no disturbance) |
| `--no-lock`, `TONA_GPU_LOCK_HELD=1` | when an outer script holds the lock |

- Every round starts a fresh `tona-server` per arm in `systemd-run --user --scope` with `MemoryMax` (RAM minus 6 GiB)
  and no swap, stopped by PID. macOS: no systemd, a guard thread ends the PID past the limit (`scripts/ab_rss.py`).
- `TONA_SPEC_OFF=1` in one arm gives the non-speculative baseline.
- `TONA_DETERMINISTIC=1` caps drafts at 3 (`engine/server/generator_env.h`): use it only to compare output SHAs, never
  for decode speed or drafting; say which mode ran. Pool tokens per pass (tokens / passes).
- Workloads with the same `--ctx` and environment share a server start (short, mid, long). `server` takes
  `--targets TOKENS[:DECODE],...`; `bench-set` runs the set at `--ctx`; `huge` takes hours per round.
- Corpus: `scripts/make_corpus.py` from one fixed commit; with deterministic mode the SHAs of the 30K and 130K requests
  are compared with `bench/sha.toml`.
- Expert cache hits and misses per request come from `GET /status` (`totals.expert_hits`, `totals.expert_misses`).
- Output: Markdown and JSON next to `--out` (default `work/ab/`).

| Decision | Meaning |
|---|---|
| B faster / B slower | the interval of `mean(d)` excludes 0 (`d = 100 * (B / A - 1)` per round); inside the margin it is marked "real, but inside the margin" and a loss is never a draw |
| equal | `mean(d)` proven inside +-margin (TOST) |
| open | neither; at the round limit: undecided |

`bench/noise.toml` holds the known round-to-round noise per workload and metric; with at least five earlier runs one
round can decide, but only if it lies inside the plan's expected range. A round more than four table standard
deviations from the median and outside the range is marked "outlier" and cannot decide. After a run `ab.py` writes
`<out>-noise.toml` and asks whether to update `bench/noise.toml` (update after A/A runs, never with a changed workload).

### The queue and the desktop guard

- `scripts/gpu_queue.py --kind <exclusive|gpu|cpu> --label <x> -- COMMAND` runs COMMAND under the lock in arrival order
  (`--status` shows the line). `exclusive` (default; speed, `ab.py`) holds the machine, `gpu` (quality, goldens) only
  the GPU, `cpu` (builds, CPU runs) only the CPU; `gpu` and `cpu` run side by side, a `cpu` job must not start GPU work.
  `golden.sh`, `golden-server.sh`, `gpu-status.sh` and `ab.py` use it (lock `TONA_GPU_LOCK`, default `work/gpu.lock`).
  Never a bare `flock`.
- Desktop guard (`scripts/desktop_guard.py`): a `gpu` or `exclusive` job waits until every connected monitor is off
  (DPMS in `/sys/class/drm`; no monitor or a locked screen counts as away) and is stopped within a second when one comes
  on (exit 75; `ab.py` shuts its servers down). `TONA_DESKTOP_GUARD=off` only with the owner's explicit consent.

## Determinism of the prefill plans: `scripts/bolt-determinism.sh`

With `TONA_DETERMINISTIC=1` one prompt must give the same logits and tokens in every prefill plan and repeat. The script
runs `tona-hip-bench` (Bolt, or Ornith with `BOLT_MODEL`, `BOLT_IDS`, `BOLT_PROFILE`) through the plans, prints the
hashes and exits 1 on any difference; needs model and GPU (queue). To find where two plans or builds part, run both with
`TONA_PF_HASH=1` and compare the `pfhash` lines.

## Cut invariance of the prefill: `scripts/cut-invariance.sh`

A prompt prefilled in one call and in random pieces must leave byte-equal states, because a prompt-cache hit continues from a state
made with another cut ([prompt cache](../use/prompt-cache.md)). `scripts/cut-invariance.sh MODEL.gguf [build dir]` runs
`tona-check --prefill` with `TONA_DETERMINISTIC=1` and `TONA_CUDA_PREFILL_MIN=1` on the first 8,000 characters of
`scripts/bench-long-code.txt` and exits 1 on any "state DIFFERS". Without `TONA_CUDA_PREFILL_MIN=1` the first piece
(under 64 tokens) takes the decode path and every cut run differs; the script sets it. Needs model and GPU (queue).
Checked: Bolt and Ornith on the RTX 3090 Ti, byte-equal with the defaults.

## The mini model

Reference architecture, random weights (12 layers, 64 experts, full vocabulary, every quant type of the real model), 183
MB, loads in 0.1 s.

```sh
python3 tools/get_model.py mini                   # work/models/mini/mini.gguf and mini-mtp.gguf; also mini-ornith, mini-bolt,
                                                  # mini-qwen4, mini-inkling, mini-ministral, mini-bienenelfe
tona-hip-gen work/models/mini/mini.gguf "Write a function" -n 32 --mega --check 4
GOLDEN_MODEL=mini scripts/golden.sh record        # references in work/golden/mini/
GOLDEN_MODEL=mini scripts/golden.sh compare       # also GOLDEN_PLAN=cpu and GOLDEN_MODE=prefill
GOLDEN_MODEL=mini scripts/golden-server.sh compare   # both APIs, MTP head of the mini model
scripts/extra-slots-check.sh work/build/engine       # extra expert slots in the prefill workspace: same answers with and without
python3 tools/mini_token_check.py compare --build work/build/cpu   # CPU token check on all nine mini models, no GPU (`just test` runs it after the build; the seven models and the two tie models)
just mini-gpu hip                                 # the same models on a GPU backend against the CPU reference (hip, cuda, metal)
```

The mini models are built from the headers in `data/mini-models/` (tokenizer, template, metadata and tensor
directory of the real models, 1.2 to 2.3 MB each, xz, under the models' own licenses: [README](../../data/mini-models/README.md)), so no big model is needed. Building the files takes 4 s per model;
the same seed gives the same bytes.

**Token check.** `just test` builds `tona-ref`, builds the mini models and compares the greedy token ids and the
logits of every step of two prompts (128 tokens each) with `data/mini-models/expected/cpu.json`. It takes about 26 s on
4 threads plus 28 s for a cold build. CI runs it as `mini-tokens`. The result does not depend on the thread count or on
`-march` (tested: 1, 2, 4, 16 threads; `x86-64-v3` and `znver5`).

**The `cpu` backend.** `tools/cpu_backend_check.py` runs `tona-check --backend cpu` on the same mini models: every
step's top-1 equals the reference's, and the same tokens in passes of random width, with partial commits, a save point
and a stash round trip on two slots, give bit-identical rows. `just test` and CI (`mini-tokens`) run it.

**What each mini model covers.** Every offered architecture has one, with the shapes of the real model scaled down so that
a run of 128 tokens reaches the special parts:

| Mini model | Architecture | Covered by the 128-token run |
|---|---|---|
| `mini` (Coder), `mini-qwen4` | `qwen4exp` | gated residuals, DeltaNet and indexer attention, PLE; Qwen4 with its merged tensors (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) and Q4_K experts |
| `mini-ornith` | `qwen35moe` | DeltaNet, gated attention, MoE, embedded MTP layer |
| `mini-bolt` | `nemotron_h_moe` | Mamba-2, latent MoE, attention |
| `mini-inkling` | `inkling2_loop` | 12 layers, a core of two blocks run twice (loop controllers, state per visit), local layers (window 32) and global layers, relative bias without RoPE, depth attention, fused gate and up experts, log scale from position 64 |
| `mini-ministral` | `mistral3` | dense attention, YaRN with the Llama-4 temperature scale from position 64 |
| `mini-bienenelfe` | `kolibri1` | window layers (32) and sparse layers, a pool layer (160 keys, blocks of 4: the switch from token scores to block means lies inside a 176-token run that already selects), a layer that reads the K/V of another, two dense layers, shared expert, norms after every sub-block |

Not covered: the IQ1 and IQ2_XS quant types of the Inkling and Bienenelfe experts (the generator writes the nearest type
it can, `tools/mini_model/tensors.py` `SUBSTITUTE`), vision, the drafters of Inkling (DSpark) and Qwen4 (MTP head), and
every length beyond a few hundred positions.

**The backend check.** `tools/backend_mini_check.py` (`just mini-gpu hip|cuda|metal`) runs `tona-check --backend NAME` with
`TONA_DETERMINISTIC=1` on every mini model. The reference is the CPU oracle in f32, so no file is recorded per backend and
the result does not depend on the KV format of a backend. Verdicts: 0 rows of the widths run not bit-identical; prefill
against decode, where the 95% interval of the mean nll difference (blocks of 64 tokens) lies within 1% of the model's mean
nll (`--no-prefill` where a backend has no prefill kernels; Ministral runs with its FP8 matrices off, the FP8 path is
judged on the real model); and the layer check of the model where one exists (Ministral and Inkling on HIP: each layer of
the oracle runs on the card's own input and an injected 1% error must fail). A model without one prints "no layer check
for X on this backend". The free-running comparison with the oracle (top-1, relative deviation) is printed without a
verdict: on the mini models the rounding of the activations alone moves the logits by 0.04 to 1.1 relative on the CPU, see
`research/measurements/2026-12-23-mini-check-bounds.md`. A model that a backend does not support is reported as "not
supported" and fails only with `--strict`.

**Against an implementation outside this repository.** The tokens in `expected/cpu.json` come from our own CPU run, so
they catch a change but not an error present from the start. `tools/llama_reference.py` (`just llama-reference`, also part
of `just test`, about 9 s) writes a compact F32 variant of each mini model (`make_mini_model.write_compact`: 512 tokens
in the vocabulary, 3 to 4 layers or fewer experts, 11 to 51 MB, written in under a second), runs it on 176 fixed token
ids, teacher-forced, in our CPU oracle (`tona-ref --ids IDS --last 24 --logits-out OUT`) and compares the five largest
logits of the last 24 positions with `expected/llama.json`, recorded once with llama.cpp b12828 on the CPU
(`tools/llama_logits_dump.cpp --kv-f32 --no-flash --mode cpu`, GPUs hidden; build it with `scripts/build-llama-logits-dump.sh`).
The tolerance is `8 * 2^-24 * sqrt(N * K)` of the largest logit (N sequential matrix products, K
the longest dot product), from the FP32 rounding of dot products; it is not widened to pass. Never edit `llama.json` to
make a difference go away: a difference is a finding about our reference or about llama.cpp, to be localized with
`tona-logits-dump --trace` against `llama-logits-dump --trace` and `tools/trace_compare.py` (the Coder and Qwen4 oracles
also trace `ffn_out-L`, `experts-L`, `router_gap-L` and `index_gap-L`; llama.cpp traces `ffn_moe_topk-L` and
`ffn_moe_logits-L`).

Measured on the compact F32 minis, worst relative deviation of the top logits against the tolerance: Coder 5.0e-7
(8.6e-5), Qwen4 4.9e-7 (8.6e-5), Ornith 2.2e-6 (7.0e-5), Bolt 4.0e-7 (8.8e-5), Inkling 1.7e-6 (1.5e-4), Ministral
2.5e-6 (5.2e-5). Causes of earlier, larger differences are fixed in the recipe and stay documented here:

- llama.cpp's fused attention kernel rounds the queries to F16 on the CPU: about 1e-3 of the logits on Ministral, and
  the cause of the flips of near-tied expert choices that showed as large differences on Inkling. `--no-flash` removes
  it; Ministral against the independent double-precision implementation `tools/reference_impls/ministral3.py` (written
  from the YaRN and Llama 4 descriptions, no shared code) is 5e-7 for our CPU reference and 1.1e-6 for llama.cpp without
  the fused kernel, 6e-4 with it.
- Coder and Qwen4 choose the blocks of the indexer from ReLU scores. Blocks with a score of exactly 0 tie, and the two
  engines break the tie differently (ours takes the lower block index; llama.cpp's `top_k` is unordered). Every deviation
  above 1e-2 on the old full-size minis started at a position and layer with an index gap of exactly 0. The comparison
  now keeps the selection on and uses weights without ties: seeds 34 (Coder) and 55 (Qwen4), the best of 100 by the
  smallest margin over all 176 steps and every layer. The smallest margin of the router and of the indexer is at least
  4.3e-4 relative to the largest logit or score, 230 times the F32 rounding of one score (`2^-24 * sqrt(768)`), and
  `tona-ref --margins` prints it on every run; the comparison fails below `MIN_GAP` = 4e-4.

**The tie rule.** Which blocks win when scores are equal is not defined by any publisher: the Qwen4 serving code (vLLM
`qsa_indexer`, FlashInfer top-k) has no tie handling, the Bienenelfe serving code says "ties at the boundary go to the
lowest indices". Tona's rule on every platform is: the lower block index first. HIP (`prefill_topk.hip`, `topk_dev.h`),
CUDA (`k_qsa_topk_blocks`) and Metal (`idx_select`, `idx_top_r`) keep it by reading; only HIP has a kernel test of ties.
The mini models `coder-ties` and `qwen4-ties` pin it end to end: the indexer keys are all zero, so every block scores
exactly 0 and every selection beyond the first 16 blocks (position 68) is a tie. `just test` records their tokens on the
CPU (changing the rule changes them), and `just mini-gpu hip|cuda|metal` runs them like every other mini model against the
f32 CPU oracle. They cover a context start (all blocks selected, no tie decision), the middle, and the end of a 217
position run (about 54 blocks, 16 selected).

**Bienenelfe.** llama.cpp b12828 does not load the mini (dense leading layers and the shared K/V layer), so it is compared
with `tools/reference_impls/kolibri1.py`: a double-precision implementation written from the model card, the GGUF keys
and the publisher's serving code (aleph-alpha-inference at `31f8bd12`), with no shared code. `just test` runs it up to the
first sparse layer over 64 positions (embedding, window layers with q and k RMSNorm and NeoX rotary pairs, sandwich
norms, the two dense layers, the sigmoid router with selection bias, the ungated shared expert; 2.9e-7). `python3
tools/llama_reference.py compare --only kolibri --kolibri-full` (about 80 s) runs all ten layers and the logits over 256
positions: 4.7e-7 for the residual of every layer and for the logits (tolerance 7.0e-5). That covers the sparse layers:
NoPE, K and V in NVFP4, routing queries and keys in NVFP4, the pool of every key up to `candidate_block_size *
candidate_top_k_blocks` keys (16,384 in the model, 160 in the mini) and of the best blocks of NVFP4 block means beyond,
sinks 8, recent 128, the best `index_topk` keys of the pool in between, ties to the lower index, and the layer that reads
the K/V and the pool of an earlier one. Of the stage-one details only the mean before the NVFP4 rounding and the pool
itself change the result in the mini (checked by changing them); the score of the open last block and the rounding of the
routing keys in stage two do not. The scale of the NVFP4 groups (E4M3 of amax / 6) is the public recipe, not a line of the
serving code.

**End to end without a GPU.** `tools/e2e_cpu.py` builds `tona` and `tona-server` with a throw-away signing key
(`-DTONA_E2E_PUBLIC_KEY`) and a catalog that holds the mini Ornith model (`-DTONA_E2E_MODELS`), signs a release with that
key (version `0.0.1-rc.1`, a prerelease), serves it and the model on 127.0.0.1 and runs `tona setup --backend cpu --yes --release`, `tona start`, one chat request, a kill of the server (it must come
back under the same supervisor, 30 s later, and answer; with the supervisor killed the server must end too), `tona stop` (graceful: the log ends with `Stopped:`, nothing
starts again) and `tona uninstall --yes --models`. `--crash-loop` kills the server of a fresh supervisor three times and expects the supervisor
to give up with the reason in `tona status` ([server-restart.md](../architecture/server-restart.md)). CMake refuses both options together with
`TONA_RELEASE`, so no release trusts the key (`tools/tests/test_e2e_guard.py`); the unit tests check that an ordinary
build trusts only the two keys of `engine/update/keys.h`. CI runs it as `e2e-cpu` (Linux), in `engine-macos` and in
`engine-windows`. The server answers like GitHub releases: files only under `/download/v<version>/` behind a redirect,
and `/latest/download/` redirects to the newest release without a `-` suffix (404 if there is none), so a setup that
asks for "latest" fails here as it fails on GitHub. `tools/check_release_url.py <version>` fetches a published release
from the address `tona setup` uses and verifies its signature with `release/*.pub`.

**Changing a header or the expected tokens.** Both change in a reviewed pull request only.

```sh
python3 tools/make_mini_model.py --export-header coder   # also coder-mtp, ornith, bolt; needs the model in work/models/
python3 tools/mini_token_check.py record                 # after a build: just test builds work/build/cpu
```

Record references only with a current build (`golden.sh` exits 2 on a stale binary; `scripts/build-fresh.sh`).
`--arch nemotron_h_moe` writes a mini Bolt (`work/models/mini-bolt/`); with `--f32`
llama.cpp and the CPU reference compare logit by logit (`research/measurements/2026-11-19-bolt-b1-b7.md`).

- **For:** determinism, host logic (scheduler, API parsing, stash and restore, prompt cache), stress tests, shape-dependent
  host paths; a run takes seconds.
- **Not for:** speed, quality, long contexts, the DFlash drafter, accepted MTP drafts, real expert reuse, scale-dependent
  kernel behavior; those run the recipes of [measurement.md](measurement.md) on the big model.

### The synthetic model in full size

`tools/make_synth_model.py` writes the reference shapes with random weights and the expert types of a compression
variant (`--variant a`; `--experts` default 128, 12.4 GB; about a minute). For speed and shape-dependent kernel paths
before a real file exists, not for quality or expert reuse. On macOS `tona-bench` measures it.

**Forcing expert misses:** `tona-hip-gen --slots N` (N at least 10) or `TONA_VRAM_GB` limits the slots per layer (10
slots: 71% hits); `TONA_PLAN=cpu` runs pinned experts on the CPU; tokens stay equal. For the server the limit is the
VRAM in use plus 0.5 MB per slot plus about 3 MB; `TONA_VRAM_LOG=1` prints the slots. Stash and restore need one slot
(`TONA_SEQS=1`).

**Golden check times:** mini model about 48 s together. Big model: 27 s (prefill, DFlash2), 27 s (gpu plan), 26 s (CPU
plan), 188 s (server), 350 s (prefill with `GOLDEN_PROMPT_NB=1`); prefill at width 4 about 157 s
(`research/measurements/2026-11-05-scale-run.md`, `2026-11-02-golden-loads.md`).

The tests of `scripts/install.ps1` (`tools/tests/test_install_ps1.py`) run the script in PowerShell with a fake download and a fake setup that exits 3, and skip when `pwsh` is missing. They use `pwsh` from the PATH or from `work/pwsh/pwsh`; for the second, unpack the Linux x64 tarball of a PowerShell release there and check its SHA-256 against the value on the release page first.
