# Development setup

Building Tona from a checkout. Users install the release with `tona` ([install.md](../install.md)); build steps per platform: [install.md](../install.md#build-from-source). Architecture and extension points: [architecture.md](architecture.md). Rules:
[AGENTS.md](../../AGENTS.md); sending a change: [CONTRIBUTING.md](../../CONTRIBUTING.md).

## Requirements

To run the engine: Linux with the amdgpu driver, access to `/dev/kfd` (group `render`) and a supported GPU
([README](../../README.md#hardware)). To build, test and pass the gates no GPU is needed:

- Python >= 3.11 with `venv`, git, cmake, ninja, `just` 1.40 or newer (Ubuntu 24.04 packages 1.21, which rejects the
  `justfile`: take the release binary from [casey/just](https://github.com/casey/just/releases)),
- GCC 14 or newer (`-march=znver5`; Ubuntu 24.04 has `g++-14`, Fedora and CI GCC 16) and the OpenSSL development files
  (`libssl-dev` on Debian and Ubuntu, `openssl-devel` on Fedora),
- about 12 GB of free disk space for the ROCm toolchain (`just lint` needs it for clang-tidy).

Without a supported GPU run `scripts/setup.sh --no-gpu`: same toolchain and gate tools, no step that needs the device.
Other platforms: [Linux NVIDIA](../install.md#linux-nvidia), [Windows](../use/windows.md), [macOS](../use/macos.md).

## First build

```sh
git clone https://github.com/tobias-nawa/tona && cd tona
scripts/setup.sh            # ROCm 10.1 into work/, self-tests, WMMA smoke test on the GPU; no sudo, system unchanged
source toolchain/env.sh     # activate the toolchain
just build                  # the engine into work/build/engine
```

Pins: ROCm in [toolchain/rocm-10.1.lock](../../toolchain/rocm-10.1.lock) (SHA-256), models in
[toolchain/models.toml](../../toolchain/models.toml).

**Model.** `tools/get_model.py coder-iq1_m` fetches the model at the pinned revision and SHA-256 (`--from DIR` verifies
and links an existing download). Or run the guided installer from the checkout; it also builds, runs a trial and
optionally sets up the service and the `tona` command:

```sh
work/build/engine/tona setup                 # guided (TUI), four steps, every step pre-filled (after just build)
```

In a checkout it works on the checkout and writes `work/tona.conf` (read by `just`, the service and `tona`); `--release`
installs the signed release instead ([installer.md](../use/installer.md)).

**Reference build of llama.cpp** (pinned tag, ROCm and Vulkan; oracle for parity tests, yardstick for speed). Vulkan
needs the SPIR-V headers and `glslang` (Fedora: `sudo dnf install spirv-headers-devel glslang`):

```sh
scripts/build-llamacpp.sh        # into work/build/llama.cpp-{hip,vulkan}
scripts/baseline.sh llamacpp-hip # baseline measurement; also llamacpp-vulkan
```

## Recipes

[`just`](https://github.com/casey/just) 1.40 or newer (`justfile`); `just` alone lists the recipes in groups. The installed
server uses port 8662 (8080 clashes with other dev servers); `just run` and `just test-gpu` take a free port and never
8662. A fixed port for `run`: `just run_port=9000 run`. `tona` uses `TONA_PORT` (default 8662).

| Group | Command | What it does |
|---|---|---|
| start | `just setup [--no-gpu]` | fetch the ROCm toolchain and the gate tools, install the git hooks |
| start | `just setup-tona` | build, then the guided setup of the checkout |
| every day | `just build` | build the engine |
| every day | `just fmt` | clang-format, ruff format and gofmt on changed files |
| every day | `just lint` | all gates on your changes since `origin/main` |
| every day | `just test` | everything without GPU and model, what CI runs: unit tests, mini-model token check, pytest, installer tests, `tona-app` and `tona-parse` tests, and cross-compile check |
| every day | `just test-gpu` | all tests with GPU and model, then the API test (agent round through both APIs) against its own server on a free port |
| every day | `just ready` | before review: `lint`, `test`, `test-gpu` when GPU and model are here, and the checks `tools/select_checks.py` names |
| run | `just run [options]` | server from the build in the foreground, 256K context (KV cache then in RAM), free port; options go to `tona-server`; smaller: `just ctx=65536 run` |
| run | `just tona` | the control center ([client.md](../use/client.md)); starts the server if none runs |
| run | `just ask "question" [n]` | one answer without a server |
| app | `just app`, `just app-run [options]` | build [tona-app](../../app/README.md) with the pinned Go (`scripts/go.sh`); build and start it |
| measure | `just bench [runs]`, `just bench-pass` | decode measurement, median and range; verify pass without reloading |
| measure | `just ab ...` | A/B speed comparison ([testing.md](testing.md#speed-comparison-scriptsabpy)) |
| measure | `just baseline [target]` | measure the yardsticks (llama.cpp HIP, Vulkan) |
| deep | `just sanitize` | the unit tests with ASan and UBSan |
| deep | `just fuzz [seconds] [targets]` | fuzz all 10 parser targets (`api`, `gguf`, `minisig`, `image`, `schema`, `wav`, `audio`, `checkpoint`, `parse`, `app`; CI: `fuzz.yml`, 60 s per pull request, 8 min per night); one folder per target under `work/fuzz`, crashes in `<target>/findings` |
| deep | `just coverage [base]` | coverage with floor check; with a base ref also 80% on changed lines |
| deep | `just cross-check` | compare the GPU path with the CPU reference (top-1 and logit deviation) |
| deep | `just lint-all` | the gates on every file and the whole history, then `just tidy-host` |
| deep | `just tidy-host` | the clang-tidy job of CI on every file (distribution's clang-tidy, host-only sources, CUDA and Metal tests included) |
| machine | `just mem` | show RAM, page cache and VRAM use |

Hidden: `start`, `stop` and `install-service` run the server as systemd service `tona-server`
(`journalctl --user -u tona-server -f`); `tona start`, `tona stop` and `tona setup` of a checkout call them, so you do not.
The old names (`check`, `serve`, `top`, ...) print where they went and exit 1.

Measurements: `scripts/ab.py` ([testing.md](testing.md#speed-comparison-scriptsabpy)); checks a change needs:
`python3 tools/select_checks.py` ([verification.md](verification.md)); settings: [environment.md](../use/environment.md).

## Run the server by hand

```sh
work/build/engine/tona-server work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf \
    --mtp work/models/draft/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --port 8662 \
    --profile work/profile/experts-coder.bin
tools/server_smoke.py http://127.0.0.1:8662     # agent round over both APIs
```

Claude Code against it, without the `tona` script:

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8662 ANTHROPIC_AUTH_TOKEN=local ANTHROPIC_MODEL=qwen3.8-flash-next-coder \
CLAUDE_CODE_ATTRIBUTION_HEADER=0 claude
```

`CLAUDE_CODE_ATTRIBUTION_HEADER=0` stops Claude Code from putting a per-request billing line before the system prompt,
which would defeat the prefix cache (the server drops that line too). The system prompt has about 20,000 tokens; at
about 1,650 tok/s prefill ([BENCHMARKS.md](../../BENCHMARKS.md)) the first answer takes about 12 s, then the prompt cache
applies ([prompt-cache.md](../use/prompt-cache.md)).

## Layout of the repository

| Path | Content |
|---|---|
| [engine/](../../engine/) | C++23/HIP, one directory and one `module.cmake` per module (table below); tests next to their module in `<module>/tests/` |
| [app/](../../app/) | browser app (`tona-app`, Go) and PDF document parser (`app/parse/`, `tona-parse` with PDFium) |
| [installer/](../../installer/) | the code of `tona setup`; its tests build as a project of their own |
| [docs/](..) | documentation, index [README.md](../README.md) |
| [research/](../../research/) | notes and measurements, [research/README.md](../../research/README.md) (working archive) |
| [bench/](../../bench/) | harness `ibench`: `bench/run run --target llamacpp-hip` |
| [toolchain/](../../toolchain/), [scripts/](../../scripts/) | pinned ROCm and models, setup, baselines, release scripts |
| [tools/](../../tools/) | `gguf_info.py`, `get_model.py`, `hw_report.py`, `quiet_check.py`, the code gates |
| [data/](../../data/) | model catalog (`data/modeldb/`), mini-model fixtures (`data/mini-models/`), cross-platform contract schemas and golden vectors (`data/contracts/`) |

| `engine/` | Content |
|---|---|
| `base/` | environment, platform, IO utilities, and shared `sha256.h` |
| `gguf/` | file format, quantization, tokenizer |
| `models/` | self-registering per-architecture modules (`<arch>/module.cmake` + `register.cpp`, `hparams`, binder, `ref/` oracle, `chat/` format) |
| `cpu/` | CPU expert kernels per ISA (`experts/`) |
| `core/` | split backend headers (`backend_{types,stats,facets}.h`, `backend.h`), unified Text/Embed/Vision/Audio `registry.h`, `memory/` (`kv_pool.h`, `vram_monitor.h`), `experts/`, `spec/` |
| `media/` | image input and audio services (the HIP vision encoder lives in `backends/hip/vision/`) |
| `backends/<name>/` | one backend each (`hip/`, `metal/`, `cuda/`, `cpu/`) with unified `CMakeLists.txt`, `runtime/`, `kernels/`, `platform/`, `models/<arch>/`, `tools/`, `tests/` |
| `server/`, `apps/` | API (`/v1/*`, `/tona/v1/*`), strict CLI (`server/cli/`), generator, and program mains (`tona_backend_bench.cpp` shared by `tona-hip-bench` and `tona-cuda-bench`) |
| `client/`, `update/`, `offer/` | the program `tona`, forward-compatible signed updater (`linux-x86_64-hip`, `runtime_locks`), and offer data |
| `testing/` | helpers and fixtures shared by the tests (`data/`, `fuzz/`) |

## Formulas over hardware magic numbers and backend layout

Tona runs across diverse AMD, NVIDIA, and Apple Silicon machines (from 8 GB VRAM / 16 GB RAM laptops to 24+ GB VRAM / 64+ GB RAM workstations). Hardcoding a number tuned on one reference machine silently breaks or under-utilizes other hardware.

### Hardware constants and budgets

1. **Query the device or calibrate at startup.** Read VRAM, system RAM, CU/SM count, unified working set, PCIe link width, and GPU architecture name from runtime APIs (`hipDeviceProp_t`, `cudaDeviceProp`, `MTLDevice`, OS memory queries). Use startup probes or online adaptation (such as `CpuCost` or `PassCostModel`) for hardware-dependent timings, keeping them frozen under `TONA_DETERMINISTIC=1`.
2. **Use continuous formulas with small-machine and large-machine bounds.** Check every reserve, cap, and split on 8 GB VRAM / 16 GB RAM as well as 24+ GB VRAM / 64 GB RAM so a constant tuned for a workstation cannot starve a smaller machine or waste capacity on a larger one.
3. **Document genuine microarchitectural constants.** Constants tied to an ISA feature (warp or wavefront width, L1/SMEM tile bytes, register-pressure limits) are allowed when they state their physical unit and hardware source in a comment.

| Avoid | Prefer | Why |
|---|---|---|
| `free_ram - (34LL << 30)` | `free_ram - max(4 GiB, 0.15 * total_ram)` | A fixed 34 GiB subtraction disables expert pinning on every 16 to 32 GB RAM PC. |
| `info_.name = "hip-gfx1200"` | Query `hipDeviceProp_t::gcnArchName` | Other AMD GPUs (RDNA 3, Strix Halo, R9700) must report their real target name. |
| Fixed `512` expert slot capacity | Read `cache.n_expert()` from model metadata | Models with more or fewer experts either waste memory or overflow fixed tables. |
| Uncapped `max_ctx * batch` scratch (`2 GiB` at 256K ctx) | `min(32 MiB, 0.02 * working_set)` with token sub-slicing | Prevents OOM spikes at long context on 16 to 32 GB unified-memory Macs. |

### Shared vs. backend code placement

- **Shared (`engine/core/`, `engine/models/<arch>/`):** Pure math, VRAM/RAM planners (such as expert placement planners), GGUF metadata, model hparams, and scheduling formulas live in shared code so they are tested once and reused by every backend.
- **Backend-specific (`engine/backends/<name>/`):** ISA kernels, device memory transfers, and runtime launches stay isolated inside each backend under its own `CMakeLists.txt` (including `engine/backends/hip/CMakeLists.txt`).
- **Per-model folders from day one:** Place model-specific backend files under `engine/backends/<name>/models/<arch>/` (across HIP, CUDA, and Metal), never flat in the backend root. This keeps every directory well below the 60-file gate and lets `engine/layers.toml` enforce cross-model isolation.
- **Split backend headers and default stubs:** Keep lightweight value types, counters, and optional capability facets in `engine/core/backend_{types,stats,facets}.h` (`StashableBackend` and `SpeculativeBackend`, queried via `as_stashable()` and `as_speculative()`), and provide default no-op implementations on `Backend` rather than copy-pasted empty overrides.

## Code gates

Most gates are [pre-commit](https://pre-commit.com) hooks (`.pre-commit-config.yaml`) and run before every commit, in `just lint`, and in CI (`.github/workflows/check.yml`). CI and `just`-only gates (`clang-tidy`, `openmp`, `agent_config`, `pr_title`, `pr_text`, `prior_art`, `coverage_gate`, `check_hardening`) run via `just` recipes or dedicated CI workflows; `clang-tidy` uses the ROCm toolchain and compile database locally (CI runs the distribution's clang-tidy over host sources). On Linux `just lint` skips the CUDA and Metal sources and tests (another platform or backend not configured), which the CI job lints because they compile on any host, and a pull request lints only the files it changes while main is linted in full. Run `just tidy-host` (also part of `just lint-all`) before a release candidate, and after a toolchain or distribution update, so findings in untouched files show up before main does.

| Gate | Limit / rule | Tool | Pinned in |
|---|---|---|---|
| File length | 500 lines per source file | `tools/gates/file_length.py` | the repository |
| Function length | 80 lines | `tools/gates/functions.py` (lizard) | `.pre-commit-config.yaml` (`lizard==`) |
| Cyclomatic complexity | 15 per function | lizard | same |
| Parameters | 6 per function | lizard | same |
| Nesting depth | 5 | clang-tidy `readability-function-size` | `toolchain/rocm-10.1.lock` |
| Format (C++/HIP) | `.clang-format` | clang-format | `.pre-commit-config.yaml` |
| Lint (C++) | `.clang-tidy` (bugprone, cert, clang-analyzer, misc, performance, readability) | `tools/gates/tidy.py` | `toolchain/rocm-10.1.lock` |
| Python | `ruff.toml` (style, security `S`, `RUF`, pylint) | ruff | `.pre-commit-config.yaml` (`rev`) |
| Go (`app/`, `app/parse/`) | `gofmt`, cross-OS `go vet`, `govulncheck` | `tools/gates/go.py` | `toolchain/go.toml` |
| Shell | shellcheck | shellcheck-py | `.pre-commit-config.yaml` (`rev`) |
| OpenMP | every source with `#pragma omp` compiles with `-fopenmp` | `tools/gates/openmp.py` | the repository |
| Markdown links | every relative link and `#anchor` in tracked `.md` files resolves | `tools/gates/md_links.py` | the repository |
| Agent files | synced skill copies, `CLAUDE.md`/`GEMINI.md` imports, and byte-size caps | `tools/gates/agent_files.py` | the repository |
| Offer data | schema, sources exist, models in catalog | `tools/gates/offer.py` | the repository |
| ModelDB sync | cross-file consistency across `models.toml`, `data/modeldb/models/*.json`, and `offer.json` | `tools/gates/modeldb_sync.py` | the repository |
| Benchmarks | `BENCHMARKS.md` matches `research/measurements/*.row.md` | `tools/gates/benchmarks.py` | the repository |
| Measurement logs | no `"top"` process lists in `*.jsonl`, no private home paths | `tools/gates/measurement_privacy.py` | the repository |
| Architecture isolation | no `ArchId` in kernel headers, no `switch` over `ArchId` outside registration/factories | `tools/gates/arch_isolation.py` | the repository |
| List iterators | structs/classes storing `std::list` iterators delete copy construction and assignment | `tools/gates/list_iter_move_only.py` | the repository |
| Mobile localization | iOS `.strings` and Android `strings.xml` key, value, and format-placeholder parity | `tools/gates/mobile_i18n.py` | the repository |
| iOS state generation | `@Published` writes after an `await client.*` in `TonaApp/State/` follow a generation check | `tools/gates/ios_state_generation.py` | the repository |
| Android state generation | `state.update` after a server call in `data/` follows a generation check | `tools/gates/android_generation.py` | the repository |
| SQLite opens and URIs | SQLite opens and `file:` DSN construction stay inside `app/internal/migrate/` | `tools/gates/sqlite_open.py` | the repository |
| Go safety | HTTP body read deadlines in `app/internal/server/` and `ESCAPE` clauses on parameterized SQL `LIKE` | `tools/gates/go_safety.py` | the repository |
| Dead code | orphaned C++/GPU headers, unreferenced C++/Go functions, unreferenced WebUI files and JS exports, and unreachable statements | `tools/gates/dead_code.py` | the repository |
| Error handling | empty C++/JS `catch` blocks, silent Python `except: pass` / bare `except:`, and unclosed Go HTTP response bodies | `tools/gates/error_handling.py` | the repository |
| Duplication | cross-file duplicated blocks of 25+ normalized lines within each module boundary | `tools/gates/duplication.py` | the repository |
| Conflict markers | no unresolved git merge conflict markers in tracked text files | `tools/gates/conflict_markers.py` | the repository |
| Layers | every `#include "..."` and `#include <...>` of `engine/` follows `engine/layers.toml`; models stay isolated | `tools/gates/layers.py` | the repository |
| Directory size | at most 60 files per directory in `engine/` and `installer/` | `tools/gates/dir_size.py` | the repository |
| Case collisions | no case-insensitive path collisions (macOS APFS, Windows NTFS), no tracked symlinks | `tools/gates/case_collisions.py` | the repository |
| Comments | `TODO(#n)` only, no banner comments, no commented-out code | `tools/gates/comments.py` | the repository |
| SPDX headers | Copyright and `SPDX-License-Identifier: MIT` on first-party sources | `tools/gates/spdx.py` | the repository |
| English | no German text outside the allow list | `tools/gates/english.py` | the repository |
| Hardening | release binaries: FORTIFY_SOURCE=3, stack protector, CET, PIE, full RELRO, NX stack | `tools/check_hardening.py` (CI `hardening`) | the repository |
| Fuzzing | 10 parser targets (`api`, `gguf`, `minisig`, `image`, `schema`, `wav`, `audio`, `checkpoint`, `parse`, `app`; 60 s per PR, 8 min nightly) | `scripts/fuzz.sh` (`fuzz.yml`) | the repository |
| Secrets | staged changes and full history | gitleaks | `.pre-commit-config.yaml` |
| Workflows | syntax, security, no `statuses: write`, no self-hosted runners, no `github.event.*` in `run:` | actionlint, zizmor, `tools/gates/workflows.py` | `.pre-commit-config.yaml` (`rev`) |
| Hidden content | no invisible Unicode chars or HTML comments in agent-facing files | `tools/gates/hidden_chars.py` | the repository |
| Agent config | maintainer-only changes to agent/IDE/CI configs and instruction files | `tools/gates/agent_config.py` (CI `agent-config`) | the repository |
| Code owners | protected paths stay with maintainer in `.github/CODEOWNERS` | `tools/gates/codeowners.py` | the repository |
| Commit trailers | `Assisted-by: <agent>:<model>`; no tool `Co-Authored-By`, `Signed-off-by`, or session links | `tools/gates/commit_trailers.py` | the repository |
| Pull request metadata | Conventional Commit title (`type(scope)!: subject (#n)`), `AI use:` line, rights text | `tools/gates/pr_title.py`, `tools/gates/pr_text.py` | the repository |
| Dependencies | pinned (hash, SHA, exact tag) and listed in `docs/contribute/licenses.md`; no test target built only when a local file exists | `tools/gates/dependencies.py` | the repository |
| Prior-art links | valid arXiv/GitHub links (checked online in CI) | `tools/gates/prior_art.py` | the repository |

Why these size limits: an agent or reviewer reads a 500-line file and an 80-line function in one pass; beyond that, wiring bugs slip through. For GPU code, split device code into included headers and pass many kernel arguments in a struct without speed loss. `engine/third_party/` is vendored and exempt.

Hooks only, without the ROCm toolchain:

```sh
python3 -m venv work/venv-tools && work/venv-tools/bin/pip install -r tools/gates/requirements.txt && work/venv-tools/bin/pre-commit install
```

`work/venv-tools/bin/pre-commit run --all-files` checks the whole tree.
