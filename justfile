# Developer commands, grouped by intent. Overview: just   (the names of the hidden recipes at the end: issue #20)
# Every recipe activates the toolchain (toolchain/env.sh) itself.

set shell := ["bash", "-euo", "pipefail", "-c"]
# Settings of the installation (tona setup); without the file the defaults here apply. The environment wins
set dotenv-path := "work/tona.conf"

model := env("TONA_MODEL", "work/models/coder-iq1_m/Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M-00001-of-00002.gguf")
# Drafts from the model's MTP head; DFlash2 instead:
# just drafter="--dflash work/models/draft/dflash-Qwen3.8-Flash-Next-Q8_0.gguf" run
drafter := env("TONA_DRAFTER", "--mtp work/models/draft/mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
profile := env("TONA_PROFILE", justfile_directory() / "work/profile/experts-coder.bin")
build_dir := "work/build/engine"
app_bin := "work/build/app/tona-app"
agent_bin := "work/build/app/tona-agent"
go_version := env("TONA_VERSION", "dev")
go_commit := `git rev-parse --short=12 HEAD 2>/dev/null || echo unknown`
go_ldflags := "-X main.version=" + go_version + " -X main.commit=" + go_commit
installer_dir := "work/build/installer"
# Branch the gates measure your changes against (origin/main, else main)
base := env("TONA_BASE", `git rev-parse --verify -q origin/main >/dev/null && echo origin/main || echo main`)
# pre-commit from the tools venv of scripts/setup.sh, else the one on PATH
pre_commit := if path_exists(justfile_directory() / "work/venv-tools/bin/pre-commit") == "true" { justfile_directory() / "work/venv-tools/bin/pre-commit" } else { "pre-commit" }
# Server port for start, stop and tona (the installed server's port); run and test-gpu take a free port instead, see run_port
port := env("TONA_PORT", "8662")
# Port of `just run`; empty: a free port, never 8662. A fixed one: just run_port=9000 run
run_port := env("TONA_RUN_PORT", "")
# Server context (256K, the most the model supports; KV cache from 1 GiB in RAM). Otherwise: just ctx=65536 run
ctx := env("TONA_CTX", "262144")
# The ROCm toolchain on Linux (skipped when building CUDA or when ROCm is absent); macOS builds Metal with Xcode;
# Windows (Git Bash) builds CUDA with MSVC from vcvars64.bat, as CI and docs/use/windows.md
backend := env("TONA_BACKEND", "")
env := if os() == "macos" { "" } else if os() == "windows" { "" } else if backend == "cuda" { "" } else if path_exists(justfile_directory() / "work/rocm-10.1/bin/hipconfig") == "true" { "source toolchain/env.sh &&" } else { "" }
engine_flags := if os() == "macos" { "-DTONA_BACKEND_METAL=ON" } else if os() == "windows" { "-DCMAKE_BUILD_TYPE=Release -DTONA_MODEL=NUL -DTONA_LLAMACPP_BUILD=NUL -DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS='80;86;89;120'" } else if backend == "cuda" { "-DTONA_BACKEND_CUDA=ON" } else { "" }
msvc_check := if os() == "windows" { "command -v cl >/dev/null || { echo 'cl.exe not found: run just from a Developer PowerShell for VS or after vcvars64.bat (docs/use/windows.md)' >&2; exit 1; } &&" } else { "" }
# Memory limit for runs with the model: TONA_RAM_GB (page cache included), else RAM minus 6 GB for the rest
limit := if os() == "windows" { "0" } else { `if [ -n "${TONA_RAM_GB:-}" ]; then awk "BEGIN {printf \"%d\", $TONA_RAM_GB * 1e9}"; elif [ "$(uname -s)" = Darwin ]; then echo $(( $(sysctl -n hw.memsize) / 1073741824 - 6 ))G; else echo $(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 - 6 ))G; fi` }
# macOS has no systemd: no memory limit there (the Metal backend maps the model, the kernel pages it)
# macOS keeps 6 threads: the engine sets the thread count only on Linux (backend/runtime_env.h), where it picks the physical cores
limited := if os() == "macos" { "env OMP_NUM_THREADS=6" } else if os() == "windows" { "env" } else { "systemd-run --user --scope -q -p MemoryMax=" + limit + " -p MemorySwapMax=0 env" }


# List recipes, in the order of the groups
[private]
default:
    @just --list --unsorted

# Fetch and verify ROCm 10.1 into work/ (once); `just setup --no-gpu` on a machine without the GPU
[group('start')]
setup *args:
    scripts/setup.sh {{args}}

# Build, then run the guided setup of the checkout (options as `tona setup --help-dev`)
[group('start')]
setup-tona *args: build
    {{build_dir}}/tona setup {{args}}

# Build and install unsigned local binaries into ~/.local/share/tona and ~/.local/bin (developers only)
[group('start')]
install *args:
    scripts/install-local.sh {{args}}

# Configure and build the engine
[group('every day')]
build:
    {{msvc_check}} {{env}} scripts/build-lock.sh {{build_dir}} cmake -S engine -B {{build_dir}} -G Ninja {{engine_flags}} >/dev/null && scripts/build-lock.sh {{build_dir}} cmake --build {{build_dir}}

# Markdown table of one model's standards by platform, for its tracking issue (just model-status <id>)
model-status model:
    python3 tools/model_table.py --model {{model}}

# Format the files changed since the base branch (clang-format, ruff format; same pinned versions as the gates)
[group('every day')]
fmt:
    #!/usr/bin/env bash
    set -euo pipefail
    files=$({ git diff --name-only --diff-filter=ACMR "$(git merge-base {{base}} HEAD)"; git ls-files --others --exclude-standard; } | sort -u)
    [ -n "$files" ] || { echo "fmt: no changed files"; exit 0; }
    # pre-commit exits 1 when a hook rewrote files; that is the expected outcome here
    for hook in clang-format-fix ruff-format-fix; do
        echo "$files" | xargs {{pre_commit}} run "$hook" --hook-stage manual --files || true
    done
    go_files=$(echo "$files" | grep -E '^app/.*\.go$' | while read -r f; do [ -e "$f" ] && echo "$PWD/$f"; done || true)
    [ -z "$go_files" ] || echo "$go_files" | xargs scripts/go.sh gofmt -w

# Regenerate the Runs table in BENCHMARKS.md from research/measurements/*.row.md
[group('every day')]
benchmarks:
    python3 tools/gates/benchmarks.py

# All code gates on your commits since the base branch: pre-commit hooks and clang-tidy (AGENTS.md, "Code gates")
[group('every day')]
lint: lint-gates (lint-tidy "all")

# The pre-commit hooks and the OpenMP check of `just lint`, without clang-tidy
[group('every day')]
lint-gates: _configure
    {{pre_commit}} run --from-ref "$(git merge-base {{base}} HEAD)" --to-ref HEAD
    python3 tools/gates/openmp.py {{build_dir}}

# The clang-tidy of `just lint`; part is "all" or K/N, the K-th of N parts of the planned sources (CI runs the clang-tidy job in 2 parts)
[group('every day')]
lint-tidy part="all": _configure _tidy_venv
    python3 tools/gates/tidy.py --base {{base}} --engine-db {{build_dir}} --installer-db {{installer_dir}} {{ if part == "all" { "" } else { "--shard " + part } }}

# Everything without GPU and model, on any x86-64 CPU: what CI runs (unit tests, mini-model token check, pytest, installer tests, tona-app tests)
[group('every day')]
test: _test-cpu _mini-check _test-py _test-installer _test-app _test-parse

# Tests with GPU and model (ctest incl. the model tests), then the API test against a server of its own on a free port
[group('every day')]
test-gpu: build
    {{env}} ctest --test-dir {{build_dir}} --output-on-failure
    just --justfile {{quote(justfile())}} _api-test

# Before review: lint, test, test-gpu where a GPU and the model are, and the checks your change needs (tools/select_checks.py)
[group('every day')]
ready: lint test
    #!/usr/bin/env bash
    set -euo pipefail
    gpu=no
    if [ "$(uname -s)" = Darwin ]; then gpu=yes; elif [ -r /dev/kfd ] && [ -w /dev/kfd ]; then gpu=yes; elif command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then gpu=yes; fi
    if [ "$gpu" = yes ] && [ -e {{quote(model)}} ]; then
        just --justfile {{quote(justfile())}} test-gpu
    else
        echo "ready: test-gpu skipped (no GPU or no model here)"
    fi
    python3 tools/select_checks.py

# Server from the build in the foreground (Anthropic /v1/messages, OpenAI /v1/chat/completions) on a free port, never 8662; options go to tona-server, e.g. --ctx 32768 --thinking on
[group('run')]
run *args: build
    #!/usr/bin/env bash
    set -euo pipefail
    p={{quote(run_port)}}
    [ -n "$p" ] || p=$(just --justfile {{quote(justfile())}} _free-port)
    echo "tona-server on http://127.0.0.1:$p"
    {{env}} {{limited}} TONA_EXPERT_PROFILE={{profile}} TONA_PROMPT_CACHE=work/prompt-cache {{build_dir}}/tona-server {{model}} {{drafter}} --port "$p" --ctx {{ctx}} {{args}}

# The control center from the build: server state, running request, rates, VRAM/RAM; starts the server if none runs
[group('run')]
tona *args: build
    TONA_START_CMD={{quote("just -f " + justfile() + " port=" + port + " ctx=" + ctx + " drafter=" + quote(drafter) + " start")}} \
    {{build_dir}}/tona --url http://127.0.0.1:{{port}} --start {{args}}

# One answer without a server (prompt in chat format, thinking off)
[group('run')]
ask prompt n="200": build
    {{env}} {{limited}} TONA_EXPERT_PROFILE={{profile}} {{build_dir}}/tona-gen {{model}} \
        "$(printf '<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n' {{quote(prompt)}})" \
        -n {{n}}

# Build tona-app (app/, Go) into work/build/app with the pinned Go of toolchain/go.toml
[group('app')]
app:
    scripts/go.sh -C app build -trimpath -buildmode=pie -ldflags {{quote(go_ldflags)}} -o {{quote(justfile_directory() / app_bin)}} ./cmd/tona-app

# Build tona-agent (always-on schedule and notification daemon, Go) into work/build/app
[group('app')]
agent:
    scripts/go.sh -C app build -trimpath -buildmode=pie -ldflags {{quote(go_ldflags)}} -o {{quote(justfile_directory() / agent_bin)}} ./cmd/tona-agent

# Build tona-parse (app/parse/, Go with cgo) into work/build/parse with the pinned native PDFium (toolchain/pdfium.toml) next to it
[group('app')]
parse:
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$(scripts/pdfium.sh env)"
    pdfium_dir=$(scripts/pdfium.sh)
    mkdir -p work/build/parse
    case "$(uname -s)" in
    Darwin)
        scripts/go.sh -C app/parse build -trimpath -buildmode=pie -ldflags {{quote(go_ldflags)}} -o {{quote(justfile_directory() / "work/build/parse/tona-parse")}} ./cmd/tona-parse
        cp "$pdfium_dir/lib/libpdfium.dylib" work/build/parse/
        ;;
    MINGW* | MSYS* | CYGWIN*)
        scripts/go.sh -C app/parse build -trimpath -buildmode=pie -ldflags {{quote(go_ldflags)}} -o "$(cygpath -m {{quote(justfile_directory() / "work/build/parse/tona-parse.exe")}})" ./cmd/tona-parse
        cp "$pdfium_dir/bin/pdfium.dll" work/build/parse/
        ;;
    *)
        scripts/go.sh -C app/parse build -trimpath -buildmode=pie -ldflags {{quote(go_ldflags)}} -o {{quote(justfile_directory() / "work/build/parse/tona-parse")}} ./cmd/tona-parse
        cp "$pdfium_dir/lib/libpdfium.so" work/build/parse/
        ;;
    esac

# Build and start tona-app on 127.0.0.1:8667 against the engine on 8662 (options: just app-run --help), e.g. just app-run --open
[group('app')]
app-run *args: app
    {{app_bin}} {{args}}

# Run Android unit and Compose/Robolectric UI tests (requires JDK 17+ and Android SDK)
[group('mobile')]
test-mobile-android *args:
    cd mobile/android && ./gradlew testDebugUnitTest {{args}}

# Run cross-platform iOS SwiftPM unit tests (`TonaCoreTests`, macOS or Linux; `TonaAppUITests` needs Xcode on macOS)
[group('mobile')]
test-mobile-ios *args:
    cd mobile/ios && swift test {{args}}

# Decode measurement: three prompts, runs runs each, median and range
[group('measure')]
bench runs="3" *env_vars: build
    {{env}} scripts/bench-decode.sh {{runs}} {{env_vars}}

# Verify pass without reloading (time per pass with 1 to 4 tokens, profile of the steps)
[group('measure')]
bench-pass: build
    {{env}} for nb in 1 2 3 4; do {{limited}} TONA_FAKE_EXPERTS=1 TONA_BENCH_NB=$nb {{build_dir}}/tona-hip-gen {{model}} "def fib(n):" --mega --batch-bench 200 | grep '^B ='; done

# A/B speed comparison of two server variants, stops when the result is clear (options: scripts/ab.py --help, docs/contribute/testing.md)
[group('measure')]
ab *args: build
    {{env}} scripts/ab.py {{args}}

# Measure the yardsticks: llamacpp-hip, llamacpp-vulkan
[group('measure')]
baseline target="llamacpp-hip":
    scripts/baseline.sh {{target}}

# The unit tests with AddressSanitizer and UndefinedBehaviorSanitizer (CI job `engine-sanitizers`)
[group('deep')]
sanitize:
    scripts/build-lock.sh work/build/sanitize cmake -S engine -B work/build/sanitize -G Ninja -DCMAKE_BUILD_TYPE=Debug -DTONA_SANITIZE=ON -DTONA_BACKEND_HIP=OFF -DTONA_MARCH=x86-64-v3 -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent >/dev/null
    scripts/build-lock.sh work/build/sanitize cmake --build work/build/sanitize
    ctest --test-dir work/build/sanitize -L unit -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" --output-on-failure

# Fuzz all 10 parser targets (api, gguf, minisig, image, schema, wav, audio, checkpoint, parse, app; libFuzzer/ASan/UBSan and Go fuzz): seconds per target, optionally the targets; one folder per target in work/fuzz, crashes in <target>/findings
[group('deep')]
fuzz secs="300" *targets:
    scripts/fuzz.sh {{secs}} {{targets}}

# Coverage of the host code (C++ gcov, Python coverage.py) and its gates, report in work/build/coverage; with a base ref also the 80% on changed lines
[group('deep')]
coverage base="":
    #!/usr/bin/env bash
    set -euo pipefail
    # work/ is a link to the shared folder in worktrees: resolve it, or the scripts in the venv would point into a worktree
    # that is deleted later. A venv whose scripts no longer start is built again.
    venv=$(realpath -m work/venv-test)
    if ! "$venv/bin/gcovr" --version >/dev/null 2>&1; then
        python3 -m venv --clear "$venv"
        "$venv/bin/pip" install -q --require-hashes -r tools/tests/requirements.txt
    fi
    PATH="$venv/bin:$PATH" "$venv/bin/python" tools/gates/coverage_gate.py run {{ if base != "" { "--base " + base } else { "" } }}
    echo "HTML reports: work/build/coverage/cpp/index.html and work/build/coverage/python/index.html"

# Cross-check against the CPU reference (top-1 and logit deviation)
[group('deep')]
cross-check steps="6": build
    {{env}} {{limited}} {{build_dir}}/tona-check {{model}} "The capital of France is" -n {{steps}}

# Every mini model against the CPU reference on a GPU backend (hip, cuda or metal): top-1, deviation, widths, prefill; no model download
[group('deep')]
mini-gpu be *args: build
    {{env}} {{limited}} python3 tools/backend_mini_check.py --backend {{be}} --build {{build_dir}} {{args}}

# Our CPU reference against llama.cpp on the F32 mini models (data/mini-models/expected/llama.json); `just test` runs it too; a difference is a finding
[group('deep')]
llama-reference *args: build
    {{env}} {{limited}} python3 tools/llama_reference.py compare --build {{build_dir}} {{args}}

# The same gates on every file and the whole git history; may be red until the clean-up is done
[group('deep')]
lint-all: _configure _tidy_venv
    {{pre_commit}} run --all-files
    {{pre_commit}} run gitleaks-history --hook-stage manual
    python3 tools/gates/openmp.py {{build_dir}}
    python3 tools/gates/tidy.py --all --engine-db {{build_dir}} --installer-db {{installer_dir}}
    just --justfile {{quote(justfile())}} tidy-host

# The clang-tidy job of CI on every file: the distribution's clang-tidy over the host-only sources, which includes the CUDA and Metal tests that compile on any host and that `just lint` skips on Linux (needs clang-tidy and run-clang-tidy of the distribution; run before a release candidate)
[group('deep')]
tidy-host:
    env -i PATH=/usr/bin:/bin HOME="$HOME" cmake -S engine -B work/build/engine-sys -G Ninja -DTONA_MARCH=x86-64-v3 -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent >/dev/null
    env -i PATH=/usr/bin:/bin HOME="$HOME" cmake -S installer -B work/build/installer-sys -G Ninja >/dev/null
    env -i PATH=/usr/bin:/bin HOME="$HOME" python3 tools/gates/tidy.py --system --all -j4 --engine-db work/build/engine-sys --installer-db work/build/installer-sys

# Usage of RAM, the model's page cache and VRAM
[group('machine')]
mem:
    @free -h | head -2
    @fincore -b {{model}} | tail -1 | awk '{printf "Model part 1 in page cache: %.1f GB\n", $1/1e9}'
    @bash -c 'for d in /sys/class/drm/card*/device; do if [ -r "$d/mem_info_vram_used" ] && [ -r "$d/mem_info_vram_total" ]; then echo "VRAM in use: $(( $(cat "$d/mem_info_vram_used") / 1048576 )) MiB of $(( $(cat "$d/mem_info_vram_total") / 1048576 )) MiB"; exit 0; fi; done; echo "VRAM in use: unavailable"'

# Hidden recipes: used by tona in a checkout, by the installer and by the recipes above

svc := "TONA_MODEL=" + model + " TONA_DRAFTER='" + drafter + "' TONA_PORT=" + port + " TONA_CTX=" + ctx + " TONA_PROFILE=" + profile + " scripts/tona-service.sh"

# Start the server in the background as systemd service tona-server (until stop); `tona start` in a checkout calls it. Hidden so that nobody touches the unit of an installation by mistake
[private]
start *args: build
    TONA_ARGS={{quote(args)}} {{svc}} start

# Exit 0 while the server that start made is running; its last log lines: log (the trial run of tona setup polls these)
[private]
alive:
    {{svc}} alive

[private]
log:
    {{svc}} log

# Stop that service (or a server of `just run`, by its port)
[private]
stop:
    {{svc}} stop

# Writes the permanent unit (starts at login); `tona setup` of a checkout calls it
[private]
install-service *args: build
    TONA_ARGS={{quote(args)}} {{svc}} install

# A port that is free now, never 8662
[private]
_free-port:
    #!/usr/bin/env bash
    set -euo pipefail
    while :; do
        p=$(python3 -I -c 'import socket; s = socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])')
        [ "$p" != 8662 ] && { echo "$p"; break; }
    done

# Unit tests without model and GPU (no toolchain): the tests CI runs in `engine-cpu-tests`
[private]
_test-cpu:
    ld=$(command -v ld.lld >/dev/null 2>&1 && echo "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld" || true); \
    scripts/build-lock.sh work/build/cpu cmake -S engine -B work/build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release $ld -DTONA_BACKEND_HIP=OFF -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent >/dev/null
    scripts/build-lock.sh work/build/cpu cmake --build work/build/cpu
    ctest --test-dir work/build/cpu -L unit -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" --output-on-failure

# CPU token check on the mini models, built from the committed headers (exact logits run in CI job `mini-tokens`; local `just test` checks tokens only so other GCC/libm versions pass). 4 threads as on the CI runner: with every thread of a busy 32-thread machine the spinning OpenMP team takes minutes instead of 26 s
[private]
_mini-check:
    ld=$(command -v ld.lld >/dev/null 2>&1 && echo "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld" || true); \
    scripts/build-lock.sh work/build/cpu cmake -S engine -B work/build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release $ld -DTONA_BACKEND_HIP=OFF -DTONA_MODEL=/nonexistent/model.gguf -DTONA_LLAMACPP_BUILD=/nonexistent >/dev/null
    scripts/build-lock.sh work/build/cpu cmake --build work/build/cpu --target tona-ref tona-check
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} python3 tools/mini_token_check.py compare --tokens-only --build work/build/cpu
    python3 tools/cpu_backend_check.py --build work/build/cpu
    OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} python3 tools/llama_reference.py compare --build work/build/cpu

# Installer build and tests (CI job `installer`; no toolchain)
[private]
_test-installer:
    ld=$(command -v ld.lld >/dev/null 2>&1 && echo "-DCMAKE_EXE_LINKER_FLAGS=-fuse-ld=lld" || true); \
    scripts/build-lock.sh work/build/installer-test cmake -S installer -B work/build/installer-test -G Ninja -DCMAKE_BUILD_TYPE=Release $ld >/dev/null
    scripts/build-lock.sh work/build/installer-test cmake --build work/build/installer-test
    ctest --test-dir work/build/installer-test -j "$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)" --output-on-failure

# Browser tests of tona-app (app/uitest): pinned Chromium, screenshots against the baselines; `just test-ui --update` rewrites them (not part of `just test`: it downloads a browser)
[group('every day')]
test-ui *args:
    #!/usr/bin/env bash
    set -euo pipefail
    venv=work/venv-ui
    [ -x "$venv/bin/python" ] || python3 -m venv "$venv"
    "$venv/bin/pip" install -q --require-hashes -r app/uitest/requirements.txt
    scripts/go.sh -C app build -o ../work/uifixture ./cmd/uifixture
    python3 app/uitest/setup_browser.py
    "$venv/bin/python" app/uitest/run.py {{args}}

# Page-reading eval of POST /v1/ocr (bench/ocr/run.py): --mock replays recorded answers, MODEL_DIR [--text-file F] runs a model on a free port
[group('app')]
test-ocr *args:
    python3 -I bench/ocr/run.py {{args}}

# Deterministic tool-calling regression eval of tona-app (bench/agent/app_tools_eval.py) against bench/agent/app_tools_baseline.json (default: 2 models; --all adds ornith-1.5-35b-a3b)
[group('app')]
test-app-tools *args: build
    #!/usr/bin/env bash
    set -euo pipefail
    baseline=bench/agent/app_tools_baseline.json
    eval_script=bench/agent/app_tools_eval.py
    [ -f "$eval_script" ] || { echo "test-app-tools: missing $eval_script" >&2; exit 1; }
    all=0
    models=()
    for arg in {{args}}; do
        case "$arg" in
            --all) all=1 ;;
            --help|-h) echo "Usage: just test-app-tools [--all] [model ...]"; exit 0 ;;
            *) models+=("$arg") ;;
        esac
    done
    if [ "${#models[@]}" -eq 0 ]; then
        mapfile -t models < <(python3 -I -c '
    import json, sys
    b = json.load(open(sys.argv[1]))
    keys = list(b["models"]) if sys.argv[2] == "1" else b["default_models"]
    print("\n".join(keys))
    ' "$baseline" "$all")
    fi
    pid=""
    log=""
    cleanup() {
        [ -z "${pid:-}" ] || { kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; pid=""; }
        [ -z "${log:-}" ] || rm -f "$log"
    }
    trap cleanup EXIT
    # 65536 is the smallest context step the setup offers (installer/core/context_plan.cpp, context_steps); the agent-sized
    # case (about 10k prompt tokens plus the answer budget) and a coding agent's first request must fit in it
    want_ctx="${TONA_APP_TOOLS_CTX:-65536}"
    out_dir=work/tmp/app-tools-eval
    mkdir -p "$out_dir"
    failed=0
    for m in "${models[@]}"; do
        gguf=$(python3 -I -c '
    import json, pathlib, sys
    b = json.load(open(sys.argv[1]))
    entry = b["models"].get(sys.argv[2])
    if not entry:
        sys.exit(f"test-app-tools: unknown model {sys.argv[2]!r} in {sys.argv[1]}")
    cands = entry["gguf_candidates"]
    for cand in cands:
        if pathlib.Path(cand).is_file():
            print(cand)
            sys.exit(0)
    sys.exit(f"test-app-tools: model {sys.argv[2]} not found (checked: {cands}); fetch with tools/get_model.py")
    ' "$baseline" "$m")
        # A model may need more than its weights to start (Qwen4 loads its drafter): the catalog names the file
        extra_text=$(python3 -I bench/agent/app_tools_launch.py "$m")
        extra=()
        [ -z "$extra_text" ] || mapfile -t extra <<<"$extra_text"
        p=$(just --justfile {{quote(justfile())}} _free-port)
        log="$out_dir/$m-server.log"
        out_json="$out_dir/$m.json"
        out_md="$out_dir/$m.md"
        echo "=== test-app-tools: $m ($gguf) on 127.0.0.1:$p ==="
        ( {{env}} exec {{limited}} TONA_DETERMINISTIC=1 {{build_dir}}/tona-server "$gguf" --port "$p" --ctx "$want_ctx" ${extra[@]+"${extra[@]}"} >"$log" 2>&1 ) &
        pid=$!
        end=$(( $(date +%s) + 600 ))
        until curl -sf -m 1 "http://127.0.0.1:$p/status" | grep -q '"ready":true'; do
            kill -0 "$pid" 2>/dev/null || { cat "$log"; echo "test-app-tools: server for $m ended before ready"; exit 1; }
            [ "$(date +%s)" -lt "$end" ] || { cat "$log"; echo "test-app-tools: server for $m not ready after 10 min"; exit 1; }
            sleep 1
        done
        python3 "$eval_script" --url "http://127.0.0.1:$p" --model "$m" --expect-ctx "$want_ctx" --out "$out_json" --md-out "$out_md"
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=""
        if ! python3 -I -c '
    import json, sys
    base = json.load(open(sys.argv[1]))["models"][sys.argv[2]]
    rep = json.load(open(sys.argv[3]))
    s = rep["summary"]
    passed, total = int(s["pass"]), int(s["total"])
    lang_slips = sum(1 for c in rep["cases"] if c.get("lang_retained") is False)
    leaks = int(s.get("raw_tool_leaks", 0))
    for c in rep["cases"]:
        for st in c.get("stages", []):
            d = str(st.get("detail", ""))
            if "raw_tool_leak" in d or "<tool_call>" in d or "<function=" in d:
                leaks += 1
    min_pass = base["min_pass"]
    max_slips = base["max_lang_slips"]
    max_leaks = base["max_raw_tool_leaks"]
    errs = []
    if passed < min_pass:
        errs.append(f"pass {passed}/{total} < min_pass {min_pass}")
    if lang_slips > max_slips:
        errs.append(f"lang_slips {lang_slips} > max {max_slips}")
    if leaks > max_leaks:
        errs.append(f"raw_tool_leaks {leaks} > max {max_leaks}")
    status = "FAIL" if errs else "PASS"
    print(f"app-tools gate [{status}] {sys.argv[2]}: pass={passed}/{total} (min {min_pass}), lang_slips={lang_slips}, raw_tool_leaks={leaks}")
    if errs:
        print("  regressions: " + "; ".join(errs), file=sys.stderr)
        sys.exit(1)
    ' "$baseline" "$m" "$out_json"; then
            failed=1
        fi
    done
    exit "$failed"

# Screenshots of every tona-app view at 1280 and 400 px into work/app-shots/ (the browser tests' fixture, any Linux, no GPU); DRAFT=<folder> puts the design draft's pictures beside them (docs/contribute/testing.md)
[group('app')]
app-shots *args:
    #!/usr/bin/env bash
    set -euo pipefail
    venv=work/venv-ui
    [ -x "$venv/bin/python" ] || python3 -m venv "$venv"
    "$venv/bin/pip" install -q --require-hashes -r app/uitest/requirements.txt
    scripts/go.sh -C app build -o ../work/uifixture ./cmd/uifixture
    python3 app/uitest/setup_browser.py
    draft=()
    [ -z "${DRAFT:-}" ] || draft=(--draft "$DRAFT")
    "$venv/bin/python" app/uitest/run.py --shots work/app-shots "${draft[@]}" {{args}}
    echo "pictures: work/app-shots/ ($(ls work/app-shots/*.png | wc -l) files)"

# Go tests of tona-app with the race detector, then the cross-compile check for every target system (CI job ubuntu-no-gpu runs it through just test)
[private]
_test-app:
    #!/usr/bin/env bash
    set -euo pipefail
    GOMAXPROCS=2 scripts/go.sh -C app test -race -count=1 ./...
    for t in linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64 windows/arm64; do
        GOOS=${t%/*} GOARCH=${t#*/} CGO_ENABLED=0 scripts/go.sh -C app build -trimpath -o /dev/null ./cmd/tona-app ./cmd/tona-agent
    done
    echo "tona-app: tests and cross-compile check ok"

# Go tests of tona-parse (its own module, cgo, native PDFium): vet, tests with the race detector, the sandbox tests against the built program, and the build of the systems without a sandbox
[private]
_test-parse:
    #!/usr/bin/env bash
    set -euo pipefail
    eval "$(scripts/pdfium.sh env)"
    lib=$(scripts/pdfium.sh)/lib
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    scripts/go.sh -C app/parse vet ./...
    GOMAXPROCS=2 scripts/go.sh -C app/parse test -race -count=1 ./...
    for t in linux/amd64 linux/arm64 darwin/amd64 darwin/arm64 windows/amd64 windows/arm64; do
        GOOS=${t%/*} GOARCH=${t#*/} CGO_ENABLED=0 scripts/go.sh -C app/parse build -trimpath -o /dev/null ./cmd/tona-parse
    done
    echo "tona-parse: tests and cross-compile check ok"

# Agent round through both APIs against a server of its own on a free port (never 8662, never the tona-server unit); stops it at the end
[private]
_api-test:
    #!/usr/bin/env bash
    set -euo pipefail
    p=$(just --justfile {{quote(justfile())}} _free-port)
    log=work/api-test-$p.log
    # the trap also covers a failed or interrupted run: no server is left on the GPU
    trap 'kill "${pid:-}" 2>/dev/null || true; wait "${pid:-}" 2>/dev/null || true; rm -f "$log"' EXIT
    # exec in a subshell: "source env.sh && server &" forks a subshell whose pid is $!, and the trap then kills only
    # that shell; the server lived on and held the GPU queue lock (#93)
    ( {{env}} exec {{limited}} TONA_EXPERT_PROFILE={{profile}} {{build_dir}}/tona-server {{model}} {{drafter}} --port "$p" --ctx 32768 >"$log" 2>&1 ) &
    pid=$!
    # 10 minutes: the limit of every wait in the project
    end=$(( $(date +%s) + 600 ))
    until curl -sf -m 1 "http://127.0.0.1:$p/status" | grep -q '"ready":true'; do
        kill -0 "$pid" 2>/dev/null || { cat "$log"; echo "api-test: server ended before it was ready"; exit 1; }
        [ "$(date +%s)" -lt "$end" ] || { cat "$log"; echo "api-test: server not ready after 10 min"; exit 1; }
        sleep 1
    done
    /usr/bin/python3 -I tools/server_smoke.py "http://127.0.0.1:$p"

# Compile databases for clang-tidy (configure only, no build)
[private]
_configure:
    {{env}} scripts/build-lock.sh {{build_dir}} cmake -S engine -B {{build_dir}} -G Ninja {{engine_flags}} >/dev/null
    {{env}} scripts/build-lock.sh {{installer_dir}} cmake -S installer -B {{installer_dir}} -G Ninja >/dev/null

# macOS: clang-tidy wheel for tools/gates/tidy.py in work/venv-tidy (Linux uses the ROCm toolchain's)
[private]
_tidy_venv:
    #!/usr/bin/env bash
    set -euo pipefail
    [ "$(uname -s)" = Darwin ] || exit 0
    venv=$(python3 -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' work/venv-tidy)
    req=tools/gates/requirements-tidy-macos.txt
    want=$(python3 -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' "$req")
    if [ "$(cat "$venv/requirements.sha256" 2>/dev/null)" != "$want" ]; then
        python3 -m venv --clear "$venv"
        "$venv/bin/pip" install -q --require-hashes -r "$req"
        echo "$want" > "$venv/requirements.sha256"
    fi

# Python tests of the gates and tools (no build needed)
[private]
_test-py:
    #!/usr/bin/env bash
    set -euo pipefail
    # work/ is a link to the shared folder in worktrees: resolve it, or the scripts in the venv would point into a worktree
    # that is deleted later. A venv whose scripts no longer start is built again.
    if [ "$(uname -s)" = Darwin ]; then  # BSD realpath has no -m; Python's resolves missing paths the same way
        venv=$(python3 -I -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' work/venv-test)
    else
        venv=$(realpath -m work/venv-test)
    fi
    # The stamp holds the hash of the requirements it was built from: a new pin rebuilds it too
    want=$(python3 -I -c 'import hashlib, sys; print(hashlib.sha256(open(sys.argv[1], "rb").read()).hexdigest())' tools/tests/requirements.txt)
    if ! "$venv/bin/pytest" --version >/dev/null 2>&1 || [ "$(cat "$venv/requirements.sha256" 2>/dev/null)" != "$want" ]; then
        python3 -m venv --clear "$venv"
        "$venv/bin/pip" install -q --require-hashes -r tools/tests/requirements.txt
        echo "$want" > "$venv/requirements.sha256"
    fi
    # A skip is green in pytest, so a test could stop running unseen (#1645). The reasons this job accepts stand here, next
    # to it; any other skip (a missing package, a tool CI has) fails the run. Not-built tools are no reason: this job
    # builds the CPU engine first. Other systems miss more tools, so they add theirs.
    expected=(
        "could not import 'torch'"
        "PowerShell \\(pwsh\\) is not installed"
        "needs the real model's header"
        "could not import 'cryptography"
        "tona-recall-probe is not built"
        "minisign not installed"
    )
    if [ "$(uname -s)" != Linux ]; then
        expected+=("flock" "Linux bash" "objcopy" "needs ps" "x86-64 only" "Windows" "shell script" "not installed in PATH"
                   "no cmake" "no c\\+\\+ compiler" "lizard is not installed" "cmake is not installed"
                   "needs gcc and readelf \\(binutils\\)" "Linux x86-64 CMake configure check"
                   "needs cmake, ninja and a C\\+\\+ compiler")
    fi
    skips=()
    for reason in "${expected[@]}"; do skips+=(--expected-skip "$reason"); done
    PATH="$venv/bin:$PATH" "$venv/bin/python" -m pytest -c pyproject.toml tools/tests "${skips[@]}"
    "$venv/bin/python" -m unittest discover -s bench/ocr

# Hints for the old names (issue #20); delete them after the next release

[private]
[no-exit-message]
check *args:
    @echo "renamed: use just lint" >&2; exit 1

[private]
[no-exit-message]
check-all *args:
    @echo "renamed: use just lint-all" >&2; exit 1

[private]
[no-exit-message]
test-cpu *args:
    @echo "renamed: just test runs the unit tests and everything else CI runs without GPU" >&2; exit 1

[private]
[no-exit-message]
test-py *args:
    @echo "renamed: just test runs the Python tests too" >&2; exit 1

[private]
[no-exit-message]
mini-check *args:
    @echo "renamed: just test runs the mini-model token check too" >&2; exit 1

[private]
[no-exit-message]
test-sanitize *args:
    @echo "renamed: use just sanitize" >&2; exit 1

[private]
[no-exit-message]
serve *args:
    @echo "renamed: use just run" >&2; exit 1

[private]
[no-exit-message]
top *args:
    @echo "renamed: use just tona" >&2; exit 1

[private]
[no-exit-message]
gen *args:
    @echo "renamed: use just ask" >&2; exit 1

[private]
[no-exit-message]
smoke *args:
    @echo "merged: just test-gpu runs the API test" >&2; exit 1

[private]
[no-exit-message]
uninstall-service *args:
    @echo "removed: use tona autostart off" >&2; exit 1
