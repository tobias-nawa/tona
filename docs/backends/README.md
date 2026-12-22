# Contributing a backend

Interface and rules. Phases for a new GPU backend: [blueprint.md](blueprint.md). AMD RX 9060 XT hardware profile:
[hip-rx9060xt.md](hip-rx9060xt.md). A backend computes the whole forward pass with its own kernels and
expert strategy; the rest is shared.

## Ground rules

1. **No supported backend gets worse**; each backend optimizes for its own hardware without compromising others.
2. **One call, one whole pass**: no single ops (matmul, attention) in the interface.
3. **Measure, do not guess**: several runs with spread, one file per run under `research/measurements/`.

## Split

| Shared | Per backend |
|---|---|
| `gguf/`, `models/`: GGUF loader, tokenizer, quant formats, model modules | forward pass and prefill |
| `server/`: API, chat template, generator, planner, prompt cache, sampling, speculation | drafts (MTP head, DFlash) |
| `models/<arch>/ref/`: f32 reference | state, slots, checkpoints |
| `tools/`, `scripts/`, benchmarks | memory plan, expert cache, kernels |

Interface: `engine/core/backend.h` (`tona::backend::Backend`). Existing GPU backends: `engine/backends/hip/`,
`engine/backends/cuda/`, `engine/backends/metal/`. New backends: `engine/backends/<name>/`, one library each.

## Selection

One binary, backend chosen at start.

- **Registry** (`engine/core/registry.h`): `main` calls `register_builtin()`, which CMake generates from the backends
  the build links (`engine/backends/register_all.cpp.in`); each backend registers its own entry. `tona-server --backend
  NAME|auto` (or `TONA_BACKEND`); each backend has a probe saying whether the machine can run it and why not (HIP: access
  to `/dev/kfd` and a GPU of the build's targets in the KFD topology). Options: `backend::CreateOptions` (`engine/core/options.h`).
- **Architectures and weight types:** an entry declares its architectures, per architecture the ggml weight types it has
  kernels for, and its tier (`ArchSupport`). `auto` takes, of the backends whose probe passes and which list the
  architecture, the one with the best tier for it, then the first in `engine/backends/auto_order.txt`; the registration
  order never decides. Before `create` the registry names the first tensor without a kernel ("blk.1.ffn_up_exps.weight is
  IQ2_XXS; hip-gfx1200 has no kernel for it for nemotron_h_moe"); embedding tables are not checked. `tona-server
  --list-backends` prints the matrix. A new quant type is declared in the same change as its kernel.
- **Linked statically:** `hip` on Linux (ROCm toolchain; `hip-gfx1200` is kept as a selection alias), `metal` on macOS
  (`-DTONA_BACKEND_METAL=ON`), `cuda` on Linux and Windows (`-DTONA_BACKEND_CUDA=ON`), and `cpu` on every platform
  (tests only). `dlopen` comes with the first optional backend (planned: one exported C symbol per library, an exactly
  matching build id, `tona_model`/`tona_cpu` shared).

Virtual calls cost about 30 per pass of 20-60 ms: not measurable.

## The `cpu` backend

`engine/backends/cpu/`: the interface on top of the CPU reference (`cpu/ref.h`), registered on every platform, never taken
by `auto` (`--backend cpu`). It computes every supported architecture, one token after the other, without a
drafter. Its purpose is the whole path without a GPU: `tools/cpu_backend_check.py` (tokens and logits against the
reference, bit-identical passes of any width) and `tools/e2e_cpu.py` (install, start, chat, stop, uninstall on Linux,
macOS and Windows; CI jobs `e2e-cpu`, `engine-macos`, `engine-windows`). Speed is not a goal.

## Interface contract

Except `info()` right after loading, all calls come from one worker thread; no locks.

### Pass

1. `forward(tokens, nb)`: nb tokens (1 <= nb <= `BMAX` = 8) from `pos()` of the active slot; logits `[nb][vocab]` valid
   until the next call.
2. Exactly one `commit(m)`, 1 <= m <= nb: the first m tokens are accepted, the state is as if only they had run.
3. `forward_multi(slots, n, k, tok)`: one pass over k slots; then per slot `use_slot(s)` and `commit(m)`.

### Prompt

`prefill(tokens, n, nll)` from `pos()` (with `nll`: -log p per token). `prefill_chunk()` > 0: own chunked prefill; 0: the
generator uses `forward`.

### Slots

`seqs()` conversations (up to `SMAX` = 4), each with its own state; `use_slot(s)` selects the active one.

### State

- `save_state()` / `load_state()` / `has_state()`: one checkpoint per slot; `snap_tokens()`, `snap_tokens_of(slot)` say how
  far it reaches. `save_state` before `commit` is an error.
- `stash(HostSnap&)` / `unstash`: checkpoint to RAM and back (`HostSnap` content is the backend's); `snap_fits` checks a
  stored state.
- `reset()` to position 0; `recover()` after an exception in a pass.

### Drafts (optional)

`has_mtp()` (false without an MTP head; the generator asks first); DFlash only if loaded; what a backend cannot do
throws.

### Counters and information

`info()`: name (`"hip-gfx1200"`), memory and split, for `/status` and the log. `stats()`: unused fields stay 0.

### Bit-identity

With `TONA_DETERMINISTIC=1` every pass width computes bit-identically (alone, with drafts or beside another
conversation). Without it a backend may round wide passes differently; quality is then measured.

## Checks

1. **Correctness:** `tona-hip-gen MODEL.gguf "PROMPT" --check N` compares the first N steps' logits with `cpu/ref_*.cpp`.
2. **Quality over long texts:** `tona-hip-gen --multi-check` with `TONA_MULTI_DUMP=FILE`, 10,000 tokens each of code and
   shell, then `scripts/nll-compare.py REFERENCE.txt VARIANT.txt` (method `research/measurements/2026-10-26-oea.md`;
   for long-context changes also the teacher-forced tail at 32K, `2026-10-29-indexcache.md`). Report KL and top-1.
   Rule on the 95% interval of the mean Δ(-log p), per text:
   - upper end below 0.01 nats: pass;
   - mean below 0.01, upper end at or above: undecided; more tokens or the task benchmark (`bench/threshold/`);
   - mean at or above 0.01 nats: fail.

   Calibration: `research/measurements/2026-10-30-threshold-main.md`. A new kind of change (context extension,
   lower-precision attention, merged selections) also runs the task benchmark once.
3. **Tasks:** `scripts/bench-effort.py medium` (23 tasks; finds gross failures only, the reference varies by 1-2 of 46).
4. **Speed:** `scripts/bench-set.py` (one conversation) and `scripts/bench-parallel.py URL 2`, several runs, alternating
   with the comparison version; name every rate (decode or prefill).
5. **Supported backends unchanged:** `bench-set` on each affected profile before and after any shared change: same tokens, speed within
   spread.
6. **Register spills:** the unit test `hip_kernel_spills` (every HIP build, Linux and Windows) runs
   `scripts/kernel-regs.py --check BUILD_DIR ARCH...` over the product objects of that build and its architectures
   (`TONA_HIP_ARCHS`; the release builds `gfx1101;gfx1200;gfx1201`). It lists every spilling kernel and fails when one
   spills more than the `spill-limit` comment next to the kernel allows (default zero, reason required). Each compiler
   is held to its own result: the ROCm 7.2.1 compiler spills kernels that the Linux compiler does not.

`tona-server`, `tona-gen` (greedy generation) and `tona-check` (any backend against `cpu/ref_*.cpp`) select through the
registry; `tona-hip-gen` and the other `tona-hip-*` tools run the HIP backend only.

## Tiers

Evidence (goldens, quality check, benchmarks) is per model: a pull request names the model(s) it measured, the rest are
"not measured" and can be taken over in the issue.

- **Supported:** maintainers own the hardware (or a named maintainer provides public CI on their
  hardware); release-blocking for supported profiles with maintainer hardware or public CI; all gates, goldens and benchmarks pass.
- **Experimental:** a named maintainer and docs, off by default (build option), no release guarantee; removed without a
  maintainer.
- **Not supported:** no GPU backend for this hardware yet.

### Hosted CI and per-profile hardware checks

Pull requests merge on hosted GitHub checks (`check-ok`, `tests-ok`, `pr-meta-ok`) without blocking on local GPUs.
Each supported backend has hosted build and unit test coverage in `.github/workflows/tests.yml`, paired with
per-profile `hw/<profile>` commit statuses verified on real hardware before a stable release:

| Backend | Profiles | Hosted CI (`tests.yml`) | Hardware status (`scripts/gpu-status.sh`) |
|---|---|---|---|
| CPU reference | - | `engine-cpu-tests`, `mini-tokens`, `e2e-cpu`, `engine-sanitizers`, `ubuntu-no-gpu`, `coverage` | - |
| Apple Metal | `metal-m1max` | `engine-macos` (macOS 15 ARM64: compiles Metal kernels, runs unit tests and `e2e-cpu`) | `hw/metal-m1max` |
| NVIDIA CUDA | `cuda-sm89`, `cuda-sm120` | `engine-windows-cuda` (pinned CUDA 13.5.0 redist + MSVC: compiles `sm_89`/`sm_120`, runs unit tests) and `release-build-windows` | `hw/cuda-sm89`, `hw/cuda-sm120` |
| AMD HIP | `hip-gfx1200` | `engine-cpu-tests` (HIP host unit tests) and `ubuntu-no-gpu` (pinned ROCm 10.1 wheels via `scripts/setup.sh --no-gpu` + ROCm `clang-tidy` on changed C++/HIP files) | `hw/hip-gfx1200` |

Full HIP device linking runs in `.github/workflows/release.yml` (`build`) rather than on every pull request in
`tests.yml`, because unpacking ~7 GB of ROCm wheels and compiling device objects needs ~15 GB of disk space and
15+ minutes on GitHub Ubuntu runners.

- **Per-profile status posting:** run `scripts/gpu-status.sh --profile <profile> --head <sha> --post` on the target
  machine (for example `--profile hip-gfx1200`, `--profile cuda-sm89`, `--profile cuda-sm120`, or `--profile metal-m1max`).
  `tools/select_checks.py` maps changed paths to affected `hw/<profile>` contexts and names a counter-candidate profile
  when shared code (`engine/core/`, `engine/models/`, `engine/cpu/`, `engine/gguf/`, `engine/base/`, `engine/server/`) changes.
- **Non-blocking hardware workflow:** `.github/workflows/hw-checks.yml` runs on `workflow_dispatch` (with a profile
  selector), nightly (`schedule`), or when a pull request gets the `hw-check` label. It summarizes recorded `hw/<profile>`
  statuses and runs hosted CPU and Metal smoke checks without blocking pull request merges.
- **Release gate:** `.github/workflows/release.yml` (`hw-preflight`) checks that all tier-1 `hw/<profile>` statuses are
  green and `BENCHMARKS.md` is present before starting multi-platform release builds. Release candidates (`vX.Y.Z-rc.N`)
  warn instead of failing. Maintainers can bypass the gate in an emergency with `workflow_dispatch` (`skip_hw_gate=true`
  on a `vX.Y.Z` tag ref) or repository variable `TONA_RELEASE_SKIP_HW_GATE=true`.

### Time limits

Procedure: [maintainer.md](../maintain/maintainer.md#4-backend-contribution). An experimental backend never blocks a release.

| Step | Limit |
|---|---|
| Experimental to supported | 3 weeks stable, public CI on the owner's hardware, checks above passed, and a second person who can build it or a public CI job that builds and tests the documented steps on a GitHub-hosted runner of that platform |
| Owner counts as active | a commit, review or reply in the last 90 days, and CI green |
| Reply to a mention | 14 days |
| No reply in 14 days and no activity for 90 days | marked `orphaned` and announced |
| `orphaned` for 60 days without a new owner | demoted or removed in one PR; the code stays in history |
