# CUDA backend on native Windows: build, tests, server and first user-flow findings (RTX PRO 6000 Blackwell, `sm_120`)

Issue #128 (step 2). First run of the CUDA backend built natively on Windows (MSVC + nvcc) on a machine with a GPU. CI
([`engine-windows-cuda`](../../.github/workflows/tests.yml)) builds the same sources without a GPU; this file records what runs on a real
device and what a Windows user meets in the installer, the CLI and the app. Commit under test: `87d065e` of `feat/cuda-windows`.

## Plan (set by the task before the first run)

| Part | Scope | Expectation |
|---|---|---|
| Build | configure, build with CUDA 13.5.0 and MSVC 19.52 for `sm_120`, `tona-server`, `tona-check`, `tona`, tests | green as in CI; build time a few minutes (CI: about 10 minutes on 4 cores, here 16 threads) |
| Unit | `ctest -L unit` | all pass (CI: host planning tests only) |
| Device | `ctest -R cuda` on the GPU, the device must be named in the output | all pass |
| E2E | mini Coder model (random weights, `tools/make_mini_model.py --from-header`) with its MTP head, `tona-server --backend cuda`, OpenAI and Anthropic request | HTTP 200, 48 tokens; mini model says nothing about speed or quality |
| User flow | `tona setup --yes`, `doctor`, `status`, `start`, `stop`, `update --check`, `uninstall`; the app (`tona-app`) build, start, HTTP and one screenshot | unknown: first run; every failure is a finding, no product code is fixed on the machine |

Tooling active: none of `TONA_*` set (`hw_report`); no diagnostics, no profiler. Rule 2: this is a functional run (one pass each), no
speed claim; rates below are server log lines of a mini model and are not a benchmark.

## Test conditions

```
### Test conditions

- CPU: AMD EPYC 9354 32-Core Processor, 8 cores / 16 threads
- GPU: NVIDIA RTX PRO 6000 Blackwell Server Edition, 95.6 GiB VRAM, 0.44 GiB held by others before the run, 0 % busy before the run
- RAM: 136.8 GiB, 128.6 GiB available before the run
- OS: Windows 10, kernel 10.0.19045 (AMD64)
- Driver and toolkit: cuda 13.2, NVIDIA driver 595.97
- TONA_* variables: none set
- Load average (1, 5, 15 min): 0.0, 0.0, 0.0
- CPU use by other programs over 0.5 s: 9.8 % of all threads
- Commit: unknown (the checkout is owned by another account, git refused to read it; the commit is `87d065e`, logged by the build script)
```

`quiet_check`: taken once, after the run: warning, other programs use 6.7 % of all CPU threads. No check before the run. The machine is
a remote Windows box without an interactive session; the numbers below are functional, so this does not change a decision.
The device query of the run: `device 0: NVIDIA RTX PRO 6000 Blackwell Server Edition sm_120, 188 SMs, 95.6 GiB, driver api 13020, runtime 13020`.

## Toolchain on the machine (what the install guide must say)

| Part | How it was installed | Check |
|---|---|---|
| Visual Studio 2026 Build Tools (18.x, MSVC 19.52) | Microsoft bootstrapper, workload `VC.Tools.x86.x64` | `vswhere`, `vcvars64.bat` present |
| CUDA 13.5.0 | assembled from NVIDIA redistributable archives (nvcc, nvvm, cudart, cccl, crt, profiler_api), sha256 pinned | `nvcc` reports 13.5.37; configure: "CUDA compiler identification is NVIDIA 13.5.37 with host compiler MSVC 19.52" |
| Python 3.12 | installer | `python.exe` runs `make_mini_model.py` |
| OpenSSL 3.x | **vcpkg** (tag `2026.10.16`, `vcpkg install openssl:x64-windows`, 6 minutes), root `installed\x64-windows`; configure gets `-DOPENSSL_ROOT_DIR=<that folder>`, its `bin` on `PATH` | `include\openssl\ssl.h`, `lib\libcrypto.lib`, `lib\libssl.lib` exist |
| Go 1.27.4 | `go1.27.4.windows-amd64.zip` from go.dev, sha256 `178ab98950ac69ab25069307dc6ade79f3816e414cce95b4da166a115cde1e7e` (go.dev's own listing) | `go version go1.27.4 windows/amd64` |

Why vcpkg: the Windows OpenSSL installer of the distributor linked in the first attempt returns 404 for every 3.x release (only
4.1.0 is online), and its download ran at 40 KB/s here (13 MB in 5 minutes of 326 MB). `winget`-style silent steps logged "exit 0"
and installed nothing; every install was verified by its files afterwards.

## Results

| Step | Result | Time |
|---|---|---|
| configure (Ninja, Release, `-DTONA_BACKEND_CUDA=ON -DTONA_CUDA_ARCHS=120`) | "Build files have been written" | 49 s |
| build (`cmake --build`, all targets) | exit 0 | 276 s |
| `ctest -L unit` | `100% tests passed, 0 tests failed out of 89` | 90.8 s |
| `ctest -R cuda` | `100% tests passed, 0 tests failed out of 5`: `cuda_plan` 0.01 s, `cuda_gemm_rows` 0.43 s, `cuda_lilicorr` 0.26 s, `cuda_matvec` 5.39 s, `cuda_moe_tc_types` 0.02 s | 6.45 s |
| `cuda_gemm_rows` (verbose) | `0 values differ between whole and cut, worst |d| against double 1.311e-06` | |
| `cuda_lilicorr` (verbose) | `ok`, with `WARNING: 1 NaN value(s) in LiLiCorr logits, slot 1` and the same for the CUDA logits: expected, `test_f32_and_nan` injects a quiet NaN to check the NaN cleaning (`test_cuda_lilicorr.cu`) | |
| mini model | `mini.gguf` 153.4 MB, `mini-mtp.gguf` 30.8 MB | 9 s |
| `tona-server --backend cuda --ctx 4096 --mtp` | `/status` ready after 0.7 s; "loaded in 0.5 s: context 4096 (KV int8 0.04 GB in VRAM), VRAM 0.26 GB, 64 expert slots per layer" | |
| OpenAI `/v1/chat/completions`, 3 requests (max_tokens 48) | HTTP 200 each; 220 ms (19 prompt tokens computed), 142 ms, 114 ms (19 reused); server decode 417 / 499 / 500 tok/s (mini model, 1 slot, 1.00 tokens per pass: the random drafter accepts nothing) | |
| Anthropic `/v1/messages`, 2 requests | HTTP 200 each; `usage` 19 input / 48 output tokens, then 0 input / 19 cache-read / 48 output; 247 ms and 198 ms; `stop_reason` `max_tokens` | |
| without `--mtp` | `Error: a qwen4exp model needs one of --dflash and --mtp`: intended | |
| Hugging Face download | 907,543,008 bytes in 39.94 s = 22.7 MB/s (182 Mbit/s), one 60 s limited request of a public file | |

The mini model has random weights: its text is noise by design. This run proves that the CUDA backend loads, plans, launches kernels and
answers on a Windows driver (WDDM, display-less data-centre card); it does not measure speed.

## Findings of the user flow (each is a finding; nothing was fixed on the machine)

Commands ran as a service account from the build folder `C:\w63\b` (home: the account's profile folder), which is the layout a developer
who built from source has. The checkout is `C:\w63\tona`.

1. **`tona --version` names the wrong platform.** Command: `tona.exe --version`. Output: `tona dev linux-x86_64-gfx1200 hip-gfx1200`.
   Expected: `windows-x86_64-cuda-sm120` (or the platform the binary was built for).
2. **Setup detects "Backend: none for this hardware" on a CUDA machine.** Command: `tona setup --print`, `--dry-run`, `--json`
   (`exit_code` 3, `backend` empty). Output: `Backend: none for this hardware`, `VRAM limit 0 GB`. Expected: backend `cuda`, a model the
   backend runs, a plan that can proceed (exit 0).
3. **Wrong hardware class.** Same commands. Output: `Class: PC, 16 GB VRAM, 64 GB RAM`; real machine: 102.6 GB VRAM, 146.9 GB RAM.
   Expected: the class from the detected memory (here none of the PC classes: a 96 GB card), or an explicit "not listed" with the nearest.
4. **GPU line.** Output: `GPU: NVIDIA NVIDIA RTX PRO 6000 Blackwell Server Edition [10de:0000]`. Expected: vendor once, a real
   PCI device id (here `0000`).
5. **A plan for a model that cannot run.** The plan offers `coder-iq1_m` (62.5 GB download) although no backend was found; `setup --yes` then
   prints the plan and ends with `Aborted: fix the errors above first, then run again.` (exit not captured). Expected: the error
   first, before the download size and licence lines, or no model offer.
6. **Linux install hint on Windows.** Output: `missing claude  Claude Code, ... -> curl -fsSL https://claude.ai/install.sh | bash`.
   Expected: the Windows way, or no command.
7. **Download estimate.** `≈ 1 h 23 min at an assumed 100 Mbit/s`; measured 182 Mbit/s on this machine (62.5 GB: about 46 minutes).
   Minor: the estimate could be taken from a short measurement before the download.
8. **`tona doctor` messages are Linux-shaped.** Output: `warn  binaries  C:\...\tona/current/bin/tona-server  -> tona setup` (mixed
   `\` and `/`, no `.exe`); `ok  unit  no systemd`; `warn  key  ~/.config/tona/api-key` (a Windows user has no `~/.config`; the
   settings folder on Windows is `%LOCALAPPDATA%`). Expected: paths and wording of the platform.
9. **`tona start`, `stop`, `update --check`, `uninstall --yes` in a build folder.** All four print the same line: `tona: neither a
   checkout nor a release installation (no justfile and engine/ above the program, no versions/ in <profile>\AppData\Local/tona); run
   tona setup`. `tona.exe` in `C:\w63\b` is not in an `engine/` folder with a `justfile` above it, so a build with another build
   directory is not recognised as a checkout. Expected: a build directory outside the tree finds the checkout (or the message says
   how to point at it); and for a Windows release the guide names the install path. No release installation exists for Windows, so
   `start`, `stop`, `update`, `uninstall` were not run on a real install.
10. **`tona status` on a stopped server.** Output: `Server: not running (http://127.0.0.1:8662)` then `Error: Connection timed out`, 1.1 s.
    Expected: no "timed out" error when the port refuses at once (it printed "not running" correctly; the second line is noise).
11. **`scripts/go.sh` does not run on Windows** (`unsupported system`), and `toolchain/go.toml` has no `windows-amd64` archive hash.
    Expected: a PowerShell counterpart or the pinned Windows archive (the hash above is go.dev's for 1.27.4).
12. **`go test ./...` in `app/` on Windows: 4 of 11 packages fail** (`go build` of `tona-app` itself: exit 0, 25 s, 12.6 MB).
    a. `internal/agent` `TestHistoryIsBoundedAndStartsWithAUserTurn`: `run_test.go:414: history file: &{y.json ...` (the check on the
       history file fails).
    b. `internal/notes` `TestRenameCaseOnlyAndSameName`: `store_test.go:250: case-only rename: name already taken` (NTFS is case-insensitive;
       a case-only rename must work on it).
    c. `internal/parseclient` (4 tests): `exec: "C:\\Windows\\SystemTemp\\...\\001/tona-parse": executable file not found in %PATH%`
       (the test builds a file without `.exe`, mixed separators).
    d. `web` `TestFontsAreThePinnedFiles`: `fonts/OFL-SchibstedGrotesk.txt: sha256 18852241..., want 3b4f3063...` and the same for
       `OFL-JetBrainsMono.txt`: **a property of this machine's Git setting, not of the product**: the system-wide Git setting
       `core.autocrlf=true` converted the line ends of the checked-out text files; the hashes are of the CRLF files. The checkout
       must not convert them (`.gitattributes` with `-text` for `app/web/fonts/*.txt` would pin it).
13. **`tona-app` over HTTP** (port 18467, no engine running): `GET /` 200 (13,434 bytes); `GET /api/session` without cookie 401
    `signed_out`; `POST /api/session` without an `Origin` header 403 `missing origin`; with `X-Tona-App: 1` and `Origin`: 204;
    then `/api/chats` 200 `{"chats":[]}`, `/api/notes` 200 `{"skipped":[],"tree":[]}`, `/api/engine` 200
    `{"control":false,"status":{"running":false,"loading":false},"url":"http://127.0.0.1:8662"}`; `GET /api/search?q=test` 404
    `No such API route.` (this branch has no search route). Every API call without `X-Tona-App` answers 403 `missing X-Tona-App header`.
    Expected and by design; recorded so the next run does not read them as failures.
14. **Browser screenshot** of the page (1280 x 800, the browser that ships with Windows in headless mode, `--virtual-time-budget`):
    the page renders: the tabs, the banner "The Tona engine is not running. Start it with: tona start", the canvas column, the message
    box. Copied to the PC as `tona-app-windows-edge.png` (not in the repository).

## What is not covered

Not run: a real model (the 62.5 GB Coder download is blocked by finding 2); `tona start` and chat through `tona-app` with an engine;
a release installation (`tona-install` is not built for Windows); TDR behaviour under a long kernel (the mini model's kernels are
milliseconds); CUDA 13.4.x and 13.2.2 with this GPU; a second driver.

## Decision

The Windows CUDA build is verified on a real GPU at the device-test level and answers both APIs. The user flow (findings 1 to 12) is not
ready for a Windows CUDA user; the findings are the work list for the Windows installer and CLI. `docs/use/windows.md` gets the vcpkg
OpenSSL route (#140) and the verified toolchain rows above.
