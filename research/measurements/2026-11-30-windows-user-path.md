# Windows user path: setup, start, stop, update check, uninstall and a chat with a real model (RTX PRO 6000 Blackwell, `sm_120`)

Issue #142, findings 1 to 10. Follows `2026-11-30-cuda-windows-rtxpro6000.md`, which found them.

## Plan (written before the first run)

| Part | Scope | Expectation |
|---|---|---|
| Build | `feat/cuda-windows` plus the branch `fix/windows-user-path`, incremental, MSVC and CUDA 13.5 | green; installer and client unit tests pass (`ctest -L unit`) |
| Setup | `tona setup --print` and `--yes` against a staged release layout (`versions\<v>\bin`, junction `current`) | backend `cuda`, class "nearest: PC, 16 GB VRAM, 64 GB RAM", exit 0, one GPU line without a doubled vendor and with the PCI id |
| Model | the Coder IQ1_M (62.5 GB, two files) | download at about 22.7 MB/s measured before (about 46 min), SHA-256 verified |
| Start and chat | `tona start`, `status`, OpenAI and Anthropic request through the installed server | HTTP 200 and sensible text; a functional run, no speed claim |
| Lifecycle | `stop`, `status` (no error line), `update --check`, `autostart`, `uninstall --yes` | each prints what it did; files and the Run value gone afterwards |

Tooling active: none of the `TONA_*` diagnostics. Rule 2: this is a functional run (one pass each); rates in server log lines
are not a benchmark. The commands run as a service account (`SYSTEM`) from a scheduled task with `LOCALAPPDATA` and
`USERPROFILE` set to folders of the test, so the layout under test is the layout of a user.

## Setup of the run

Branch `fix/windows-user-path` (commits of #142) on the Windows CUDA build of `feat/cuda-windows`; MSVC 14.52, CUDA 13.5.0,
OpenSSL 3 (vcpkg). `%LOCALAPPDATA%` and `%USERPROFILE%` of the test pointed to a folder of the test, so the layout is that of a
user: `%LOCALAPPDATA%\tona\{versions\0.0.0\bin, current (junction), models, config, state}`. There is no signed Windows release, so
the release step of `tona setup` was replaced by staging `versions\0.0.0\bin` (`tona.exe`, `tona-server.exe`, the OpenSSL DLLs,
`cudart64_13.dll`, `cublasLt64_13.dll` of NVIDIA's redistributable archive `libcublas` 13.10.0.20, sha256 checked) and the junction;
`setup` reports that step "already done". Commands ran from a one-shot scheduled task as the system account (no logged-on
session needed). The Coder IQ1_M files were downloaded with a resumable `curl` (22.7 MB/s measured earlier) into a folder and
given to `tona setup --model-from`, which verified the pinned size and SHA-256 and linked them; the 4.1 GB MTP head was fetched
by `tona setup` itself over HTTPS (its own downloader, SHA-256 verified).

## Results

| Step | Result |
|---|---|
| `tona --version` | `tona 0.0.0 windows-x86_64-cuda cuda` |
| `tona setup --print --release` | exit 0; GPU line `NVIDIA RTX PRO 6000 Blackwell Server Edition [10de:2bb5] sm120`; backend "NVIDIA CUDA"; class "PC, 16 GB VRAM, 64 GB RAM (nearest class; this PC has 103 GB VRAM, 147 GB RAM)"; the Claude Code hint is `irm https://claude.ai/install.ps1 \| iex` |
| `tona setup --yes --release --task coding --model-from <dir> --updates off` | exit 0; Coder verified and linked, MTP head downloaded and verified, profile, key, `tona.conf` written |
| `tona start` | `started on port 8662`; the server lives on after the task that started it ended; log: `loaded in 15.4 s: context 262144 (KV int8 14.40 GB in VRAM), VRAM 49.19 GB, 256 expert slots per layer` |
| `tona status` | `Server: running`, model name; stopped: `Server: not running`, exit 3, no error line (finding 10) |
| OpenAI `/v1/chat/completions` with the key | HTTP 200, a correct Fibonacci function (99 tokens) |
| Anthropic `/v1/messages` with the key | HTTP 200, one correct sentence on hash maps (45 tokens), `stop_reason` `end_turn` |
| request without the key | HTTP 401 |
| `tona stop`, `tona restart` | `stopped`; after stop `status` says not running at once; `restart` starts again; no `tona` or `tona-server` process of the test is left |
| `tona autostart on`, `status`, `off` | value `Tona` in the Run key set and removed |
| `tona update --check` | `manifest rejected: bin/tona-server.exe is missing for windows-x86_64-cuda` (the published manifest has no Windows files) |
| `tona uninstall --yes` | settings and state removed, models kept, no process left; the files of the running `tona.exe` stayed: the detached `cmd` got its switches quoted and failed. Fixed afterwards (`2673abe9`, bare `/S /C`); **not re-run on the machine** |
| Windows unit tests (`ctest -L unit`, engine project) | first run of the branch: 10 of 90 failed (platform fixtures, `quote()` used in config files, test homes); after the fixes the 8 affected tests pass (`update_manifest`, `update_script_service`, `update_install`, `update_updater`, `update_cmd`, `tona_main`, `client_stub`, `background`); the full `-L unit` run of the final merged state was not repeated |

The text of the chats is the model's answer; the decode rates in the server log (about 120 to 225 tok/s with MTP on this card) come
from two single requests and are not a benchmark.

## Findings of this run

1. The release workflow for Windows does not exist: no signed manifest names a Windows platform, so `tona update` and the first
   `tona setup` without staging cannot fetch a release (`docs/use/windows.md`, "Install and run").
2. Finding 7 of #142 (download estimate assumes 100 Mbit/s) is not changed.
3. `tona.exe` of an install cannot delete itself: uninstall leaves the files of the running program to a detached `cmd`.

## Open (the machine was shut down; to do next)

1. Re-run the round (stage, `setup --yes --model-from`, `start`, two chats, `stop`, `restart`, `uninstall --yes`) on the final branch and
   check that the folder `versions\` is gone a few seconds after `uninstall`.
2. `ctest -L unit` of the whole engine project on the final merged state (merge of `origin/main` at `c68c52d0`).
3. `python tools\hw_report.py` and `python tools\quiet_check.py` before and after, into this file (not taken in this run).
4. Unregister the tasks `w73-*` and delete `C:\w73` (about 60 GB of model files) when the machine is needed again.
5. Linux: `just test` of the branch (queued behind speed jobs; the installer project compiled once and showed one error in the new
   test, fixed).
6. Finding 7 (download estimate) and a PATH step for Windows; a Windows release workflow with a signed manifest.
