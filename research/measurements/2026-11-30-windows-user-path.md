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
