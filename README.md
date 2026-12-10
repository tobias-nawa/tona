<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/brand/tona-logo-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="docs/brand/tona-logo-light.svg">
  <img alt="tona" src="docs/brand/tona-logo-light.svg" width="260">
</picture>

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tobias-nawa/tona)](https://github.com/tobias-nawa/tona/releases/latest)
[![CI](https://github.com/tobias-nawa/tona/actions/workflows/check.yml/badge.svg?branch=main)](https://github.com/tobias-nawa/tona/actions/workflows/check.yml?query=branch%3Amain)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/tobias-nawa/tona/badge)](https://scorecard.dev/viewer/?uri=github.com/tobias-nawa/tona)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/17556/badge)](https://www.bestpractices.dev/projects/17556)
[![Sponsor](https://img.shields.io/badge/Sponsor-GitHub-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/tobias-nawa)

Local AI assistant and coding engine for PC, Mac, iOS, and Android.

Runs 30B-70B models starting from 8 GB GPUs and 16 GB Macs (up to 494 tok/s decode on RTX 5090). Includes a local desktop and mobile workspace for chat, notes, documents, tasks, speech-to-text, encrypted backups, and background jobs, plus direct launch for Claude Code, OpenCode, Junie, and Pi.

![tona coding engine, desktop app, and mobile app](docs/images/tona-hero-triptych.png)

| Coding engine | Desktop app | iOS and Android |
|---|---|---|
| Drop-in OpenAI and Anthropic local API | Local chat, Canvas widgets, Markdown notes, and EN/DE UI | Native iOS/iPadOS and Android apps with persistent QR device pairing |
| Direct launch for Claude Code, OpenCode, Junie, and Pi | Document management, local OCR, todos, and knowledge graph | Offline-first sync for notes and todos, voice dictation, and camera scan |
| Shared prompt caches, zero-wait compaction, desktop protection | Offline speech-to-text (57x real-time on CPU), encrypted backup, and background jobs | Same chats, Canvas, documents, and reminders over LAN or HTTPS |

## App

One local workspace for chat, Markdown notes, documents, todos, and audio transcripts. Launch with `tona app` (native desktop window or `tona app --browser`, light and dark themes, English and German UI; [desktop app details](app/README.md)).

- Chat and Canvas: local answers with 4-level thinking effort, model switching, inline citations, charts, and calculators.
- Notes and documents: plain Markdown notes with version history, AI document management (auto-filing into folders, key field extraction, local OCR, file versioning, built-in viewer), and local search.
- Todos, knowledge graph, and background jobs: unified workspace tasks, local entity graph across notes and files, recurring reminders, and unattended folder jobs (`tona-agent`, ~15 MB idle RAM with no GPU loaded).
- Workspace backup: consistent workspace snapshots as `.zip` or AES-256-GCM encrypted `.tona-backup` archives with verification and one-step restore.
- Offline audio: dictation, transcription, and speaker diarization (`tona transcribe`, down to 2.56% WER on CPU).
- Mobile companion apps (iOS/iPadOS and Android): native phone and tablet apps with persistent QR device pairing, per-device revocation, offline-first delta sync for notes and todos, voice dictation, and camera document scanning ([mobile guide](mobile/README.md)).

## Install

Linux (AMD Radeon or NVIDIA GeForce) and macOS (Apple Silicon):

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Windows (NVIDIA RTX 30 / 40 / 50 series or AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700, PowerShell):

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

Android companion app: download `tona-<version>-android-universal.apk` from `mobile-v*` [GitHub Releases](https://github.com/tobias-nawa/tona/releases) ([mobile guide](mobile/README.md)).

### WSL2 (Experimental)

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh -s -- --wsl
```

See [install guide](docs/install.md#windows-subsystem-for-linux-wsl2-experimental) and [WSL2 guide](docs/use/wsl.md) for prerequisites (`/dev/dxg`, Windows GPU driver) and limits.

[Install and build from source](docs/install.md) · [Setup guide](docs/use/installer.md)

## Features

- 30B-70B on your GPU or Mac: runs large models starting from 8 GB GPUs and 16 GB Macs, up to 494 tok/s decode on RTX 5090.
- Zero-wait compaction (Lookback): summarizes long coding sessions in the background with no pause, keeps the prompt cache hot, and remembers decisions and reversals.
- Desktop protection: automatically gives back GPU memory and RAM under load so your browser, IDE, builds, and desktop stay smooth while models run.
- Multi-agent coding out of the box: run `tona claude`, `opencode`, `junie`, and `pi` in parallel with shared prompt caches so agents never wait on each other.

## Hardware

| Platform | GPU backend | Minimum memory | Notes |
|---|---|---|---|
| Linux & Windows (AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700) | AMD ROCm/HIP | 8–16 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-amd), [Windows](docs/use/windows.md) |
| Linux & Windows (NVIDIA RTX 30 / 40 / 50 series) | NVIDIA CUDA | 8–32 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-nvidia), [Windows](docs/use/windows.md) |
| macOS (Apple Silicon M1–M5) | Apple Metal | 16 GB+ unified memory | [macOS guide](docs/use/macos.md) |

Other hardware: tell your coding agent "optimize Tona for my hardware" ([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

## Use

| Command | Does |
|---|---|
| `tona` | open the control center (starts setup on first run) |
| `tona app` | open the local workspace app in a native window (`--browser`, `--lan`, `--server-only`, `--no-open`, `url`) |
| `tona api` | print OpenAI and Anthropic API endpoints (`http://127.0.0.1:8662`) and masked key (`--show-key`) |
| `tona setup` | run the guided two-step setup again (languages, coding, models, options) |
| `tona start` / `stop` / `restart` | start, stop, or restart the local server |
| `tona status` / `doctor` | server status and system checks |
| `tona models` / `models get` / `use` | list, download, or switch models |
| `tona config` / `licence` / `accept` | settings and model licenses |
| `tona transcribe <file>` | transcribe audio to text locally (`--format`, `--language`, `--diarize`, `--out`) |
| `tona ocr <file>` | run local OCR on an image or PDF (`--format markdown\|text\|json\|doclang`, `--out`, `--model`) |
| `tona cache clear` / `status` | inspect or clear Lookback's local session summary cache |
| `tona claude` / `opencode` / `junie` / `pi` | launch a coding agent against the local server in the current folder |
| `tona update` | check for a release, install it, restart, or roll back |
| `tona autostart on` / `off` / `status` | start the server at login |
| `tona completions <shell>` | print tab-completion script (`bash`, `zsh`, `fish`, `powershell`) |
| `tona uninstall` | remove tona (keeps downloaded models unless requested) |
| `tona --version` | print version, platform, and backend |

## Models

| Model | Size | Strengths |
|---|---|---|
| Inkling 2 Mini | 11.9 GB | Top coding (64/78 across 6 languages), agent tool calls, math, and 5-language chat (88.0% DE/EN/FR/ES/IT); runs from 8 GB VRAM |
| Ornith 1.5 35B-A3B | 21.7 GB | Multilingual knowledge and web search (90.0% DE/EN/FR/ES/IT, 97.0% web search), 58/78 coding with thinking on, fastest decode; runs from 8 GB VRAM |
| Qwen4 35B-A3B | 34.9 GB | Highest 5-language knowledge (90.2% DE/EN/FR/ES/IT, 87.7% closed-book), 59/78 coding with thinking on, 1M context, Apache-2.0; runs from 8 GB VRAM + 64 GB RAM (12–32 GB GPUs + 32 GB RAM, 32 GB Macs) |
| Qwen Coder | 62.5 GB | Large coding model for 64 GB RAM PCs (C# 10/10, Python 13/18, JavaScript 12/20); direct answers, runs from 8 GB VRAM + 64 GB RAM |
| Ministral 3 14B Instruct | 8.2 GB | Compact multilingual assistant (83.5% DE/EN/FR/ES/IT, 100.0% web search); fits 12 GB VRAM and 16 GB Macs |
| Nemotron 3.5 Bolt 74B | 23.0 GB | Multilingual knowledge (88.4% DE/EN/FR/ES/IT, #1 Italian 90.9%, #1 EU history) and instruction following (96.0%); runs from 8 GB VRAM |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | Apache-2.0 German and English assistant (84.2% DE/EN/FR/ES/IT, 99.0% web search); runs from 8 GB VRAM + 64 GB RAM (12–32 GB GPUs + 32 GB RAM, 32 GB Macs) |
| Parakeet Ultra (`Q8_0`) | 0.7 GB | Default fast speech-to-text across 25 European languages (3.99% DE / 4.50% EN WER, 57x real-time on CPU, CC-BY-4.0) |
| Cohere Transcribe 2.0 (`Q8_0`) | 2.4 GB | High-accuracy multilingual speech-to-text across 14 languages (2.56% DE / 3.54% EN WER, 18x real-time on CPU, Apache-2.0) |
| Nemotron-3-Diarization (`Q8_0`) | 109 MB | Speaker diarization for audio transcripts (`tona transcribe --diarize`, 174.2x real-time on CPU, 0.22 GB peak RSS, OpenMDW-1.1) |
| Granite Docling V2 (500M / 2B) | - | Local document OCR and layout extraction (`tona ocr` and desktop app scanned-page OCR, DocLang XML and OTSL tables, Apache-2.0) |

*Models download from Hugging Face under their own licenses. `-`: size depends on the chosen GGUF variant.*

## Benchmarks

### Decode (tok/s)

| Model | RTX 4060 Ti (8 GB) | RTX 4070 Ti (12 GB) | RX 9060 XT (16 GB) | RTX 5080 (16 GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | Apple M1 Max (32 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 14 | 60 | 74 | 134 | 160 | 191 | 27 |
| Ornith 1.5 35B-A3B | 59 | 164 | 126 | 265 | 391 | 494 | 63 |
| Qwen4 35B-A3B | 46 | 124 | 95 | 197 | 266 | 313 | 50 |
| Qwen Coder | 13 | 40 | 95 | 97 | 183 | 304 | 10 |
| Ministral 3 14B Instruct | - | 55 | 34 | 96 | 100 | 155 | 28 |
| Nemotron 3.5 Bolt 74B | 18 | 78 | 90 | 219 | 333 | 425 | 32 |
| Kolibri 1.1 (`IQ2_XS`) | 75 | 116 | 82 | 136 | 310 | 197 | 42 |

### Prefill (4K prompt, tok/s)

| Model | RTX 4060 Ti (8 GB) | RTX 4070 Ti (12 GB) | RX 9060 XT (16 GB) | RTX 5080 (16 GB) | RTX 4090 (24 GB) | RTX 5090 (32 GB) | Apple M1 Max (32 GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 93 | 932 | 2,466 | 4,250 | 6,551 | 7,894 | 305 |
| Ornith 1.5 35B-A3B | 801 | 2,069 | 5,085 | 4,242 | 11,200 | 13,382 | 617 |
| Qwen4 35B-A3B | 785 | 2,356 | 4,229 | 1,334 | 6,517 | 7,835 | 422 |
| Qwen Coder | 441 | 1,244 | 2,435 | 457 | 2,198 | 4,202 | 173 |
| Ministral 3 14B Instruct | - | 2,691 | 2,490 | 3,977 | 6,088 | 8,421 | 176 |
| Nemotron 3.5 Bolt 74B | 660 | 1,555 | 2,394 | 2,921 | 5,820 | 6,335 | 214 |
| Kolibri 1.1 (`IQ2_XS`) | 1,060 | 2,103 | 3,770 | 2,138 | 4,867 | 5,376 | 300 |

*`-`: not measured or not supported. Full runs: [BENCHMARKS.md](BENCHMARKS.md).*

### Coding (78 Exercism tasks + 32 tool-call checks)

| Model | Tool calls | Python (18) | JS (20) | TS (10) | Rust (10) | Go (10) | C# (10) | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Inkling 2 Mini | 32/32 | 16/18 | 13/20 | 9/10 | 9/10 | 8/10 | 9/10 | Reasoning on (default) |
| Qwen4 35B-A3B | 32/32 | 12/18 | 15/20 | 8/10 | 8/10 | 6/10 | 10/10 | Thinking on (`--thinking on`) |
| Ornith 1.5 35B-A3B | 32/32 | 12/18 | 13/20 | 8/10 | 8/10 | 7/10 | 10/10 | Thinking on (`--thinking on`) |
| Qwen Coder | 32/32 | 13/18 | 12/20 | 7/10 | 0/10 | 5/10 | 10/10 | Direct answers (skip Rust) |
| Qwen4 35B-A3B | 32/32 | 7/18 | 7/20 | 8/10 | 6/10 | 5/10 | 9/10 | Direct answers (default) |
| Ornith 1.5 35B-A3B | 32/32 | 5/18 | 8/20 | 7/10 | 5/10 | 2/10 | 8/10 | Direct answers (fastest turns) |

*Reports: [Inkling/Coder/Ornith](research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md) · [Qwen4 direct](research/measurements/2026-12-05-qwen4-35b-a3b-coding-eval.md) · [Qwen4 & Ornith thinking on](research/measurements/2026-12-08-thinking-coding-eval-qwen4-ornith.md).*

### Multilingual knowledge and web search (550 paired DE/EN/FR/ES/IT items)

| Model | Size | Overall (550) | Knowledge (300) | Math (100) | Web search (100) | Instruction (50) | DE / EN / FR / ES / IT |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen4 35B-A3B | 34.9 GB | 90.2% | 87.7% | 91.0% | 94.0% | 96.0% | 91.8 / 88.2 / 91.8 / 90.0 / 89.1% |
| Ornith 1.5 35B-A3B | 21.7 GB | 90.0% | 87.0% | 91.0% | 97.0% | 92.0% | 91.8 / 92.7 / 88.2 / 91.8 / 85.5% |
| Nemotron 3.5 Bolt 74B | 23.0 GB | 88.4% | 84.7% | 93.0% | 91.0% | 96.0% | 83.6 / 88.2 / 89.1 / 90.0 / 90.9% |
| Inkling 2 Mini | 11.9 GB | 88.0% | 81.0% | 93.0% | 99.0% | 98.0% | 87.3 / 86.4 / 88.2 / 90.0 / 88.2% |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | 84.2% | 76.0% | 92.0% | 99.0% | 88.0% | 87.3 / 89.1 / 80.9 / 83.6 / 80.0% |
| Ministral 3 14B Instruct | 8.2 GB | 83.5% | 78.0% | 91.0% | 100.0% | 68.0% | 82.7 / 84.5 / 81.8 / 83.6 / 84.5% |

*Reports: [DE/EN/FR/ES](research/measurements/2026-12-05-multilingual-quality-6models-9060xt.md) · [IT](research/measurements/2026-12-07-multilingual-quality-italian-rtx5090.md) · [BENCHMARKS.md](BENCHMARKS.md).*

### Speech-to-text (CPU)

| Model | Size | DE WER | EN WER | CPU speed DE / EN (8 threads) | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Parakeet Ultra (`Q8_0`) | 740 MB | 3.99% | 4.50% | 57.0x / 57.8x RT | 1.41 GB |
| Cohere Transcribe 2.0 (`Q8_0`) | 2.35 GB | 2.56% | 3.54% | 17.7x / 18.8x RT | 2.69 GB |
| Nemotron-3-Diarization (`Q8_0`) | 109 MB | - | - | 174.2x RT | 0.22 GB |

*Report: [audio benchmarks](research/measurements/2026-12-08-audio-phase2-wer-xrt.md).*

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [Control center](docs/use/client.md), [desktop app](app/README.md), [mobile apps](mobile/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [governance](GOVERNANCE.md), [roadmap](docs/roadmap.md), [security](SECURITY.md), [security audits](docs/security/audits/README.md), [privacy](PRIVACY.md), [code signing policy](CODE_SIGNING_POLICY.md)
- [Full index](docs/README.md)

Tona never sends prompts to external servers. It downloads only the models you choose and checks for updates only if enabled ([PRIVACY.md](PRIVACY.md), [docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. First reply to issues and pull requests within 14 days, to security reports within 7. Only the latest release receives fixes.

## License

Tona is MIT licensed ([LICENSE](LICENSE)) and runs locally without accounts, telemetry, or paid tiers.

Third-party licenses: [docs/contribute/licenses.md](docs/contribute/licenses.md). License policy: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md). Release signing: [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) (offline YubiKey 5 PIV minisign, Apple Developer ID notarization, Azure Artifact Signing).
