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

Your local AI assistant for PC and Mac.

Tona measures your GPU memory and system RAM, recommends models for coding, research, chat, or speech-to-text, and serves them locally behind OpenAI- and Anthropic-compatible APIs. Large models spill across GPU memory, RAM, and SSD so 8 to 16 GB desktop GPUs and 16 GB Macs can run 30B to 70B models.

![tona control center](docs/images/tona-start.png)

## Install

Linux (AMD Radeon or NVIDIA GeForce) and macOS (Apple Silicon):

```sh
curl -fsSL https://github.com/tobias-nawa/tona/releases/latest/download/install.sh | sh
```

Windows (NVIDIA RTX 30 / 40 / 50 series, PowerShell):

```powershell
irm https://github.com/tobias-nawa/tona/releases/latest/download/install.ps1 | iex
```

Both scripts install per-user (`~/.local/bin/tona` on Linux and macOS, `%LOCALAPPDATA%\tona` on Windows, no admin rights), verify release signatures, and launch the setup. Direct binary downloads, update, uninstall, and building from source: [docs/install.md](docs/install.md). Setup details: [docs/use/installer.md](docs/use/installer.md).

## Hardware

| Platform | GPU backend | Minimum memory | Notes |
|---|---|---|---|
| Linux (AMD Radeon RX 7700/7800 XT / 9060 XT / 9070 / R9700) | AMD ROCm/HIP | 8–16 GB VRAM + 16 GB+ RAM | [Linux guide](docs/install.md#linux-amd) |
| Linux & Windows (NVIDIA RTX 30 / 40 / 50 series) | NVIDIA CUDA | 8–32 GB VRAM + 16 GB+ RAM | [Linux](docs/install.md#linux-nvidia), [Windows](docs/use/windows.md) |
| macOS (Apple Silicon M1–M5) | Apple Metal | 16 GB+ unified memory | [macOS guide](docs/use/macos.md) |

Other hardware: tell your coding agent "optimize Tona for my hardware" ([docs/contribute/optimize-for-your-hardware.md](docs/contribute/optimize-for-your-hardware.md)).

![Guided two-step setup](docs/images/installer-setup.png)

![Setup model recommendations](docs/images/installer-models.png)

## Use

| Command | Does |
|---|---|
| `tona` | open the control center (starts setup on first run) |
| `tona app` | open the local chat and Markdown notes app in a native window (`--browser`, `--no-open`, `url`) |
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

## App (optional)

Your private chat and knowledge base. Open it with `tona app` ([app/README.md](app/README.md)).

- Chat: streamed local answers, composer model switcher, engine-managed Lookback context compaction (with client-side fallback when `TONA_LOOKBACK=off`), and full-text search across chats and notes.
- Markdown notes: plain `.md` files with links, backlinks, version history, and chat tools to edit notes.
- Documents: PDF and text inbox with extracted fields, source highlighting, and filing.
- Sources: local upload store with search, filters, purge, and optional 90-day forgetting.
- Canvas: versioned chat blocks (text, tables, images, audio transcripts, and time marks).
- Light and dark themes in a native desktop window (`tona app`) or browser (`tona app --browser`).

![tona-app local chat and notes](docs/images/tona-app-chat.png)

## Models

Seven supported language models across AMD HIP, NVIDIA CUDA, and Apple Metal, plus two speech-to-text models and optional speaker diarization, downloaded from Hugging Face under their own licenses.

| Model | Size | Strengths |
|---|---|---|
| Inkling 2 Mini | 11.9 GB | Top coding (64/78 across 6 languages), agent tool calls, math, and 5-language chat (88.0% DE/EN/FR/ES/IT); runs from 8 GB VRAM |
| Ornith 1.5 35B-A3B | 21.7 GB | Multilingual knowledge and web search (90.0% DE/EN/FR/ES/IT, 97.0% web search), 58/78 coding with thinking on, fastest decode; runs from 8 GB VRAM |
| Qwen4 35B-A3B | 34.9 GB | Highest 5-language knowledge (90.2% DE/EN/FR/ES/IT, 87.7% closed-book), 59/78 coding with thinking on, 1M context, Apache-2.0; runs from 8 GB VRAM + 64 GB RAM (12–32 GB GPUs + 32 GB RAM, 32 GB Macs) |
| Qwen Coder | 62.5 GB | Large coding model for 64 GB RAM PCs (C# 10/10, Python 13/18, JavaScript 12/20); direct answers on 16–32 GB GPUs |
| Ministral 3 14B Instruct | 8.2 GB | Compact multilingual assistant (83.5% DE/EN/FR/ES/IT, 100.0% web search); fits 12 GB VRAM and 16 GB Macs |
| Nemotron 3.5 Bolt 74B | 23.0 GB | Multilingual knowledge (88.4% DE/EN/FR/ES/IT, #1 Italian 90.9%, #1 EU history) and instruction following (96.0%); runs from 8 GB VRAM |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | Apache-2.0 German and English assistant (84.2% DE/EN/FR/ES/IT, 99.0% web search); runs from 8 GB VRAM + 64 GB RAM (12–32 GB GPUs + 32 GB RAM, 32 GB Macs) |
| Parakeet Ultra (`Q8_0`) | 0.7 GB | Default fast speech-to-text across 25 European languages (3.99% DE / 4.50% EN WER, 57x real-time on CPU, CC-BY-4.0) |
| Cohere Transcribe 2.0 (`Q8_0`) | 2.4 GB | High-accuracy multilingual speech-to-text across 14 languages (2.56% DE / 3.54% EN WER, 18x real-time on CPU, Apache-2.0) |

Optional speaker diarization (`--diarize`) pairs either transcription model with `Nemotron-3-Diarization` (`Q8_0`, 109 MB, up to 8 speakers, 174x real-time on CPU, OpenMDW-1.1).

## Benchmarks

### Decode (tok/s)

| Model | RTX 4060 Ti (8 GB / 64 GB RAM) | RTX 4070 Ti (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | RTX 5090 (32 GB / 64 GB+ RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 14 | 60 | 74 | 160 | 191 | 27 |
| Ornith 1.5 35B-A3B | 59 | 164 | 126 | 391 | 494 | 63 |
| Qwen4 35B-A3B | 46 | 124 | 95 | 266 | 313 | 50 |
| Qwen Coder | - | - | 95 | 183 | 304 | 10 |
| Ministral 3 14B Instruct | - | 55 | 34 | 100 | 155 | 28 |
| Nemotron 3.5 Bolt 74B | 18 | 78 | 90 | 333 | 425 | 32 |
| Kolibri 1.1 (`IQ2_XS`) | 75 | 116 | 82 | 310 | 197 | 42 |

*`-`: not measured on that hardware (Ministral 3 14B dense 8.24 GB requires 12 GB+ VRAM).*

### Prefill (4K prompt, tok/s)

| Model | RTX 4060 Ti (8 GB / 64 GB RAM) | RTX 4070 Ti (12 GB / 32 GB RAM) | RX 9060 XT (16 GB / 64 GB RAM) | RTX 4090 (24 GB / 64 GB RAM) | RTX 5090 (32 GB / 64 GB+ RAM) | Apple M1 Max (32 GB unified) |
|---|---:|---:|---:|---:|---:|---:|
| Inkling 2 Mini | 93 | 932 | 2,466 | 6,551 | 7,894 | 305 |
| Ornith 1.5 35B-A3B | 801 | 2,069 | 5,085 | 11,200 | 13,382 | 617 |
| Qwen4 35B-A3B | 785 | 2,356 | 4,229 | 6,517 | 7,835 | 422 |
| Qwen Coder | - | - | 2,435 | 2,198 | 4,202 | 173 |
| Ministral 3 14B Instruct | - | 2,691 | 2,490 | 6,088 | 8,421 | 176 |
| Nemotron 3.5 Bolt 74B | 660 | 1,555 | 2,394 | 5,820 | 6,335 | 214 |
| Kolibri 1.1 (`IQ2_XS`) | 1,060 | 2,103 | 3,770 | 4,867 | 5,376 | 300 |

### Coding (78 Exercism tasks + 32 tool-call checks)

| Model | Tool calls | Python (18) | JS (20) | TS (10) | Rust (10) | Go (10) | C# (10) | Mode |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Inkling 2 Mini | 32/32 | 16/18 | 13/20 | 9/10 | 9/10 | 8/10 | 9/10 | Reasoning on (default) |
| Qwen4 35B-A3B | 32/32 | 12/18 | 15/20 | 8/10 | 8/10 | 6/10 | 10/10 | Thinking on (`--thinking on`) |
| Ornith 1.5 35B-A3B | 32/32 | 12/18 | 13/20 | 8/10 | 8/10 | 7/10 | 10/10 | Thinking on (`--thinking on`) |
| Qwen Coder | 32/32 | 13/18 | 12/20 | 7/10 | 0/10 | 5/10 | 10/10 | Direct answers (skip Rust) |
| Qwen4 35B-A3B | 32/32 | 7/18 | 7/20 | 8/10 | 6/10 | 5/10 | 9/10 | Direct answers (default) |
| Ornith 1.5 35B-A3B | 32/32 | 5/18 | 8/20 | 7/10 | 5/10 | 2/10 | 8/10 | Direct answers (fastest turns) |

*Pass within 4 attempts across the same 78 Exercism exercises (`bench/polyglot`) plus 32 greedy tool-call checks (`bench/agent/toolcall32.py`). Reports: [Inkling/Coder/Ornith](research/measurements/2026-12-03-coding-matrix-coder-ornith-inkling.md), [Qwen4 direct](research/measurements/2026-12-05-qwen4-35b-a3b-coding-eval.md), [Qwen4 and Ornith thinking on](research/measurements/2026-12-08-thinking-coding-eval-qwen4-ornith.md).*

### Multilingual knowledge and web search (550 paired DE/EN/FR/ES/IT items)

| Model | Size | Overall (550) | Knowledge (300) | Math (100) | Web search (100) | Instruction (50) | DE / EN / FR / ES / IT |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen4 35B-A3B | 34.9 GB | 90.2% | 87.7% | 91.0% | 94.0% | 96.0% | 91.8 / 88.2 / 91.8 / 90.0 / 89.1% |
| Ornith 1.5 35B-A3B | 21.7 GB | 90.0% | 87.0% | 91.0% | 97.0% | 92.0% | 91.8 / 92.7 / 88.2 / 91.8 / 85.5% |
| Nemotron 3.5 Bolt 74B | 23.0 GB | 88.4% | 84.7% | 93.0% | 91.0% | 96.0% | 83.6 / 88.2 / 89.1 / 90.0 / 90.9% |
| Inkling 2 Mini | 11.9 GB | 88.0% | 81.0% | 93.0% | 99.0% | 98.0% | 87.3 / 86.4 / 88.2 / 90.0 / 88.2% |
| Kolibri 1.1 (`IQ2_XS`) | 21.3 GB | 84.2% | 76.0% | 92.0% | 99.0% | 88.0% | 87.3 / 89.1 / 80.9 / 83.6 / 80.0% |
| Ministral 3 14B Instruct | 8.2 GB | 83.5% | 78.0% | 91.0% | 100.0% | 68.0% | 82.7 / 84.5 / 81.8 / 83.6 / 84.5% |

*Symmetric evaluation with [`bench/quality/`](bench/quality/README.md) (`Global-MMLU`, `MGSM`, mock `web_search`, instruction following, and language purity). Qwen Coder (62.5 GB) is coding-only (65.5% on the 110-item Italian slice, 5.0% Italian purity). Full reports: [DE/EN/FR/ES](research/measurements/2026-12-05-multilingual-quality-6models-9060xt.md), [IT](research/measurements/2026-12-07-multilingual-quality-italian-rtx5090.md). Methodology and individual runs: [BENCHMARKS.md](BENCHMARKS.md).*

### Speech-to-text and diarization (`google/fleurs` test split, 30 DE + 30 EN clips, CPU)

| Model | Size | DE WER | EN WER | CPU speed (8 threads) | Peak RSS |
|---|---:|---:|---:|---:|---:|
| Parakeet Ultra (`Q8_0`) | 740 MB | 3.99% | 4.50% | 57.0x / 57.8x RT | 1.41 GB |
| Cohere Transcribe 2.0 (`Q8_0`) | 2.35 GB | 2.56% | 3.54% | 17.7x / 18.8x RT | 2.69 GB |
| Nemotron-3-Diarization (`Q8_0`) | 109 MB | - | - | 174.2x RT | 0.22 GB |

*Measured on Ryzen 9 9950X CPU (8 threads, isolated processes, `libtranscribe.so` v0.6.0). Diarization achieved 100% 2-speaker turn separation on a 31.0 s DE+EN clip. Full report: [2026-12-08-audio-phase2-wer-xrt.md](research/measurements/2026-12-08-audio-phase2-wer-xrt.md).*

## Documentation

- [How it works](docs/how-it-works.md) and [all features](docs/use/features.md)
- [Control center](docs/use/client.md), [browser app](app/README.md), and [settings](docs/use/environment.md)
- [Install and build from source](docs/install.md), [development setup](docs/contribute/development.md)
- [Contributing](CONTRIBUTING.md), [governance](GOVERNANCE.md), [roadmap](docs/roadmap.md), [security](SECURITY.md), [privacy](PRIVACY.md), [code signing policy](CODE_SIGNING_POLICY.md)
- [Full index](docs/README.md)

Tona never sends prompts to external servers. It downloads only the models you choose and checks for updates only if enabled ([PRIVACY.md](PRIVACY.md), [docs/use/update.md](docs/use/update.md)).

## Support

One maintainer. First reply to issues and pull requests within 14 days, to security reports within 7. Only the latest release receives fixes.

## License

Tona is MIT licensed ([LICENSE](LICENSE)) and runs locally without accounts, telemetry, or paid tiers.

Third-party licenses: [docs/contribute/licenses.md](docs/contribute/licenses.md). License policy: [docs/contribute/licence-policy.md](docs/contribute/licence-policy.md). Release signing: [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) (offline YubiKey 5 PIV minisign, Apple Developer ID notarization, Azure Artifact Signing).
