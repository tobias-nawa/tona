# Roadmap

Planned work for the next 12 months (2026 to 2027) and areas Tona does not intend to build. Priorities adjust based on benchmark data and contributor feedback.

## Current baseline (v1.0.0)

- Seven supported models across AMD HIP (`gfx1101`/`gfx1200`/`gfx1201`), NVIDIA CUDA (`sm_80`/`sm_86`/`sm_89`/`sm_120`), and Apple Silicon Metal (`M1` to `M5`) ([README.md](../README.md#models)).
- Guided setup (`tona setup`), OpenAI and Anthropic HTTP APIs (`tona-server`), coding agent launchers (`tona claude`, `opencode`, `junie`, `pi`), and local chat and Markdown notes (`tona-app`).
- Hardware-signed releases (offline YubiKey 5 PIV minisign, Apple Developer ID notarization, Microsoft Azure Artifact Signing) and reproducible Linux release verification ([CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)).

## Next 3 to 6 months (v1.1 to v1.2)

- Local documents: PDF and scan text extraction with page coordinates (`#277`), local OCR model evaluation (`#275`), schema-checked field extraction (`#278`), document inbox and indexed search, deadlines, duplicate handling, and invoice line items in `tona-app` (`#274`, `#276`, `#279` to `#283`).
- Scheduled jobs and reminders: lightweight `tona-agent` clock and job store that runs without keeping a model loaded, OS notifications, and approved tool schedules (`#287` to `#289`, `#292`).
- Engine responsiveness and quality: yield between layers during layered prefill chunks (`#205`), raise host unit-test statement coverage above 80% across C++ and Python, and add standard CMake `install` targets (`DESTDIR` and `CMAKE_INSTALL_PREFIX`).
- Package distribution: publish Homebrew Tap formulas and WinGet manifests generated from signed release checksums (`scripts/release-packaging.py`).

## 6 to 12 months and beyond (v1.3+)

- Speech to text in `tona-app`: local server and CLI transcription (`/v1/audio/transcriptions`, `tona transcribe`, speaker diarization) are live; `tona-app` recording and transcript UI integration follows.
- More GPU backends: community-owned backends for additional AMD RDNA GPUs, Intel Arc (Xe2), and Vulkan following [docs/backends/blueprint.md](backends/blueprint.md).
- Model catalog updates: replace or add models only when symmetric evaluations (`bench/quality/` and coding suites) show a measured gain over the current offer ([docs/contribute/add-a-model.md](contribute/add-a-model.md)).
- Shared maintenance: grow active backend owners and co-maintainers (`bus factor >= 2`) to support two-person review ([GOVERNANCE.md](../GOVERNANCE.md)).

## Out of scope

Tona does not intend to add:

- Hosted cloud inference, user accounts, telemetry, or paid tiers.
- Image generation, video generation, or text-to-speech (TTS).
- Built-in TLS termination or multi-tenant server authentication (use an SSH tunnel or TLS reverse proxy in front of loopback, [SECURITY.md](../SECURITY.md#out-of-scope)).
- Arbitrary Jinja template execution from untrusted GGUF metadata (chat templates stay in C++ per model family).
- CPU-only end-user deployment (the CPU backend is for tests and reference checks).

## Starter tasks for contributors

Small, self-contained tasks for new contributors are tracked on [GitHub Issues](https://github.com/tobias-nawa/tona/issues) with the `help-wanted` or `good first issue` label. Contribution steps: [CONTRIBUTING.md](../CONTRIBUTING.md#before-you-open-a-pull-request).
