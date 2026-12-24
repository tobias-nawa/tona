# Licenses

## Tona

[MIT](../../LICENSE). Exceptions:

- `bench/corpus/python-stdlib-3.14.txt` comes from CPython and is under the PSF license
  ([bench/corpus/LICENSE-python.txt](../../bench/corpus/LICENSE-python.txt)).
- The vendored and ported code in [engine/third_party/](../../engine/third_party/README.md) (cpp-httplib, nlohmann/json,
  parts of llama.cpp/ggml) is MIT under its own copyright.
- The fonts in `app/web/fonts/`, embedded in `tona-app`, are unmodified files under the SIL Open Font License 1.1 with
  their license texts next to them (`app/web/web_test.go` checks their SHA-256):
  - `IBM Plex Sans` (`IBMPlexSans-{Regular,Medium,SemiBold,Bold}.woff2`, release `@ibm/plex-sans@1.3.6` from
    [IBM/plex](https://github.com/IBM/plex/releases/tag/%40ibm%2Fplex-sans%401.3.6); SHA-256 pinned in
    `app/web/web_test.go`: Regular `78efbe80...`, Medium `0497fab5...`, SemiBold `0fe2655c...`, Bold `0ee7512b...`).
  - `JetBrains Mono` (`JetBrainsMono.ttf`, [google/fonts](https://github.com/google/fonts) at commit
    `5026800714d07231937d92eb4cceabf06e05d74e`).

Releases ship these texts as `tona-LICENSES.txt`. The shipped ROCm libraries are unmodified AMD binaries; their license
texts are in `LICENSES.txt` next to them. AMD, Radeon and ROCm are trademarks of Advanced Micro Devices, Inc.

## Models

**Models are not part of Tona.** `tona setup` and `tools/get_model.py` download them from Hugging Face under the
model's own license. The installer shows it in the model details (key `i`); records with evidence:
`data/modeldb/models/`.

- **Coder.** The weights in [toolchain/models.toml](../../toolchain/models.toml) derive from
  [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) under the **Qwen Community License 1.0**: free
  use, but a company running a model-as-a-service or "AI work assistant" business needs a separate Qwen license. The
  quantized repositories label themselves differently (ISTA-DASLab: Apache-2.0 tag, text says the base license is
  inherited; ggml-org: "other"; DFlash2 source: Apache-2.0): read the model cards before commercial use.
  The optional vision tower (`coder-iq1_m-mmproj`, same repository and commit) falls under the same license.
- **Ornith.** MIT as declared by the publisher; the license file is missing on Hugging Face
  ([evidence](../../research/2026-11-25-ornith-license.md)).
- **Qwen4 35B-A3B.** Apache-2.0 (`Qwen/Qwen4-35B-A3B` official LICENSE file; GGUF conversion and Q8_0 MTP drafter from `ggml-org/Qwen4-35B-A3B-GGUF`).
- **Bolt.** OpenMDW-1.1.
- **Inkling-2-Mini.** Weights under Apache-2.0 (card and GGUF header), plus the binding
  [Model Acceptable Use Policy](https://thinkingmachines.ai/model-acceptable-use-policy/) of the publisher. Source of the
  GGUF files: [ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF);
  neither repository carries a license file. The policy text was read and pinned by SHA-256 in `data/modeldb/offer.json`
  (`use_policy`, verified `2026-11-30`), and the installer requires the user to accept it before weights are fetched.
- **Ministral 3 14B Instruct.** Apache-2.0 (`mistralai/Ministral-3-14B-Instruct-2512-GGUF`, first-party GGUF).
- **Bienenelfe 1.1.** Apache-2.0 (official GGUF weights).
- **Swift (`swift-iq2_xs`).** Swift Open License 1.0 and Qwen Community License 1.0 (pinned in `toolchain/models.toml`, not part of the default seven launch models).
- **Parakeet Ultra (`parakeet-ultra`).** CC-BY-4.0 (`moondream/parakeet-ultra`, GGUF conversion in `handy-computer/parakeet-ultra-gguf`; requires attribution).
- **Cohere Transcribe 2.0 (`cohere-transcribe-2.0`).** Apache-2.0 (`CohereLabs/cohere-transcribe-2.0`).
- **MinerU 2.5 Pro (`mineru-2.5-pro`).** Apache-2.0 on the model card of `opendatalab/MinerU2.5-Pro-2605-1.2B` (OpenDataLab, Shanghai AI Lab; GGUF conversion in `mradermacher/MinerU2.5-Pro-2605-1.2B-GGUF`), plus two terms of the MinerU project licence: a separate licence above 100 million monthly active users or USD 20 million monthly revenue, and a statement that MinerU is used when an online service for third parties is based on it. Neither applies to a local app. Tona credits MinerU in the model list and on the licence page ([evidence and snapshots](../../research/2026-12-20-mineru-license.md)).
- **Nemotron-3-Diarization (`nemotron-3-diarization`).** OpenMDW-1.1 (`nvidia/Nemotron-3-Diarization`).
- **Mini-model headers.** [data/mini-models/](../../data/mini-models/README.md) holds header-only GGUF metadata (tokenizer, chat template and tensor directory, no weights) for `coder`, `coder-mtp`, `ornith` and `bolt` under their own licenses, with the license texts next to them.

## Expert profiles

The files in `toolchain/profiles/` are counts of how often each expert of a model was used on a mix of code and prose
(`scripts/make_expert_profile.py`); they hold no weights and no text of the models.

## Dependencies of the build, tests, gates and CI

Shipped in releases (with full license texts in `*-tona-LICENSES.txt` and `rocm-*-LICENSES.txt`, checked by `tools/tests/test_release_licenses.py`): Tona (MIT), vendored/ported C++ headers (`cpp-httplib`, `nlohmann/json`, `stb_image.h`, `stb_vorbis.c`, `dr_mp3.h`, `dr_flac.h`, `llama.cpp/ggml` tables/ports), `FTXUI`, `libopus` (`opus`), embedded OFL fonts (`IBM Plex Sans`, `JetBrains Mono`), Go stdlib and compiled Go modules in `tona-app` (`release/licenses/go-app-LICENSES.txt`), `PDFium` and its bundled third-party libraries (`release/licenses/pdfium-LICENSES.txt`, shipped with `tona-parse` on Linux, macOS, and Windows), `ROCm 10.1` libraries (Linux ROCm), static `OpenSSL 3` (Linux, macOS, and Windows, `release/licenses/openssl-LICENSE.txt`), and static `cudart_static` (Linux CUDA and Windows CUDA). Every name a requirement file, `.pre-commit-config.yaml`, a workflow or a CMake file pulls in must stand here with its license and be pinned by hash, SHA or exact tag (`tools/gates/dependencies.py`, [docs/contribute/github.md](github.md#dependencies)). Licenses are those the package or repository declares (PyPI metadata, GitHub license field).

| Name | Where | License |
|---|---|---|
| FTXUI (`ftxui`, `LICENSE-ftxui`) | FetchContent in `installer/setup.cmake` | MIT |
| Opus (`opus`, `libopus` v1.6.1, `LICENSE-opus`) | FetchContent in `engine/media/audio/module.cmake` (`opus-1.6.1.tar.gz`, SHA-256 pinned), linked statically into `tona_audio` | BSD-3-Clause (with royalty-free IETF Opus patent licenses) |
| cpp-httplib (`LICENSE-httplib`), nlohmann/json (`LICENSE-nlohmann-json`), llama.cpp / ggml (`LICENSE-ggml`) | vendored in `engine/third_party/` | MIT |
| stb (`stb_image.h` v2.34, `stb_vorbis.c` v1.25, `LICENSE-stb`) | vendored in `engine/third_party/`, `nothings/stb` at commit `6b5799bae8a1fe3792691ef4b72ae26434c3e799` | MIT or public domain (each file offers both) |
| dr_libs (`dr_mp3.h` v0.7.5, `dr_flac.h` v0.13.5, `LICENSE-dr-libs`) | vendored in `engine/third_party/`, `mackron/dr_libs` at commit `dfbebc36e7a17a0f9511798c1bd77d96f0e74413` (`dr_mp3.h` incorporates `minimp3`, CC0-1.0) | MIT-0 or public domain (Unlicense) |
| rocm, rocm-profiler, rocm-sdk-core, rocm-sdk-devel, rocm-sdk-device-gfx1200, rocm-sdk-libraries | `toolchain/rocm-10.1.lock` (AMD wheels) | many open-source licenses per component; texts in `LICENSES.txt` next to the libraries (not read per package) |
| AMD ROCm 7.2.1 Windows core wheel (`rocm_sdk_core-7.2.1-py3-none-win_amd64.whl`) | CI job `build-windows-hip` (`scripts/ci-windows-toolchain.ps1 -Hip`): downloaded from AMD's `repo.radeon.com`, SHA-256 pinned, build only, not shipped (issue #706) | Apache-2.0 with LLVM exception and MIT (build-only SDK, not shipped) |
| LLVM OpenMP 22.1.8 (`llvm-project-22.1.8.src.tar.xz`, `openmp/` runtime) | `scripts/ci-libomp-windows.sh`, CI job `build-windows-hip`: SHA-256 pinned source tarball, built with static `/MT` CRT and shipped as `windows-x86_64-hip-libomp.dll` (issue #706) | Apache-2.0 with LLVM exception (`release/licenses/llvm-LICENSE.TXT`) |
| CUDA Toolkit (nvcc, cudart) | system install, minimum 12.6 (`find_package(CUDAToolkit 12.6 REQUIRED)` in `engine/backends/cuda/CMakeLists.txt`; [docs/backends/cuda.md](../backends/cuda.md)) | NVIDIA CUDA Toolkit EULA, system install, not shipped |
| CUDA Toolkit 13.5.0 redistributable archives (cuda_nvcc 13.5.37, libnvvm 13.5.37, cuda_cudart 13.5.37, cccl 13.3.5.0.6, cuda_crt 13.5.37, cuda_profiler_api 13.5.25, `windows-x86_64` and `linux-x86_64`) | CI jobs `engine-windows-cuda`, `build-windows`, and `build-linux-cuda` (`scripts/ci-windows-toolchain.ps1`, `scripts/ci-linux-cuda-toolchain.sh`): downloaded from NVIDIA's `redist` server, sha256 of each archive pinned (from `redistrib_13.5.0.json`), build only, no GPU, not shipped (issues #128, #314) | NVIDIA CUDA Toolkit EULA |
| pre-commit, cfgv, identify, nodeenv, platformdirs, python-discovery, virtualenv, filelock | `tools/gates/requirements.txt` | MIT (nodeenv: BSD) |
| pyyaml | `tools/gates/requirements.txt`, `tools/tests/requirements.txt`, hooks `workflows` and `dependencies` | MIT |
| distlib | same | PSF-2.0 |
| packaging | same, `tools/tests/requirements.txt` | Apache-2.0 or BSD-2-Clause |
| pytest, pluggy, iniconfig, colorlog, wcwidth | `tools/tests/requirements.txt`, `scripts/screenshot-requirements.txt` | MIT |
| coverage, diff-cover | `tools/tests/requirements.txt` | Apache-2.0 |
| gcovr, jinja2, markupsafe, lxml | same | BSD-3-Clause (jinja2: BSD) |
| pygments | same | BSD-2-Clause |
| lizard | `tools/tests/requirements.txt`, hook `functions` | MIT |
| numpy | `tools/tests/requirements.txt` | BSD-3-Clause and others (0BSD, MIT, Zlib, CC0-1.0) |
| chardet | same | 0BSD |
| pathspec | same | MPL-2.0 |
| pyte | `scripts/screenshot-requirements.txt`, `tools/tests/requirements.txt` | LGPL-3.0 (used by a script and a test, not shipped) |
| playwright (Python package; the wheel carries its Node.js driver) | `app/uitest/requirements.txt` (browser tests of tona-app, run in CI job `ui-app`, not shipped) | Apache-2.0 (the bundled Node.js driver and its modules: MIT, ISC, BSD, Apache-2.0; `ThirdPartyNotices.txt` in the wheel) |
| greenlet | same | MIT and PSF-2.0 |
| Chrome for Testing 159.0.8154.6, headless shell (Chromium build named by playwright 1.65.2, v1255) | `app/uitest/browser.lock.toml`, `app/uitest/setup_browser.py`: downloaded once, SHA-256 checked, run by the browser tests only, not shipped | BSD-3-Clause (Chromium); bundled third-party code under its own permissive licenses (listed in the Chromium credits, `chrome://credits` of the full browser) |
| sentence-transformers, transformers, pillow and torchvision (the image and video processors of the EmbeddingGemma 2 configuration) | `bench/retrieval/venv.sh`: a venv under `work/` for the retrieval yardstick (a research tool, pinned by version there, not shipped, not in CI) | Apache-2.0 (pillow: MIT-CMU, torchvision: BSD-3-Clause) |
| torch | same | Apache-2.0, BSD-2-Clause, BSD-3-Clause, BSL-1.0, ISC, MIT, Zlib, LLVM exception (PyPI metadata) |
| clang-tidy | `tools/gates/requirements-tidy-macos.txt` | Apache-2.0 with LLVM exception (PyPI says "Apache 2.0") |
| clang-format | hook `clang-format` | Apache-2.0 with LLVM exception (PyPI says "Apache 2.0") |
| jsonschema, jsonschema-specifications, referencing, attrs, rpds-py | hook `offer` (jsonschema), `tools/tests/requirements.txt` (all five; the schema test of `tools/tests/test_gates_offer.py`) | MIT |
| typing-extensions | `tools/tests/requirements.txt` (needed by referencing before Python 3.13) | PSF-2.0 |
| astral-sh/ruff-pre-commit | `.pre-commit-config.yaml` | Apache-2.0 (the hook repository; ruff itself is MIT) |
| shellcheck-py/shellcheck-py | `.pre-commit-config.yaml` | MIT (the wrapper; ShellCheck itself is GPL-3.0, run as a separate program) |
| rhysd/actionlint | `.pre-commit-config.yaml` | MIT |
| zizmor | hook `zizmor` (PyPI package, pinned) | MIT |
| github.com/zricethezav/gitleaks/v8 | `.pre-commit-config.yaml` (gitleaks, built from this module path) | MIT |
| go (the Go toolchain) | `toolchain/go.toml`, `scripts/go.sh`: builds and tests `tona-app`; its standard library is linked into it | BSD-3-Clause |
| modernc.org/sqlite v1.63.0 (SQLite 3.54.1 with FTS5, transpiled to Go, no cgo) and the modules it links: modernc.org/libc v1.80.1 (incl. transpiled musl libc, go-netdb, NixOS/nixpkgs notices), modernc.org/mathutil v1.7.1, modernc.org/memory v1.12.1, golang.org/x/sys v0.51.0, github.com/dustin/go-humanize v1.1.0, github.com/google/uuid v1.6.0, github.com/remyoudompheng/bigfft, github.com/mattn/go-isatty v0.0.24, github.com/ncruces/go-strftime v1.1.0 | `app/go.mod` and `app/go.sum` (pinned by `h1:` hash), linked into `tona-app` (`release/licenses/go-app-LICENSES.txt`): the search index of #48 (`app/internal/index`) | BSD-3-Clause (modernc.org modules, golang.org/x/sys, uuid, bigfft); MIT (musl libc, go-netdb, NixOS/nixpkgs, go-humanize, go-isatty, go-strftime; sqlite-vec is not compiled in); SQLite itself is public domain |
| github.com/gen2brain/gav1d v0.4.1 (pure-Go AV1/AVIF decoder ported from dav1d, no cgo, zero transitive dependencies) | `app/go.mod` and `app/go.sum` (pinned by `h1:` hash), linked into `tona-app` (`release/licenses/go-app-LICENSES.txt`): in-process `.avif` image decoding on Linux, macOS, and Windows (`app/internal/extract`, issue #725) | BSD-2-Clause (`COPYING`) and Alliance for Open Media Patent License 1.0 (`PATENTS`) |
| golang.org/x/crypto v0.61.0, github.com/pkg/sftp v1.13.13, github.com/kr/fs v0.1.0 | `app/go.mod` and `app/go.sum` (pinned by `h1:` hash), linked into `tona-app` (`release/licenses/go-app-LICENSES.txt`): pure-Go SFTP remote backup target (#681) | BSD-3-Clause (golang.org/x/crypto, github.com/kr/fs); BSD-2-Clause (github.com/pkg/sftp) |
| golang.org/x/vuln/cmd/govulncheck | `toolchain/go.toml`, hook `govulncheck` (`go run` of this module path) | BSD-3-Clause |
| PDFium, native build of bblanchon/pdfium-binaries (release `chromium/8152`) | `toolchain/pdfium.toml`, `scripts/pdfium.sh`: `libpdfium.so`, `libpdfium.dylib`, or `pdfium.dll` next to `tona-parse` (`app/parse/`), linked through cgo and run only inside its sandbox. Shipped in Linux, macOS, and Windows releases; vendored full notices in `release/licenses/pdfium-LICENSES.txt` | BSD-3-Clause (PDFium); bundled: Apache-2.0 (abseil, highway, llvm-libc), BSD-style (FreeType project license, libjpeg-turbo IJG/BSD/zlib, libpng, OpenJPEG BSD-2-Clause, zlib, AGG), MIT (fast_float, simdutf, HarfBuzz, Little CMS), Unicode-3.0 (ICU), Boost (dragonbox); no copyleft |
| OpenSSL 3.5.10 (LTS release tarball, SHA-256 pinned in `scripts/ci-openssl-linux.sh` and `scripts/ci-openssl-windows.sh`, built static) | linked statically into Linux `tona` (`scripts/release-build.sh`, `scripts/release-build-linux-cuda.sh`) and Windows `tona.exe` (`scripts/release-build-windows.sh`); the release license files carry `release/licenses/openssl-LICENSE.txt` | Apache-2.0 (`release/licenses/openssl-LICENSE.txt`) |
| `cudart_static.lib` / `libcudart_static.a` of the pinned `cuda_cudart` archive (above) | linked into the Windows `tona-server.exe` and Linux CUDA `tona-server`; no CUDA shared library ships | Attachment A of the NVIDIA CUDA Toolkit EULA lists it as distributable |
| Homebrew `openssl@3` | `scripts/release-build-macos.sh`, linked statically into the macOS `tona` | Apache-2.0 (`release/licenses/openssl-LICENSE.txt`) |
| ccache 4.14.4 (distribution package on Linux; Homebrew on macOS; Windows release zip, SHA-256 pinned) | CI jobs of `.github/workflows/tests.yml` that compile: caches compiler output, runs only in CI, not shipped | GPL-3.0-or-later (run as a separate program; the output of the compiler is not affected) |
| casey/just 1.43.0 (release tarball, SHA-256 pinned) | `.github/workflows/tests.yml` (CI task runner, not shipped) | CC0-1.0 |
| CI container base images (`ubuntu:24.04`, `fedora:44`, pinned by `@sha256:` digest) | `.github/workflows/release.yml`, `tests.yml`, `fuzz.yml`, `scripts/release-verify-build.sh` (build/test environments, not shipped) | distribution open-source licenses (not shipped) |
| Remote backup integration test containers (`ghcr.io/versity/versitygw` v1.0.20, `docker.io/rclone/rclone` 1.73.5, pinned by `@sha256:` digest) | `scripts/test-backup-containers.sh`, CI job `backup-remote-integration` (test-only S3, WebDAV, and SFTP servers, not shipped, issue #681) | Apache-2.0 (`versitygw`), MIT (`rclone`) |
| Benchmark container images & test harnesses (`bench/polyglot/`, `bench/threshold/`: `jest`, `typescript`, `ts-jest`, `typing_extensions`, `bats-core`, `gradle`, `phpunit`, `junit`, `assertj`, `rxjava`, `org.json`) | local/offline evaluation containers only, never in CI or releases | MIT, ISC, Apache-2.0, BSD-2/3-Clause, PSF-2.0, EPL-2.0 (`org.json` in `java-prep/build.gradle`: JSON License, benchmark-only) |
| OpenSSL 4.1.0 (release tarball, SHA-256 pinned) | `scripts/ci-openssl4.sh`, CI job `engine-openssl4`: built in the job to test the updater against the 4.x series, not shipped | Apache-2.0 (`release/licenses/openssl-LICENSE.txt`) |
| actions/checkout, actions/setup-python, actions/cache, actions/attest, actions/attest-sbom, actions/upload-artifact, actions/download-artifact, actions/dependency-review-action | `.github/workflows/` | MIT |
| azure/login, azure/artifact-signing-action | `.github/workflows/release.yml` (Windows Authenticode signing via OIDC) | MIT |
| google-github-actions/auth | `.github/workflows/release-mobile.yml` (Google Play Internal Testing upload via GCP Workload Identity Federation OIDC, issue #739) | Apache-2.0 |
| github/codeql-action | `.github/workflows/codeql.yml`, `scorecard.yml` | MIT |
| ossf/scorecard-action | `.github/workflows/scorecard.yml` | Apache-2.0 |
| Android companion Gradle plugins & AndroidX stack (`com.android.application`, `org.jetbrains.kotlin.plugin.compose`, `org.jetbrains.kotlin.plugin.serialization`, `androidx.core:core-ktx`, `androidx.appcompat:appcompat`, `androidx.activity:activity-compose`, `androidx.lifecycle:lifecycle-runtime-ktx`, `androidx.lifecycle:lifecycle-runtime-compose`, `androidx.lifecycle:lifecycle-viewmodel-compose`, `androidx.compose:compose-bom`, `androidx.compose.ui:ui`, `androidx.compose.ui:ui-graphics`, `androidx.compose.ui:ui-tooling-preview`, `androidx.compose.ui:ui-tooling`, `androidx.compose.ui:ui-test-junit4`, `androidx.compose.ui:ui-test-manifest`, `androidx.compose.foundation:foundation`, `androidx.compose.material3:material3`, `androidx.compose.material3:material3-window-size-class`, `androidx.compose.material:material-icons-extended`, `androidx.navigation:navigation-compose`, `androidx.camera:camera-core`, `androidx.camera:camera-camera2`, `androidx.camera:camera-lifecycle`, `androidx.camera:camera-view`, `androidx.biometric:biometric`) | `mobile/android/gradle/libs.versions.toml` (native Android companion app, zero Google Play Services / Firebase / ML Kit) | Apache-2.0 |
| Android companion libraries & test harnesses (`com.google.zxing:core`, `com.squareup.okhttp3:okhttp`, `com.squareup.okhttp3:okhttp-sse`, `org.jetbrains.kotlinx:kotlinx-serialization-json`, `org.jetbrains.kotlinx:kotlinx-coroutines-android`, `org.jetbrains.kotlinx:kotlinx-coroutines-test`, `junit:junit`, `org.robolectric:robolectric`) | `mobile/android/gradle/libs.versions.toml` (`junit:junit` and `org.robolectric:robolectric` are test-only, not shipped) | Apache-2.0 (`junit:junit`: EPL-1.0, `org.robolectric:robolectric`: MIT, both test-only) |
