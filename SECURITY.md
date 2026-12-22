# Security

## Threat model

`tona-server` has no accounts: anyone who reaches its port and holds the key (or no key is set) can use it.

### Assets

| Asset | Where | Note |
|---|---|---|
| Model files | `~/.local/share/tona/models/`, `work/models/` | public weights; the risk is tampering |
| API key | `~/.config/tona/api-key` | 256-bit hex, mode 0600, by `tona setup` |
| Source code and prompts | request bodies, RAM prompt cache, SSD checkpoints (`TONA_PROMPT_CACHE`: dir 0700, files 0600), `TONA_DUMP_DIR` (every `/v1/messages` body, umask mode, off by default) | a checkpoint is a function of the prompt |
| The machine | GPU, VRAM, RAM | a hung kernel resets the GPU and takes the desktop with it |
| Project memory | `<lookback cache>/projects/`: one 0600 file per API key and project in a 0700 folder; off by default | only the user's own sentences, never tool output or files; a text that looks like a secret is refused; deleted text is erased from the file; `[tona:no-memory]` and "forget that" take notes away, nothing adds authority | 
| tona-app token and chats | `~/.config/tona/app-token`, `~/.local/share/tona/app/chats/` | token 256-bit hex, mode 0600, refused when wider; chat files 0600 in a 0700 folder |

### Trust boundaries

| Boundary | Holds | Does not hold |
|---|---|---|
| Network listener | `127.0.0.1:8662`; on loopback a foreign `Host` or `Origin` gets 403 (`TONA_ALLOWED_ORIGINS` adds origins); `0.0.0.0` only if you choose "other PCs, with a key" and a key exists; the server refuses to bind non-loopback without an API key unless `--allow-no-auth` is explicitly passed; `/status` also requires the API key on non-loopback binds | `TONA_USE=server` does not change the bind. No TLS: with "other PCs" key and prompts travel as plain HTTP. `/health` needs no key; on loopback `/status` needs no key and shows project, session, agent and role names; `/v1/*` needs a key |
| API key | one shared key, constant-time compare, `x-api-key` or `Authorization: Bearer`, 16+ characters; `/v1/*` and non-loopback `/status` checked | key file mode is not checked; no per-user rights |
| Update path | daily signed update checks enabled by default during `tona setup` (opt out via the Finish screen checkbox, `--updates off`, or `c` in `tona`); installs require user confirmation; manifest read only after a minisign signature (prehashed, BLAKE2b-512) verifies against the keys compiled in (`engine/update/keys.h`): the main key signs, the backup key stays offline; lower sequence number or expired manifest refused; size and SHA-256 checked twice; HTTPS only. A compromised release page can withhold updates or offer old signed ones (refused), not an unsigned file. ([docs/use/update.md](docs/use/update.md), [docs/maintain/release.md](docs/maintain/release.md#keys), [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)) | the signing key is the root of trust; if it leaks, installations accept its releases until one signed with the backup key ships |
| Model downloads | `huggingface.co` over HTTPS at a pinned commit, SHA-256 from `toolchain/models.toml` | `tona-server` loads any GGUF path; only installer and `tools/get_model.py` downloads are verified |
| GGUF and request parsing | GGUF loader, API parsers, chat renderer, output parser and update parsers run under libFuzzer with ASan and UBSan (`just fuzz`, [docs/contribute/development.md](docs/contribute/development.md)) | fuzzing proves nothing; a malicious GGUF can attack the server, hence pinned models |
| Chat templates | rendered in C++ per model family; the GGUF's Jinja template is not executed ([docs/how-it-works.md](docs/how-it-works.md)) | other template formats are unsupported, not sandboxed |
| tona-app listener | `127.0.0.1:8667` by default (`--lan` or `--host` expands the bind only when requested); every request needs its `Host`, a foreign `Origin` or cross-site Fetch Metadata gets 403; `/api/` needs a session cookie (HttpOnly, SameSite=Strict, random id in memory) from the token ([app/README.md](app/README.md#security)) | the sign-in link holds the token in its fragment; the browser history may keep it (`tona app --new-token` replaces the token) |
| Coding agents | `tona claude`, `opencode`, `junie`, `pi` run with your rights; Claude Code starts in `acceptEdits` (`TONA_MODE`) | no sandbox; the agent and you decide what it may touch |

### Out of scope

- **TLS in the server:** use an SSH tunnel (`ssh -N -L 8662:127.0.0.1:8662 user@host`, client at `http://127.0.0.1:8662`) or
  a TLS reverse proxy in front of the loopback port.
- **Several users on one machine:** one server, one key, one cache. Run one server per user.
- **A hostile local user:** whoever reads your files reads the key and checkpoints.
- **Side channels** (cache-hit timing, GPU and cache contention).

### What counts as a vulnerability

Counts, on a default installation or documented setting: a remote or cross-site request that works without the key or past
the `Host`/`Origin` guard; reading or writing files outside the directories above; memory corruption or code execution
from a request, a pinned GGUF or an update manifest; an update that installs without a valid signature or goes back to an
older release; a secret in a log, a file with a wider mode than stated, or the key in a URL.

Does not count: the out-of-scope items (plain HTTP on a network you opened, another local user, a crash from a GGUF you
wrote), a missing key on a loopback-only server, an agent doing what you allowed, findings without a reproduction.

## Supply-chain and man-in-the-middle defenses

How Tona protects source code, builds, releases, updates, and downloads from tampering or interception.

### Supply-chain defenses

| Layer | Protection | Where it is enforced |
|---|---|---|
| Dependencies and toolchains | Every GitHub Action, build container (`@sha256:...`), ROCm/CUDA/MSVC archive, and package is pinned to an exact commit SHA, hash, or tag and recorded with its license | `tools/gates/dependencies.py`, [docs/contribute/licenses.md](docs/contribute/licenses.md), `.github/workflows/*.yml` |
| Workflow security | Workflows run under `actionlint`, `zizmor`, and `tools/gates/workflows.py` (blocks `github.event.*` injection, self-hosted runners, and LLM actions). Outside pull requests require maintainer approval before CI runs | `.github/workflows/check.yml`, `.pre-commit-config.yaml` |
| Repository governance | Maintainer account uses hardware FIDO2 multi-factor authentication and hardware-backed SSH commit/tag signing (`ed25519-sk`). `.github/CODEOWNERS` protects workflows, CI gates, updater, installer, release scripts, and `engine/core/`; `main` requires green CI (`check-ok`, `tests-ok`, `pr-meta-ok`, CodeQL) | `.github/CODEOWNERS`, [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) |
| Build provenance | Official binaries are built only on GitHub-hosted runners from `v*` tags in the protected `release` environment, published to immutable GitHub Releases, and accompanied by cryptographic build attestations (`actions/attest`). Linux binaries are locally rebuilt and SHA-256 matched against the CI draft before signing | [.github/workflows/release.yml](.github/workflows/release.yml), `scripts/release-verify-build.sh` |
| Hardware-backed signing | Release manifests (`manifest.json`, covering every asset's size and SHA-256) are signed offline with a non-exportable PIV Ed25519 key stored on a hardware YubiKey (`touch` required per signature); a separate offline backup YubiKey handles key rotation (`release/main.pub`, `release/backup.pub`). Windows binaries are signed via Microsoft Azure Artifact Signing over short-lived GitHub OIDC (no static key in CI); macOS binaries are Apple Developer ID signed and notarized | `engine/update/keys.h`, [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md), [docs/maintain/release.md](docs/maintain/release.md) |
| Static, dynamic, and binary checks | Release binaries are built and verified for `FORTIFY_SOURCE=3`, stack protector, CET, PIE, full RELRO, and non-executable stack; runtime library imports are allow-listed; API, GGUF, chat, and update parsers run under libFuzzer with ASan and UBSan on every PR (60 s) and nightly (30 min); `gitleaks` scans staged changes and full history | `tools/check_hardening.py`, `scripts/release_imports.py`, `scripts/fuzz.sh`, `.github/workflows/fuzz.yml` |

### Man-in-the-middle defenses

- **Updates (`tona update` and daily signed checks, enabled by default during `tona setup` with opt-out via the Finish screen checkbox or `--updates off`; installs require confirmation):** Uses HTTPS only, verifies the offline minisign signature (prehashed BLAKE2b-512) against the Ed25519 public keys compiled into the binary (`engine/update/keys.h`), rejects expired manifests and lower sequence numbers (rollback protection), and verifies asset size and SHA-256 twice (on download and before switching). Even an attacker who controls both DNS and a certificate authority cannot forge a valid update.
- **Model downloads (`tona setup`, `tools/get_model.py`):** Download over HTTPS from pinned Hugging Face commits and verify the full SHA-256 digest against `toolchain/models.toml` before accepting a file.
- **Local API and browser app:** Both `tona-server` (`127.0.0.1:8662`) and `tona-app` (`127.0.0.1:8667`) bind to loopback by default with `Host`/`Origin` checks. For remote access across a network, use an SSH tunnel (`ssh -N -L 8662:127.0.0.1:8662 user@host`) or a TLS reverse proxy rather than plain HTTP.

### Verify a release yourself

Anyone can independently verify a downloaded release asset against both GitHub build provenance and the offline hardware minisign signature:

```sh
# 1. Verify GitHub build provenance attestation (proves the file came from .github/workflows/release.yml)
gh attestation verify <asset-file> --repo tobias-nawa/tona

# 2. Verify the offline hardware minisign signature on manifest.json
minisign -Vm manifest.json -p release/main.pub -H

# 3. Match the asset SHA-256 against manifest.json (or SHA256SUMS)
sha256sum -c SHA256SUMS --ignore-missing
```

Full verification steps and platform signature checks (`codesign`, `spctl`, `Get-AuthenticodeSignature`): [docs/maintain/release.md](docs/maintain/release.md#check-a-release-by-hand-users).

## Assurance case

Tona's security requirements are defined by the threat model and trust boundaries above. The architecture is documented in [docs/how-it-works.md](docs/how-it-works.md) and [docs/architecture/](docs/architecture/model-architectures.md).

### Secure design principles

| Principle | How Tona applies it |
|---|---|
| Fail-safe defaults | `tona-server` and `tona-app` bind to `127.0.0.1` by default, automatic update installation is off (daily signed checks enabled by default during setup only notify and can be opted out via the Finish screen checkbox or `--updates off`), non-loopback binds refuse to start without an API key unless `--allow-no-auth` is passed, and unknown GGUF architectures fail closed at load |
| Complete mediation | Every `/v1/*` request (and `/status` on non-loopback binds) checks the API key with constant-time comparison; every `tona-app` `/api/*` request checks `Host`, `Origin`, Fetch Metadata, and an `HttpOnly` `SameSite=Strict` session cookie |
| Least privilege | Installations run per-user with no root or administrator privileges (`engine/update/install.cpp` refuses root); API keys (`~/.config/tona/api-key`) and app tokens (`~/.config/tona/app-token`) are stored separately from config and logs with mode `0600` and can be rotated without recompiling |
| Economy of mechanism | Chat templates run as compiled C++ per model family instead of executing arbitrary Jinja code from GGUF files; the updater parses a minimal JSON manifest only after verifying an offline Ed25519 minisign signature |
| Defense in depth | Release downloads require HTTPS with TLS 1.2+ certificate verification, offline YubiKey 5 PIV minisign signatures, double SHA-256 verification, sequence rollback checks, GitHub build provenance attestations, and native OS code signing |

### Countering common implementation weaknesses

| Weakness class | Mitigations in Tona |
|---|---|
| Memory corruption and undefined behavior | C++23 compiled with `-Wall -Wextra -Werror` (`/W4` on MSVC), `clang-tidy` (`cert`, `bugprone`, `clang-analyzer`), CodeQL, ASan + UBSan unit tests (`engine-sanitizers`), libFuzzer + ASan + UBSan on API, GGUF, chat, image, and update parsers (`scripts/fuzz.sh`), and release hardening (`FORTIFY_SOURCE=3`, stack protector, CET, PIE, full RELRO, no executable stack verified by `tools/check_hardening.py`) |
| Invalid or untrusted inputs | Allowlist validation for URLs (`https://` only outside loopback tests in `engine/update/url.cpp`), `Host`/`Origin` headers, GGUF header and tensor bounds, image formats (`STBI_ONLY_PNG`/`JPEG`/`GIF` with dimension caps), and API parameters |
| Web and cross-site attacks (`tona-app`) | Strict response headers (`Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY` in `app/internal/server/guard.go`), cross-site Fetch Metadata rejection, and random in-memory session IDs |
| Supply-chain and credential leaks | Hash/SHA-pinned dependencies (`tools/gates/dependencies.py`), weekly Dependabot monitoring (`.github/dependabot.yml`), `gitleaks` secret scanning on commits and full history, `actionlint` + `zizmor` workflow checks, and hardware FIDO2 2FA |

### Security reviews

A threat-model and trust-boundary security review was completed prior to v1.0.0 across the server, updater, installer, GPU backends, and `tona-app` (covering shutdown/cancel races, non-loopback authentication enforcement, GGUF bounds checks, credential file permissions, Windows argument quoting and atomic writes, and hardware-backed release signing in pull requests `#354`, `#394`, `#395`, `#397`, `#398`, and `#409`).

Periodic and pre-release audit reports follow the `security-audit` methodology ([tools/agent_files/security-audit.md](tools/agent_files/security-audit.md)) and are indexed in [docs/security/audits/README.md](docs/security/audits/README.md).

## Code signing

Official release signing, build provenance, and key revocation are documented in
[CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md). Network activity and local data handling are documented in
[PRIVACY.md](PRIVACY.md).

**Cryptographic agility and post-quantum posture:**

- **Transport (TLS):** Releases link OpenSSL 3.5+, which supports hybrid post-quantum `X25519MLKEM768` key exchange when negotiated with the remote server.
- **Integrity hashes:** Artifact `SHA-256` digests and minisign `BLAKE2b-512` pre-hashes retain >= 128-bit post-quantum security margin.
- **Offline release signatures:** Current releases are signed with Ed25519 keys stored on YubiKey 5 PIV hardware tokens; the versioned manifest (`schema=1`) allows transitioning to hybrid `Ed25519 + ML-DSA-65` dual signatures once hardware tokens and upstream tooling support ML-DSA.

## Supported versions

Only the latest release.

## Reporting a vulnerability

No public issue. Use GitHub private reporting (**Security and quality** tab, **Report a vulnerability**) or write to
[tobias@tobiasnawa.com](mailto:tobias@tobiasnawa.com). Include the affected release or commit and what an attacker gains.

We need:

- **A reproduction you ran yourself**, minimal, on the latest release or `main`. Reports without one are closed without
  reply.
- **Whether AI tools helped.** Allowed, but you must have verified every claim; fabricated reports are closed without
  reply, repeated ones lead to a block.

You get:

- A first reply within 7 days.
- Coordinated disclosure: fix and advisory public within 90 days by default (sooner if the fix is ready or the flaw is
  exploited), date agreed with you. 90 days is not a promise of a fix.
- A CVE through GitHub ([repository security advisories](https://docs.github.com/en/code-security/security-advisories/working-with-repository-security-advisories/about-repository-security-advisories))
  and public credit in the published advisory and release notes unless you request anonymity.
- Severity judged by this threat model.

The step-by-step maintainer response runbook (triage, private fork fix, regression test, disclosure timeline, and `--severity security` release) is documented in [docs/maintain/maintainer.md](docs/maintain/maintainer.md#3-security-report). Resolved advisories and reporter credits are published in the repository's [Security advisories](https://github.com/tobias-nawa/tona/security/advisories).
