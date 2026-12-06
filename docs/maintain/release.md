# Releases (maintainers)

How a release is built, checked, signed and published, and how the signing keys are kept.

A tag `vX.Y.Z` starts `.github/workflows/release.yml`: it builds Linux ROCm assets in the pinned Ubuntu 24.04 container (`glibc 2.39`, `g++-14`), Linux CUDA assets on Ubuntu 24.04 (`glibc 2.39`), macOS
assets on a macOS runner and Windows assets on a Windows runner (`build`, `build-linux-cuda`, `build-macos`, `build-windows`), joins the manifests (`manifest`, `scripts/release-merge.sh`), attests
every asset and creates a **draft** release. The workflow requires the six `APPLE_*` secrets for macOS Developer ID signing and notarization (failing closed if any is missing) and holds no minisign or publish secrets; it cannot sign the manifest or publish. The maintainer
checks the draft locally, signs `manifest.json` with minisign and publishes (`scripts/release-sign.sh`); `tona` trusts
that signature, the attestation is the second proof.

## Assets and install layout

Every file is its own asset; `manifest.json` maps each to its path and platform (`linux-x86_64-gfx1200`, `linux-x86_64-cuda`, `macos-arm64`,
`windows-x86_64`, `windows-x86_64-cuda`, `any`).

Linux ROCm (`linux-x86_64-gfx1200`, built by `scripts/release-build.sh`):

| Asset | Path in the manifest | Notes |
|---|---|---|
| `tona-server` | `bin/tona-server` | the ROCm server |
| `linux-x86_64-gfx1200-tona` | `bin/tona` | installed `tona` binary for AMD ROCm (`tona update` stays on `linux-x86_64-gfx1200`) |
| `linux-x86_64-gfx1200-tona-app` | `bin/tona-app` | local browser chat and notes app (Go static PIE) |
| `rocm-<lockhash12>-<lib>` | `runtime/<lib>` | ROCm libraries from the wheels of `toolchain/rocm-10.1.lock` (`<lockhash12>` = first 12 hex of its SHA-256) |
| `rocm-<lockhash12>-LICENSES.txt` | `runtime/LICENSES.txt` | licence texts of the shipped ROCm parts |
| `tona-LICENSES.txt` | `runtime/tona-LICENSES.txt` | MIT licence of Tona and compiled-in code (cpp-httplib, nlohmann/json, ports from llama.cpp/ggml) |
| `SHA256SUMS` | (not in the manifest) | all assets except `manifest.json` |
| `manifest.json`, `manifest.json.minisig` | (not in the manifest) | the signed manifest; the draft carries an unsigned one |

Linux CUDA (`linux-x86_64-cuda`, built on Ubuntu 24.04 `glibc 2.39` by `scripts/release-build-linux-cuda.sh`):

| Asset | Path in the manifest | Notes |
|---|---|---|
| `linux-x86_64-cuda-tona-server` | `bin/tona-server` | CUDA backend, fatbinary for `sm_80`, `sm_86`, `sm_89`, `sm_120`, `cudart_static` linked in |
| `linux-x86_64-cuda-tona` | `bin/tona` | installed `tona` binary for NVIDIA CUDA (Ubuntu 24.04 `glibc 2.39`, links neither ROCm nor CUDA; also fetched by `install.sh` on Linux) |
| `linux-x86_64-cuda-tona-app` | `bin/tona-app` | local browser chat and notes app (Go static PIE) |
| `install.sh`, `install.ps1` | (not in the manifest) | minimal bootstrap scripts copied from `scripts/` by `scripts/release-merge.sh` (attested, hashed in `SHA256SUMS`, and checked byte-equal to `scripts/` in `scripts/release-sign.sh`) |
| `linux-x86_64-cuda-tona-LICENSES.txt` | `bin/tona-LICENSES.txt` | Tona, vendored code, and the NVIDIA CUDA runtime notice |

macOS (Apple silicon, macOS 15+): prefix `macos-arm64-`, built by `scripts/release-build-macos.sh`.

| Asset | Path | Notes |
|---|---|---|
| `macos-arm64-tona-server` | `bin/tona-server` | Metal backend |
| `macos-arm64-tona.metallib` | `bin/tona.metallib` | Metal kernels, next to the server |
| `macos-arm64-libomp.dylib` | `bin/libomp.dylib` | Homebrew OpenMP, install name `@loader_path/libomp.dylib`, Developer ID signed and notarized |
| `macos-arm64-tona` | `bin/tona` | OpenSSL linked statically |
| `macos-arm64-tona-app` | `bin/tona-app` | local browser chat and notes app (Go static PIE) |
| `macos-arm64-tona-LICENSES.txt` | `bin/tona-LICENSES.txt` | Tona, vendored code, libomp, OpenSSL, embedded font licences |

Windows (x86-64, NVIDIA CUDA, compute capability 8.0+): prefixes `windows-x86_64-` (unified entry-point and CPU build) and `windows-x86_64-cuda-` (CUDA server), built by `scripts/release-build-windows.sh` (Git Bash on a Windows runner).

| Asset | Path | Notes |
|---|---|---|
| `windows-x86_64-tona.exe` | `bin/tona.exe` | unified Windows entry-point download (auto-detects NVIDIA GPU and installs `windows-x86_64-cuda`); OpenSSL linked statically |
| `windows-x86_64-tona-server.exe` | `bin/tona-server.exe` | CPU reference server (`windows-x86_64`) |
| `windows-x86_64-tona-app.exe` | `bin/tona-app.exe` | local browser chat and notes app (Go static PIE) |
| `windows-x86_64-tona-LICENSES.txt` | `bin/tona-LICENSES.txt` | Tona, vendored code, OpenSSL, embedded font licences, and Visual C++ runtime notice |
| `windows-x86_64-cuda-tona-server.exe` | `bin/tona-server.exe` | CUDA backend, fatbinary for `sm_80`, `sm_86`, `sm_89`, `sm_120`; the manifest check requires this name |
| `windows-x86_64-cuda-tona.exe` | `bin/tona.exe` | installed `tona.exe` for NVIDIA CUDA; OpenSSL linked statically |
| `windows-x86_64-cuda-tona-app.exe` | `bin/tona-app.exe` | local browser chat and notes app (byte-identical copy of `windows-x86_64-tona-app.exe`) |
| `windows-x86_64-cuda-tona-LICENSES.txt` | `bin/tona-LICENSES.txt` | Tona, vendored code, OpenSSL, embedded font licences, notes on the CUDA runtime and the Visual C++ runtime |

The Mac has no `runtime/`, and neither has Windows. Official macOS release binaries are Developer ID signed and notarized
(local dry-runs without `TONA_REQUIRE_SIGNING=1` still use ad-hoc signing). Homebrew packages are unpinned, so the attestation is the proof there
(`release-verify-build.sh` rebuilds Linux only). The same holds for Windows: the Visual Studio of the runner image is not
pinned by this repository (OpenSSL, the CUDA archives and the toolkit are, with hashes), so the attestation is the proof
there; `TONA_RELEASE` still makes the PE files deterministic (`/Brepro`, `/pathmap`).

### macOS Developer ID signing and notarization (required)

The `build-macos` job in `.github/workflows/release.yml` runs in the protected `release` environment, signs
(`TONA_REQUIRE_SIGNING=1`) and notarizes all four macOS release binaries (`macos-arm64-tona`,
`macos-arm64-tona-server`, `macos-arm64-libomp.dylib`, `macos-arm64-tona-app`), and fails closed if any of the six
environment secrets below is missing. Local dry-runs of `scripts/release-build-macos.sh` without
`TONA_REQUIRE_SIGNING=1` still use ad-hoc signing:

| Secret | Purpose |
|---|---|
| `APPLE_CERT_P12_BASE64` | Base64-encoded Developer ID Application `.p12` certificate |
| `APPLE_CERT_PASSWORD` | Password for the `.p12` archive |
| `APPLE_SIGNING_IDENTITY` | Common name of the certificate (e.g. `Developer ID Application: ...`) |
| `APPLE_API_KEY_BASE64` | Base64-encoded App Store Connect API `.p8` key for `notarytool` |
| `APPLE_API_KEY_ID` | App Store Connect API key ID |
| `APPLE_API_ISSUER_ID` | App Store Connect API issuer UUID |

### Protecting release signing secrets

Both `build-macos` and `build-windows` are bound to the protected GitHub Actions `release` environment (`environment: release`), restricted to `v*` tags. All six `APPLE_*` secrets and the three Azure OIDC identifiers (`AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_SUBSCRIPTION_ID`) live in that environment rather than as global repository secrets, so no non-tag workflow or pull request can use them. Minisign keys never enter GitHub Actions and stay offline on the maintainer's machine. See [CODE_SIGNING_POLICY.md](../../CODE_SIGNING_POLICY.md).

### Windows Authenticode signing (Azure Artifact Signing)

`build-windows` authenticates via GitHub Actions OIDC (`azure/login`, no static Azure secret) to the Azure Artifact Signing account `tobiasnawa-signing` (`https://neu.codesigning.azure.net`, certificate profile `tobiasnawa-public`, `Public Trust`), signs all six Windows `.exe` binaries (`windows-x86_64-*` and `windows-x86_64-cuda-*`) with SHA-256 and an RFC 3161 timestamp (`http://timestamp.acs.microsoft.com`), verifies every signature with `Get-AuthenticodeSignature` (fail closed), and refreshes `manifest.json` and `SHA256SUMS` after signing.

### Windows runtime files

No DLL ships. Linked in: the C runtime (`/MT`, `CMAKE_MSVC_RUNTIME_LIBRARY` in the `TONA_RELEASE` block of
`engine/CMakeLists.txt`), the CUDA runtime (`CUDA::cudart_static`, listed in Attachment A of the CUDA Toolkit EULA) and
OpenSSL 3.5.10 (static libraries from the pinned tarball, `scripts/ci-openssl-windows.sh`; `licenses/openssl-LICENSE.txt` goes into the licence asset). Still imported, and not shipped:

| Import | From | What happens without it |
|---|---|---|
| Windows system DLLs | Windows | n/a |
| `nvcuda.dll` | NVIDIA display driver | no GPU, `tona setup` finds no backend |
| `vcomp140.dll` (OpenMP) | Visual C++ Redistributable | `tona.exe` installs it from Microsoft (`installer/core/vcredist.cpp`: signature check, then run, administrator rights asked by Windows) |

The build runs `dumpbin /dependents` on all three programs (`tona-server.exe`, `tona.exe`, `tona-app.exe`) through `scripts/release_imports.py` and fails on any other DLL.
A file that may ship later (after its licence is cleared) is added in two places: `RELEASE_DLLS` in
`scripts/release_imports.py` and `WINDOWS_RUNTIME_FILES` in `scripts/release-build-windows.sh`; it then ships as
`bin/<name>` next to the programs. All shipped `.exe` binaries are Authenticode-signed and RFC 3161 timestamped via Azure Artifact Signing.

```
~/.local/share/tona/
  versions/<version>/bin/…           programs, RUNPATH $ORIGIN/../lib
  versions/<version>/lib -> ../../runtime/rocm-<lockhash12>
  runtime/rocm-<lockhash12>/…        shared by all versions with the same lock file
  current -> versions/<version>      the systemd user unit starts current/bin/tona-server
```

## Installation without a checkout

`tona` alone (the release page download) carries the model catalog (`toolchain/models.toml`) and expert profiles
(`toolchain/profiles/`), generated by `tools/gen_installer_data.py`. Steps (`installer/core/release_steps.cpp`):

1. **Release:** `check_for_update` and `install_release` of `engine/update/`: signature of `manifest.json` against the
   compiled-in keys, size and SHA-256 of every asset, then the layout above. No valid signature, no install.
   `TONA_UPDATE_BASE`, `TONA_INSTALL_DIR` apply.
2. **Model and drafter** into `<root>/models/<id>/` (`--models-dir`) from Hugging Face at the pinned revision, resumed
   from `<file>.part`, checked against the catalog; a wrong file is deleted. `--model-from DIR` verifies and links an
   existing download.
3. **Expert profile** to `<root>/profiles/`, **API key** to `~/.config/tona/api-key` (0600).
4. **Systemd user unit** `~/.config/systemd/user/tona-server.service` (`installer/core/unit.cpp`):
   `ExecStart=<root>/current/bin/tona start --foreground` and nothing else of the settings, `MemorySwapMax=0`,
   `Restart=on-failure` after 30 s, at most three starts in ten minutes. `tona start --foreground` reads `tona.conf`,
   sets `MemoryMax` of the unit to the RAM limit (recommended: installed RAM minus 6 GB) and becomes `tona-server`
   (`engine/client/foreground.cpp`), so a change of settings never rewrites the unit, and an update moves `current` and
   restarts it. `systemctl --user enable` only with autostart (`--autostart`, default off). On macOS the LaunchAgent runs
   the same command. `scripts/tona-service.sh` writes a unit for a checkout.
5. **Settings and link:** `~/.config/tona/tona.conf`; links `tona` in `~/.local/bin` into
   `current/bin/tona` (`tona app` launches `current/bin/tona-app`; if not in PATH the installer prints the line for bash, zsh, fish; it edits no profile).

Expected from the base system, not shipped: glibc, libstdc++, libgcc_s, libgomp, OpenSSL. `env -i ldd
versions/<v>/bin/tona-server` must resolve every ROCm library next to the programs.

## Sources of the LGPL libraries

`librocm_sysdeps_elf.so.1` (elfutils 0.195, LGPL-3.0-or-later or GPL-2.0-or-later) and `librocm_sysdeps_numa.so.1`
(numactl 2.0.19, LGPL-2.1) are unmodified AMD builds from the pinned wheels, separate shared objects a user can replace.
Source: AMD TheRock tag `therock-10.1`, <https://github.com/ROCm/TheRock/tree/therock-10.1> (recipes in
`third-party/sysdeps/linux/elfutils/` and `.../numactl/`; tarballs
<https://sourceware.org/elfutils/ftp/0.195/elfutils-0.195.tar.bz2> and
<https://github.com/numactl/numactl/releases/download/v2.0.19/numactl-2.0.19.tar.gz>; AMD mirror
`https://rocm-third-party-deps.s3.us-east-2.amazonaws.com/`). Versions and licences of all bundled libraries:
`licenses/rocm-sysdeps.txt`.

`libgomp.so.1` / `libomp.so` (one file, SONAME `libomp.so`) ships under both names; the system `libgomp` lacks
`__kmpc_*`. `scripts/release-build.sh` fails through `scripts/release_needed.py` when `tona-server` needs a library that
is neither shipped nor base system (libc, libm, libstdc++, libgcc_s, loader); test `tools/tests/test_release_needed.py`.

## Licence texts

`licenses/` holds checked-in texts with a pinned source URL (commit) in each header; nothing is downloaded at build time.
Pins: ROCm/llvm-project `d6f6cb69...`, ROCm/rocm-systems `7da43026...` (submodules of the TheRock tag). Research:
`research/28-release-licenses.md`; `tools/tests/test_release_licenses.py` checks the markers.

On every ROCm version change (new `toolchain/rocm-*.lock`):

- [ ] Read the new pins from the TheRock tag (`compiler/amd-llvm`, `rocm-systems`, glog and fmt submodules of
  `projects/rocprofiler-register/external`); update the header URLs.
- [ ] Diff licence files at the new pins against `licenses/` (`llvm/LICENSE.TXT`, `libhsakmt/LICENSE.md`, glog
  `COPYING`, fmt `LICENSE`, `amd/device-libs/LICENSE.TXT`, `COPYRIGHT.regex`, `BLAKE3/LICENSE`) and the excerpts
  (xxhash.cpp, regcomp.c, ConvertUTF.cpp, UnicodeNameToCodepointGenerated.cpp, MD5.cpp, elfio.hpp, topology.c,
  virtgpu_drm.h); check line ranges.
- [ ] `grep -rL 'Part of the LLVM Project'` in llvm/lib and clang/lib for new third-party code.
- [ ] `strings` and `nm -D` on every shipped library for `hsaKmt`, `GLOG_`, `fmt::`, `ELFIO`, `__ockl_`, new vendor
  names; compare `ldd` with the previous list.
- [ ] Compare the wheels' licence files (`share/doc/hip`, `amd_comgr`, `rocr`, `rocprofiler-register`) with upstream at
  the pins; `hip/LICENSE.md` must still be there.
- [ ] Check `licenses/rocm-sysdeps.txt` against the recipes of the new tag.
- [ ] `release-build.sh`, read the top of `LICENSES.txt`; `just test` passes.

## The release build

`scripts/release-build.sh OUTDIR` builds HEAD from `git archive` with `-DTONA_RELEASE=ON`: `RUNPATH` `$ORIGIN/../lib`
only; `-ffile-prefix-map` for source tree, build directory, toolchain venv and `ROCM_PATH`; `-Wdate-time -Werror`;
`SOURCE_DATE_EPOCH` = commit time; Build ID = SHA-1 of the content. Without the option the default build is
unchanged. Builds from different directories are identical; `work/`'s toolchain must match the commit's
`rocm-10.1.lock` (checked).

## Release steps

The first release prints `0.1.0` (`release-next.py --first-version`) with hand-written notes; afterwards the version is
computed from the log since the last `vX.Y.Z` tag.

1. **Prepare.** `main` green, `BENCHMARKS.md` current. `scripts/release-next.py` reads `git log <last tag>..HEAD` (PR
   titles, `tools/gates/pr_title.py`), applies SemVer (header of the script, versioning section of `CHANGELOG.md`) and
   prints the version, a draft section and the `git tag` line; `--write` puts the draft below `## [Unreleased]`. Choose
   `seq` (last published plus one). Edit the notes in `CHANGELOG.md` (`## [X.Y.Z] - YYYY-MM-DD`, empty `[Unreleased]`
   above): short lines on what users get, what breaks, security fixes with CVE. The first release names the key IDs
   (first line of `release/main.pub`, `release/backup.pub`). Notes are fixed once the tag is pushed
   (`scripts/release-build.sh` copies them into the signed manifest; no section, no build: `scripts/release_notes.py`).
2. **Tag.** `git tag -s vX.Y.Z && git push origin vX.Y.Z` (not below the proposal; only admins can tag).
3. **Wait** for workflow `release` (15 to 30 min): draft with assets and attestations.
4. **Rebuild locally (required):** `scripts/release-verify-build.sh vX.Y.Z` compares SHA-256 of every Linux asset and
   writes a proof into `~/.local/state/tona/release/`. `release-sign.sh` refuses without it. A mismatch: do not sign
   (`diffoscope`, `readelf`). macOS and Windows assets cannot be rebuilt here and keep the attestation check only.
   Before signing, read the changes to `scripts/release-*`, `engine/update/keys.h` and `release/*.pub` since the last tag in
   your editor. Anything you did not make yourself: do not sign.
5. **Test.** Install the draft into a scratch `~/.local/share/tona`, start `tona-server`, run `scripts/golden.sh compare`.
   On a Mac: `macos-arm64-tona`, `tona start`, one request (Metal library found, no Homebrew path left). On Windows (clean
   user, no CUDA Toolkit): `windows-x86_64-tona.exe`, setup, `tona start`, one request, `tona status`.
6. **Sign and publish:** `scripts/release-sign.sh vX.Y.Z --seq N --yubikey` (`--expires-days D` default 180, `--severity
   security`, or `--pubkey release/backup.pub` with the backup YubiKey). It checks attestations, hashes and `seq`,
   writes `manifest.json`, signs on the YubiKey 5 PIV Ed25519 key (`slot 9c`, PIN + two hardware touches via
   `scripts/release_sign_yubikey.py`), verifies against the key compiled into `tona` with `minisign -V -H`, uploads,
   asks again, publishes and verifies the published files.
7. **Afterwards**, on a second machine: `tona` shows the update, or by hand the commands below.
8. **Package managers (optional):** generate the Homebrew Tap formula (`tobias-nawa/homebrew-tap`) and WinGet manifests (`microsoft/winget-pkgs`) directly from the published `SHA256SUMS`:

   ```sh
   python3 scripts/release-packaging.py --version X.Y.Z --sums SHA256SUMS --out work/tmp/pkg
   ```

   This writes `homebrew/Formula/tona.rb` (with automatic shell completion install via `tona completions`) and `winget/manifests/t/tobias-nawa/tona/X.Y.Z/tobias-nawa.tona*.yaml`.

Signature: minisign prehashed (`ED`, BLAKE2b-512); trusted comment exactly `tona schema=1 seq=<seq> version=<version>`.
Hardware keys: `release/main.pub` (primary YubiKey 5 PIV `slot 9c`) and `release/backup.pub` (backup YubiKey 5 PIV
`slot 9c`), both generated on-chip (`--algorithm ED25519 --pin-policy ONCE --touch-policy ALWAYS`) and compiled into
`engine/update/keys.h`. File-key fallback (tests/dry-runs): `minisign -S -s <key> -m manifest.json -t "<trusted comment>"`.

### Check a release by hand (users)

```sh
# 1. The maintainer's signature (assets manifest.json and manifest.json.minisig).
#    The key is the second line of release/main.pub; its ID (first line) is in the notes of the first release.
minisign -V -H -P <public key of release/main.pub> -m manifest.json
# 2. The build attestation: which workflow built the file, from which commit
gh attestation verify tona --repo tobias-nawa/tona \
    --signer-workflow tobias-nawa/tona/.github/workflows/release.yml
```

`sha256sum -c SHA256SUMS` checks the manifest's hashes. A release without `manifest.json.minisig` is a draft.

### Dry run without GitHub

`release-build.sh` (Linux), `release-build-macos.sh` (Mac), `release-build-windows.sh` (Git Bash, Visual Studio x64
environment, CUDA toolkit), `release-merge.sh` joins them. The release workflow itself cannot run on a pull request; the
job `release-build-windows` of `tests.yml` runs the Windows script on every pull request that changes the release
scripts, the updater or the build files, with version 0.0.1 and without publishing. On a Mac newer than macOS 15
`release-build-macos.sh` refuses; `--allow-newer-deps` builds a dry run that is never released. A dry-run version needs a
changelog copy with a `## [0.0.1]` section:

```sh
scripts/release-build.sh /var/tmp/tona-dry --version 0.0.1 --changelog-file /var/tmp/changelog-dry.md
minisign -G -W -p /var/tmp/test.pub -s /var/tmp/test.key          # test key without a password
scripts/release-sign.sh v0.0.1 --seq 1 --local /var/tmp/tona-dry --key /var/tmp/test.key --pubkey /var/tmp/test.pub --no-builtin-check
```

All platforms: `scripts/release-merge.sh /var/tmp/tona-dry-all /var/tmp/tona-dry /var/tmp/tona-dry-macos /var/tmp/tona-dry-windows`, then
`release-sign.sh --local /var/tmp/tona-dry-all`. Notes: `scripts/release_manifest.py get --manifest manifest.json
changelog`. Test keys never go into `engine/update/keys.h`.

## Keys

Two key pairs known to `tona`: the **main key** signs releases; the offline **backup key** only replaces the main key.
`tona` picks the key by the ID in the signature.

### Create them

```sh
mkdir -p -m 700 ~/.minisign
minisign -G -p release/main.pub   -s ~/.minisign/tona-main.key       # asks twice for a password
minisign -G -p release/backup.pub -s ~/.minisign/tona-backup.key
chmod 600 ~/.minisign/tona-*.key
```

- Password per key: at least six random Diceware words or 20 random characters.
- Put the second line of each `.pub` (base64 key) into `engine/update/keys.h` (main and backup slot) and commit both
  `.pub` files; `release-sign.sh` refuses keys not in `keys.h`. Key IDs (first lines) go into the first release's notes.

### Back them up (offline)

1. Copy each `*.key` to two labelled USB sticks in two places.
2. The **backup key** lives only on the sticks: delete it from `~/.minisign/`.
3. Passwords: password manager plus paper in a sealed envelope next to the sticks, never beside the key in one cloud
   account.
4. Test the restore in a clean directory: `echo test > t && minisign -S -s tona-main.key -m t && minisign -V -p
   release/main.pub -m t`. Repeat after every key or password change and yearly.

### Replace the main key (lost, leaked or old)

Installed programs accept both keys, so a backup-signed release is accepted everywhere.

1. Create a new main and backup key; put both into `engine/update/keys.h` **instead of** the old ones; commit, tag.
2. Sign the draft with the old backup key, handing the script the previous release's keys:
   `git show vPREV:engine/update/keys.h > /var/tmp/keys-prev.h`, `git show vPREV:release/backup.pub >
   /var/tmp/backup-prev.pub`, then `scripts/release-sign.sh vX.Y.Z --seq N --key <old backup key> --pubkey
   /var/tmp/backup-prev.pub --keys-h /var/tmp/keys-prev.h --severity security`.
3. Then sign with the new main key; store the new backup key offline; destroy the old ones.

Installs that have not updated still trust a stolen old main key: announce it (notes, security advisory) and keep
`--severity security`.

### Both keys lost or stolen

Installed copies cannot learn a new key. Generate new keys, put them into `keys.h`, release from source, and tell users
(README, advisory, notes, new key IDs) to reinstall by hand (`git clone`, `scripts/setup.sh`, `just build`, or download
and `minisign -V -H -P <key>`); old installs report "signature invalid" and keep running. If stolen, treat every release
since the theft as suspect (`research/27-updates-signing.md`, "Decision").

## When something goes wrong

- **`build-windows` fails on `release_imports`:** a program imports a DLL that does not ship; link it statically or clear its licence and use the hook above.
- **Workflow fails on disk space:** the runner needs about 20 GB ("Free disk space" prints `df`).
- **`release-verify-build.sh` differs:** do not sign; build twice locally with two `--work` directories; if those differ,
  a path or time slipped into `engine/CMakeLists.txt`.
- **A published release is wrong:** releases are immutable; publish a fixed version with a higher `seq` (`--severity
  security` if needed).
