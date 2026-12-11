# Security audits

Periodic and pre-release security audit reports for Tona, produced with the reusable `security-audit` skill
([tools/agent_files/security-audit.md](../../../tools/agent_files/security-audit.md)).

## Published reports

| Date | Scope | Pinned commit | Critical / High / Medium / Low / Info | Report |
|---|---|---|---|---|
| `2026-12-11` | Pre-v1.0.0 final 6-expert delta audit (backup restore, Windows DLL search order, macOS installer pin, native audio, Lookback isolation, Go `1.27.5`) | `64a6c4db` (verified `aba55020`) | 0 / 0 / 2 / 1 / 0 (3/3 remediated and verified) | [2026-12-11-pre-v1.0.0-final-delta.md](2026-12-11-pre-v1.0.0-final-delta.md) |
| `2026-12-10` | Pre-v1.0.0 full-stack (A1 to A5, mobile, audio, WebView, device tokens) and GPU kernel verification (CUDA, HIP, Metal) | `89b4ec15` (verified `17f8579b`) | 0 / 9 / 17 / 17 / 5 (48/48 remediated and verified) | [2026-12-10-pre-v1.0.0.md](2026-12-10-pre-v1.0.0.md) |
| `2026-12-08` | Pre-v1.0.0 full-repository audit (A1 to A5, plus `#609` local-scope delta) | `58040243` / `27e4bfcf` (verified `5e75fbf7`) | 0 / 3 / 10 / 6 / 1 (20/20 remediated and verified) | [2026-12-08-v1.0.0-pre-release.md](2026-12-08-v1.0.0-pre-release.md) |
| Pre-v1.0.0 | Threat-model and trust-boundary review across server, updater, installer, GPU backends, and `tona-app` (PRs `#354`, `#394`, `#395`, `#397`, `#398`, `#409`) | v1.0.0 baseline | Tracked directly in PRs | [SECURITY.md](../../../SECURITY.md#security-reviews) |

## Running a new audit

1. Follow the `security-audit` skill ([tools/agent_files/security-audit.md](../../../tools/agent_files/security-audit.md))
   and its checklist ([audit-checklist.md](../audit-checklist.md)) against a pinned commit SHA.
2. Save the finished report as `docs/security/audits/YYYY-MM-DD-<scope>.md`.
3. Add a row to the table above and update the remediation log as findings are fixed and re-tested.
4. Keep reports free of private paths, hostnames, IP addresses, personal names, secrets, and active process lists
   (`tools/gates/measurement_privacy.py`).

Vulnerability reporting and threat model: [SECURITY.md](../../../SECURITY.md).
