# Security audits

Periodic and pre-release security audit reports for Tona, produced with the reusable `security-audit` skill
([tools/agent_files/security-audit.md](../../../tools/agent_files/security-audit.md)).

## Published reports

| Date | Scope | Pinned commit | Critical / High / Medium / Low / Info | Report |
|---|---|---|---|---|
| Pre-v1.0.0 | Threat-model and trust-boundary review across server, updater, installer, GPU backends, and `tona-app` (PRs `#354`, `#394`, `#395`, `#397`, `#398`, `#409`) | v1.0.0 baseline | Tracked directly in PRs | [SECURITY.md](../../../SECURITY.md#security-reviews) |

## Running a new audit

1. Follow the `security-audit` skill ([tools/agent_files/security-audit.md](../../../tools/agent_files/security-audit.md))
   and its checklist ([audit-checklist.md](../audit-checklist.md)) against a pinned commit SHA.
2. Save the finished report as `docs/security/audits/YYYY-MM-DD-<scope>.md`.
3. Add a row to the table above and update the remediation log as findings are fixed and re-tested.
4. Keep reports free of private paths, hostnames, IP addresses, personal names, secrets, and active process lists
   (`tools/gates/measurement_privacy.py`).

Vulnerability reporting and threat model: [SECURITY.md](../../../SECURITY.md).
