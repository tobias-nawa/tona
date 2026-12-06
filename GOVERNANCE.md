# Governance

How Tona makes decisions, assigns roles, handles contributions, and maintains continuity.

## Model

Tona is a single-maintainer open-source project led by Tobias Nawa (`@tobias-nawa`). The maintainer makes final decisions on scope, architecture, dependencies, security advisories, and releases. Technical decisions are recorded in GitHub issues, pull requests, and `docs/`.

## Roles and responsibilities

| Role | Who | Responsibilities |
|---|---|---|
| Project maintainer | Tobias Nawa (`@tobias-nawa`) | Triage issues, accept proposals (`accepted` label), review and squash-merge pull requests, run GPU checks (`maintainer-verify`), handle security reports and CVE coordination, sign and publish releases, manage repository settings and `.github/CODEOWNERS` |
| Backend owner | Listed in `.github/CODEOWNERS` and `engine/backends/<name>/AGENTS.md` (currently `@tobias-nawa` for `hip`, `cuda`, and `metal`) | Maintain kernels, tests, documentation, and CI health for one hardware backend ([docs/maintain/maintainer.md](docs/maintain/maintainer.md#4-backend-contribution)) |
| Contributor | Any community member | Open bug reports and proposals, submit pull requests that pass automated gates and tests, and disclose AI tool use ([CONTRIBUTING.md](CONTRIBUTING.md)) |

Maintainer accounts require hardware FIDO2 two-factor authentication (2FA) and hardware-backed SSH signing (`ed25519-sk`) for commits and release tags ([CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)).

## Decision process and code review

1. Features, performance work, new models, and new backends start with a GitHub issue and wait for the `accepted` label before review.
2. Every change to `main` enters through a pull request with required CI checks (`check-ok`, `tests-ok`, `pr-meta-ok`, CodeQL) and maintainer review.
3. Engine and backend changes also require `maintainer-verify` (golden checks and hardware measurements).
4. Review requirements and rejection criteria are documented in [docs/contribute/verification.md](docs/contribute/verification.md#reviewing-a-pull-request-from-someone-else) and [docs/maintain/maintainer.md](docs/maintain/maintainer.md#2-pull-request-review).
5. Disagreements are resolved on the relevant GitHub issue or Discussion with the technical rationale written down.

## Access continuity and succession

Tona currently has one maintainer (`@tobias-nawa`, bus factor 1). Adding a second maintainer and independent backend owners is planned after v1.0 ([docs/roadmap.md](docs/roadmap.md)).

To keep the project operating if the maintainer becomes unavailable:

- Repository administration recovery credentials, domain and DNS records, and the offline backup minisign key (`release/backup.pub`, stored separately from `release/main.pub`) are kept in an offline recovery lockbox with handoff instructions so a designated successor can take over GitHub administration, issue triage, pull request merges, and release signing within 7 days.
- Release key rotation using the backup key is documented in [docs/maintain/release.md](docs/maintain/release.md#replace-the-main-key-lost-leaked-or-old).
- If no successor continues the project, the MIT license ([LICENSE](LICENSE)) lets anyone fork and maintain Tona under the same terms.

## Contribution rights

Contributions follow inbound-equals-outbound licensing under the MIT License ([LICENSE](LICENSE)) and GitHub Terms of Service section D.6. Every pull request includes the plain rights confirmation in [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md), verified in CI by `tools/gates/pr_text.py` and copied into the squash-merge commit on `main`. No separate CLA or `Signed-off-by` trailer is required ([CONTRIBUTING.md](CONTRIBUTING.md#rights-and-dependencies)).

## Code of conduct

All community spaces follow the Contributor Covenant v2.1 in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
