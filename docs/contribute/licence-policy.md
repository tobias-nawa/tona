# Licence policy

What may enter the repository and the release, under which licence. Unclear means: do not use it.

Tona is MIT, free and non-commercial. Licences are named by [SPDX identifier](https://spdx.org/licenses/). Rules marked
**[legal check]** rest on a legal judgment nobody has confirmed; follow them as written until the maintainer decides.

## The decision

| Class | Meaning |
|---|---|
| **Allow** | use it; list it in [licenses.md](licenses.md); no further step |
| **Condition** | use it only when every condition in the row holds; say so in the pull request |
| **Never** | do not add it; there is no exception list |

Every rule below uses these three words. A licence not named in a table is **Never** until the maintainer adds it.

## 1. Our code and docs

| Rule | Class |
|---|---|
| Your contribution is MIT; opening the pull request confirms the statement of the template (inbound = outbound, GitHub ToS D.6). No CLA, no DCO. | Allow |
| Code, text or tables copied or ported from another project: only when its licence is in the **Allow** list of section 2 (code) or section 5 (text, data). The file header names project, version, licence and copyright; the file is listed in `engine/third_party/README.md`; the licence text goes to `LICENSE-<name>`. | Condition |
| Code taken from a pull request, issue, gist or forum post without a licence statement | Never |
| Code read for ideas only: write your own, name the source in the comment or the "Prior art" section | Allow |
| Figures, plots and long quotes of papers and web pages | Never (link and cite; short quotes with source) |

**AI-assisted contributions.** You answer for every line ([CONTRIBUTING.md](../../CONTRIBUTING.md#ai-tools)). Before you
open the pull request:

1. Your tool's terms allow you to license its output under MIT.
2. The output reproduces no foreign code or text: search two or three distinctive identifiers, constants or sentences of
   every new file in the project you suspect (a ported kernel, a table, a docs paragraph); check licence headers and
   copyright lines inside the generated text.
3. No generated table or list (word lists, token lists, constants) comes from a source without a licence.
4. The pull request says `AI use:` and carries the `Assisted-by:` lines.

Copyright in output without human authorship is unsettled. **[legal check]** Until then, the MIT claim rests on your
own selection, review and edit of the output.

## 2. Dependencies linked or shipped in a release

Everything that ends up in a release archive or an installer binary: C++ libraries (linked, vendored, fetched),
runtime libraries, Go or Python code that ships, JavaScript, fonts and images of an app, and programs bundled next to
`tona`.

| Licence (SPDX) | Class | Conditions |
|---|---|---|
| MIT, MIT-0, BSD-2-Clause, BSD-3-Clause, ISC, 0BSD, Zlib, BSL-1.0, Unlicense, CC0-1.0, PSF-2.0, NCSA, Unicode-3.0 / Unicode-DFS-2016, blessing | Allow | copyright notice and licence text go into `tona-LICENSES.txt` |
| Apache-2.0, Apache-2.0 WITH LLVM-exception | Allow | licence text in `tona-LICENSES.txt`; the library's `NOTICE` file (if it has one) is copied unchanged into the same file; a changed file carries a change note |
| OFL-1.1 (fonts) | Allow | font shipped inside the app, not sold alone; licence text and copyright shipped; a modified font drops the reserved name |
| GCC-exception runtime (`GPL-3.0-or-later WITH GCC-exception-3.1`: libstdc++, libgcc) | Allow | the system or toolchain runtime, dynamic or static; never other GPL parts of the toolchain |
| glibc and other system libraries under LGPL | Allow | linked dynamically, not shipped; the release does not bundle them |
| MPL-2.0 | Condition | file-level copyleft: use the project unmodified; ship the licence text and a link to the exact source tag in `tona-LICENSES.txt`; a file you change under MPL stays MPL and its source is published |
| EPL-2.0, CDDL-1.0 | Condition | same as MPL-2.0; secondary licences and patent terms read first **[legal check]** |
| LGPL-2.1, LGPL-3.0 | Condition | a shared library, never linked statically and never copied into a source file; ship the licence text and the source link; the user can replace the library. A release that is signed and self-updating needs the maintainer's decision first **[legal check]** |
| Dual licences (`MIT OR GPL-2.0`, `Apache-2.0 OR BSD-2-Clause`) | Condition | take the permissive option; write that option into licenses.md |
| A permissive licence with an extra clause (a field-of-use or attribution-in-UI clause) | Condition | the maintainer reads the text; the clause is named in licenses.md |
| GPL-2.0, GPL-3.0, AGPL-3.0 | Never | also not as a bundled separate program next to `tona` **[legal check]** (aggregation) |
| SSPL-1.0, BUSL-1.1, Elastic-2.0, Commons Clause, PolyForm Noncommercial, any "source available" or "fair code" licence | Never | |
| CC-BY-NC, CC-BY-ND, any non-commercial or no-derivatives term, JSON licence ("good, not evil") | Never | |
| No licence file, "all rights reserved", a licence only in a README or a card tag | Never | use another library or write our own |
| OpenSSL 1.x (OpenSSL + SSLeay licence) | Never | OpenSSL 3.x is Apache-2.0 (Allow) |

**Compatibility.** All Allow licences can be combined into an MIT-licensed program. The combined binary is not MIT as a
whole: `tona-LICENSES.txt` states each part under its own licence. Apache-2.0 and GPL-2.0 do not combine (one more
reason GPL is Never). Patent clauses of Apache-2.0 end for whoever sues over a patent in the work; this does not bind
users of Tona.

**Shipping notices.** Each release ships `tona-LICENSES.txt`: the MIT text of Tona, then one section per shipped
third-party part with project, version, licence text, copyright line and, for Apache-2.0, the NOTICE text
(`scripts/release-build.sh`, `scripts/release-build-macos.sh`, `tools/tests/test_release_licenses.py`). ROCm parts
stay in their `LICENSES.txt`. A new shipped dependency adds its text to the release script and a test marker in the same
pull request.

**Pins.** Unmodified, pinned by hash or SHA, listed ([section 7](#7-enforcement)). Vendored code is taken unchanged
and checked by SHA-256.

## 3. Build, test and development tools (not shipped)

Compilers, linters, formatters, test runners, CI actions, pre-commit hooks, scripts that run on a developer machine.

| Licence | Class | Conditions |
|---|---|---|
| Every Allow and Condition licence of section 2 | Allow | listed and pinned |
| GPL, LGPL, MPL | Allow | the tool runs as a separate program or Python package from its own environment; none of its code or output code is copied into the repository or a release; not imported by shipped code |
| AGPL-3.0, SSPL-1.0, BUSL-1.1 | Never | |
| No licence file | Never | exception only for a hook repository that holds just a `.pre-commit-hooks.yaml` manifest, when the tool it runs is permissive; the case is named in licenses.md **[maintainer decision]** |
| A tool whose terms forbid use for open-source or AI work | Never | |

Generated output of a tool (formatted code, compiled objects, coverage data) is ours; do not commit output that embeds
tool code (a template runtime, a generated parser with a licence header) without its licence.

## 4. Models the installer offers or downloads

Models are not part of Tona. `tona setup` and `tools/get_model.py` fetch them from their publisher under the model's
own licence. Records: `data/modeldb/models/` (`license.verified` is true only when the licence text itself was read).

| Licence | Class | Conditions |
|---|---|---|
| Apache-2.0, MIT, BSD, OpenMDW-1.1, CC-BY-4.0 | Allow | name and link shown in the details (key `i`) |
| Custom open-weight licence (Qwen Community License 1.0, Gemma terms, Llama community licence, NVIDIA Open Model License, Tencent Hy, LFM Open License, OpenRAIL-M, Swift Open License and similar) | Condition | the licence text was read and recorded; the user can lawfully use the model in the way Tona uses it; name and link are shown **before** the download; the user confirms when the text has conditions on use (acceptable use policy, a field-of-use limit, a user or revenue threshold, a click-through or gated download); Tona never skips a publisher's gate, so a gated model needs the user's own acceptance and token |
| Non-commercial or research-only (CC-BY-NC-4.0, Qwen Research, Apple AMLR, CircleStone NC) | Condition | does not lower the model verdict (project rule: Tona is free and downloads from the publisher); the installer shows a clear notice ("private or research use only") and the user confirms **[legal check]**: whether a user running Tona at work counts as commercial use is the user's question; the notice must not suggest otherwise |
| A licence that excludes the EU or a territory the user lives in | Never | the user is not licensed; the verdict stays blocked |
| No licence, "not stated", a card tag without a text | Never | not offered until the publisher states a licence we have read; a tag that contradicts the card text counts as unclear |
| Weights that carry a licence of their own base model (fine-tunes, requantizations, expert-pruned copies) | Condition | the strictest of the chain applies; the base licence is recorded next to the derivative |

**What Tona redistributes.** Nothing by default: users download from the publisher. Tona publishes weights (a requantized
or pruned derivative on Hugging Face, a mirror, a release asset) only when all hold:

1. The licence grants copy, modify and distribute, derivatives included. For a chain of derivatives, every licence in it
   does.
2. A verbatim copy of each licence and every required notice goes with the files; the card names the base model, the
   changes and the licence.
3. Naming and attribution conditions are met (a required prefix or "Built with" line; no use of the publisher's name as
   ours; the model name shown where a threshold clause demands it).
4. The usage restrictions (acceptable use policy, field-of-use limits) are passed on to the user in the card.
5. The maintainer approves the publication in an issue.

Whether model weights are protected by copyright at all, and whether a licence on them is a copyright licence or a
contract, is open. **[legal check]** We treat the licence as binding in every case.

Header files of models in `data/mini-models/` follow the same rule: licence text next to the file, source and revision
named.

Outputs of a model are covered in [section 6](#6-generated-content-committed-to-the-repository).

## 5. Data in the repository

Test data, benchmark prompts and corpora, word lists, images, audio, screenshots, expert profiles.

| Licence | Class | Conditions |
|---|---|---|
| Own work (written by us, synthetic, generated by a program of ours) | Allow | preferred; says so in the folder's README |
| CC0-1.0, public domain, MIT, BSD, Apache-2.0, PSF-2.0 | Allow | licence text next to the file |
| CC-BY-4.0, CC-BY-3.0 | Allow | author, source, licence and changes in the folder's README; part of `tona-LICENSES.txt` when shipped |
| CC-BY-SA | Condition | only in a folder of its own, never shipped in a release, never mixed into a file of another licence; attribution and the same licence for adapted data **[legal check]** (does using it as test input make an adaptation?) |
| Text or code under GPL or another copyleft | Never | a corpus of such files is a distribution of them |
| CC-BY-NC, CC-BY-ND, "research use only", "free for non-commercial" | Never | |
| No licence, scraped web text, a dataset whose card gives none, private chat logs | Never | |
| A dataset we use but do not copy (downloaded by a script at run time) | Condition | the script pins the source and its hash; the dataset's licence is read and named in the folder's README; nothing of it is committed, not even excerpts, unless its licence is Allow |

Synthetic data we write ourselves is the default for prompts and fixtures. For code corpora, take permissive projects only,
keep their licence text and copyright lines (`bench/corpus/LICENSE-python.txt` is the pattern).

**Personal data: none.** No names, e-mail addresses, phone numbers, keys, tokens, host names or home paths of real
people or machines, no recordings or photos of real people, no voice samples of a real person (written consent of the
person is not enough for a voice sample that could be cloned: do not commit it). Logs and measurement files are cleaned
before they are committed (`tools/gates/measurement_privacy.py`).

Images: our own screenshots and drawings (MIT), or CC0 and CC-BY with attribution. No third-party logos or product
images beyond a name in text.

## 6. Generated content committed to the repository

Docs, tests, data, images and code that a tool or model wrote.

| Who | Checks |
|---|---|
| The contributor | The tool's terms allow MIT. The text reproduces nothing foreign (section 1, point 2). The terms of the **model that generated it** allow the output to be committed under MIT: some open-weight licences limit use of outputs, for example to train or improve other models, or demand a name or notice. The file or folder names the model, its licence and the date. |
| The contributor, for data | A dataset generated from a model with a non-commercial or research-only licence is **Never** for the repository. A dataset generated from a model with a custom licence is a **Condition**: the output clause was read and fits MIT; named in the folder's README. **[legal check]** whether the output of such a model carries the model's licence at all. |
| The contributor, for images and audio | Generated pictures and voices follow the generator's terms and contain no real person, no logo, no recognisable third-party work; a voice imitating a real person is **Never**. |
| The reviewer | Opens the `AI use:` line and the files it names; spot-checks distinctive passages; asks for the source of any table or list without one. The maintainer decides when unsure. |
| The maintainer | Decides every [legal check] item; records the decision in this file. |

Research notes and measurement files may quote short model outputs and prompts from our own runs. They do not quote
text from other people's issues, cards or chat logs beyond a short cited line.

## 7. Enforcement

| Mechanism | What it does |
|---|---|
| `tools/gates/dependencies.py` (hook, CI) | Refuses an unpinned dependency and any name missing from [licenses.md](licenses.md); a model needs `revision`, `sha256` and a `license` text in `toolchain/models.toml` |
| [licenses.md](licenses.md) | One row per dependency: name, where, licence (as the package declares and the text says), read on what date; a shipped part also names its place in `tona-LICENSES.txt` |
| `tools/tests/test_release_licenses.py` | Checks the markers of the release licence texts |
| Pull request text | The checkbox "no new dependency, or it has an accepted issue, a pin and a row in licenses.md"; `AI use:` line; for a model, the licence link and the verdict from `data/modeldb/` |
| Review | The reviewer checks the licence against this page: SPDX id, class, conditions, that the text was read and not only the tag |
| Unclear licence | Do not use it. Open an issue with the label `decision`, quote the licence text, name the open question. Meanwhile the dependency, data or model stays out; replace it with our own work or a clearly licensed alternative |
| Changed licence of a pinned project | A bump of a pin rereads its licence file; a change to a class of **Never** removes the dependency in the same pull request |

Not enforced by a tool today: that the licence column is true, that the class fits this page, that a shipped part's text
reaches `tona-LICENSES.txt` for a new library, and the model rules of section 4 in the installer. A review does these.

## Sources read

Texts in this repository: `LICENSE` (MIT), `licenses/llvm-LICENSE.TXT` (Apache-2.0 WITH LLVM-exception),
`licenses/openssl-LICENSE.txt` (Apache-2.0), `data/mini-models/licenses/qwen-community-1.0.txt`,
`openmdw-1.1.txt`, `mit-ornith.txt`, [research/42-model-licenses.md](../../research/42-model-licenses.md),
[research/46-code-provenance.md](../../research/46-code-provenance.md). All other SPDX ids are named by their list
entry at <https://spdx.org/licenses/>; their full texts were not reread for this page.

Guidance used: [Linux Foundation, generative AI](https://www.linuxfoundation.org/legal/generative-ai),
[GitHub Terms of Service D.6](https://docs.github.com/en/site-policy/github-terms/github-terms-of-service#6-contributions-under-repository-license).
