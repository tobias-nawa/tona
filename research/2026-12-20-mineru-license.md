# MinerU 2.5 Pro: licence evidence and offer decision (read 2026-12-20)

## Short answer

Tona may offer it. The model card is tagged Apache-2.0; the MinerU project licence is Apache-2.0 plus two terms that do
not apply to a local app. No territory exclusion, no research-only clause.

## Sources and snapshots

| Source | Revision | Snapshot |
|---|---|---|
| Model card `opendatalab/MinerU2.5-Pro-2605-1.2B` (YAML `license: apache-2.0`; no LICENSE file in the repository) | `08aaea840498d49ce16247b6263196cf02814885` | `research/snapshots/mineru-2.5-pro/model-card.md` (inline images removed) |
| Project licence `opendatalab/MinerU` `LICENSE.md` | `2f078fc678dcc1d89e19ac31e826d86845f58a1e` (2026-04-17, still the last change to the file when `master` was `b9dce50f`, 2026-12-14) | `research/snapshots/mineru-2.5-pro/LICENSE.md` |
| GGUF files `mradermacher/MinerU2.5-Pro-2605-1.2B-GGUF` (card tag apache-2.0) | `f58cafd53d1e625097e33cebef7649c903608aa1` | sizes and SHA-256 in `toolchain/models.toml` |

## The two project terms

1. A separate commercial licence is required once you and your affiliates exceed 100 million monthly active users or
   USD 20 million total monthly revenue.
2. A service offered online to third parties based on MinerU must say, in its interface or public documentation, that
   MinerU is used.

Breach of either ends the licence. Tona is a local app and free, so neither applies. Tona names the model and its
publisher in `docs/contribute/licenses.md`, the model list and the licence page anyway.

## Open points

- The model card does not say whether the project terms cover the weights. Reading the stricter way costs nothing here.
- The project licence changed four times in March and April 2026 (AGPL-3.0, then Apache-2.0 plus terms); the pinned
  commits above are the evidence for the state read.
- The plain MinerU 2.5 (2509) is tagged AGPL-3.0 and is not offered.
- Base models: Qwen2-VL-2B-Instruct vision encoder and Qwen2-0.5B, both Apache-2.0.
