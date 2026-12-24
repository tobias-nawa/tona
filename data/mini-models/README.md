# Mini-model headers

Headers of the real models, from which `tools/make_mini_model.py --from-header` builds the mini models
([docs/contribute/testing.md](../../docs/contribute/testing.md#the-mini-model)). Each `*.header.gguf.xz` is a GGUF file without tensor data,
xz-compressed: metadata, tokenizer, chat template and tensor directory. No weights.

| File | Source (Hugging Face, pinned revision) | License | Text |
|---|---|---|---|
| `coder.header.gguf.xz` | `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-Coder-GGUF` @ `bba88856f8c3c0c9e40e45f82d05e228b814ac43`, `IQ1_M` parts 1 and 2 (tensor directory) | Qwen Community License 1.0 | [licenses/qwen-community-1.0.txt](licenses/qwen-community-1.0.txt) |
| `coder-mtp.header.gguf.xz` | `ggml-org/Qwen3.8-Flash-Next-GGUF` @ `91fb00353e766eb43944ed223665ea4fb87dad47`, `mtp-Qwen3.8-Flash-Next-Q8_0.gguf` | Qwen Community License 1.0 | same |
| `ornith.header.gguf.xz` | `ornith-ai/Ornith-1.5-35B-A3B-GGUF` @ `12393612fd4f730ff5aadc23e9b8f9648aa49ceb`, `Ornith-1.5-35B-Q4_K_M.gguf` | MIT, Copyright (c) 2026 deepreinforce.ai | [licenses/mit-ornith.txt](licenses/mit-ornith.txt) |
| `bolt.header.gguf.xz` | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB-GGUF` @ `e0fecb69cb3e5e4c5e8a056fa2aec98c78e91246`, `NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf` | OpenMDW-1.1 | [licenses/openmdw-1.1.txt](licenses/openmdw-1.1.txt) |
| `qwen4.header.gguf.xz` | `ggml-org/Qwen4-35B-A3B-GGUF` @ `06c1bf24df22f0045948928730f4ac8169a81f30`, `Qwen4-35B-A3B-Q4_K_M` parts 1 to 3 (tensor directory) | Apache-2.0 | [LICENSES/Apache-2.0.txt](../../LICENSES/Apache-2.0.txt) |
| `inkling.header.gguf.xz` | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` @ `f0da1097633dd7c2f5733e4077cff861be122245`, `Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf` | none: only hyperparameters and tensor names of the model (facts), with a tokenizer of our own | MIT (ours) |
| `ministral.header.gguf.xz` | `mistralai/Ministral-3-14B-Instruct-2512-GGUF` @ `74fac473c43357d7fb2671713608183cc72496d0`, `Ministral-3-14B-Instruct-2512-Q4_K_M.gguf` | Apache-2.0 | same |
| `kolibri.header.gguf.xz` | `Aleph-Alpha/Bienenelfe-1.1-GGUF` @ `cb4221b53ebed8ef81fa90f2047cb909e7938d3c`, `Bienenelfe-1.1-IQ2_XS-GSQ-RCO-2.25bpw.gguf` | Apache-2.0 | same |

The files match the pins in [toolchain/models.toml](../../toolchain/models.toml) (size and SHA-256 checked before the
export). The keys `general.license*`, `general.repo_url` and `general.quantized_by` of the source stay in each header;
the quantizer's `quantize.*` and `split.*` keys are removed.

These files are not under the MIT license of Tona. Each carries the license of the model it comes from. The license
texts are copied unchanged from the publisher's repository.

- **Qwen Community License 1.0.** Copying and distribution are allowed if the notice and the text go with the copies
  (`licenses/qwen-community-1.0.txt`). Condition 2 (a separate license for a model-as-a-service or AI work assistant
  business) binds whoever uses the Software commercially, not this repository.
- **MIT.** Distribution is allowed with the copyright and permission notice. The publisher's Hugging Face repositories
  ship no license file; the text comes from the publisher's code repository `ornith-ai/Ornith-1` and the declaration
  is in the GGUF metadata ([evidence](../../research/2026-11-25-ornith-license.md)). The licenses of the model it builds
  on are not stated.
- **Apache-2.0.** Distribution is allowed with a copy of the license and the notices of origin, which stay in the
  header keys (`LICENSES/Apache-2.0.txt` is the text). Since the headers were regenerated no header carries a vocabulary, merge list or chat template of a publisher: the
  tokenizer of every one is our own (`tools/mini_model/synthetic_tokenizer.py`, byte tokens and placeholders) because the publisher's use policy
  is not a license we can redistribute under.
- **OpenMDW-1.1.** Distribution is allowed if a copy of the agreement and the notices of origin stay with it.

The two tie models `coder-ties` and `qwen4-ties` have no header of their own: they are built from the Coder and Qwen4 headers with
all indexer keys set to zero, so every block of the indexer scores exactly 0 (`tools/make_mini_model.py`, `TIES`).
