# 88 - Text mark for chat prose (AI Act Art. 50(2))

Research note, 2026-11-29. Status: design and code written; **unit tests, builds and all measurements are still pending**
(the machine queue was blocked by a long exclusive run when this was written). Sections marked *pending* have no numbers yet.
Not legal advice; legal basis: `research/86-legal-position.md` section 14 and `research/87-legal-verification.md`
(branches `research/legal-position`, `research/legal-verification`).

## 1. Scope

- In scope: chat prose of sampled requests. Out of scope (Commission guidelines C(2026) 7702 points 63, 68): source code,
  tool calls, reasoning, outputs under 200 tokens. The sampler therefore skips tokens inside `<think>` (the request starts
  inside it when thinking is on), inside `<tool_call>` blocks and inside fenced code (three backticks toggle). The gate is a
  pure function of the token sequence (`Cursor` in `engine/watermark/mark.h`), so the detector rebuilds it from text.
- Short outputs are marked too: the length is not known when the first token is drawn. The detector says "too short to tell"
  below 30 counted tokens.
- Greedy decoding (temperature 0) has no random draw and carries no mark; the sampler path is unchanged there (point 81,
  "technically feasible"). `TONA_DETERMINISTIC=1` only fixes pass widths; with greedy decoding the tokens are identical, with
  sampling the mark applies and the same seed gives the same tokens again.
- No request switch, no environment switch. Agent clients need none: code and tool calls are already exempt in the sampler.
  Decision: no API-level opt-out, because an opt-out that clients can send would let any client remove the duty from the provider
  (vLLM #58202 asks for exactly the opposite, an `enforce` option).

## 2. Prior art

| Source | What it is | Taken / not taken |
|---|---|---|
| vLLM #54053 (merged 2026-09-10), RFC #53916 | Gumbel-max sampler, detector, opt-out per request | not taken: Gumbel-max is deterministic for a fixed key and context, "catastrophic loss of diversity" (the RFC's own words); same prompt, same text |
| vLLM #70164 (open) | SynthID-Text tournament, depth 30; claims 99.5 to 100 % detection at 200 tokens, p <= 0.01, Qwen3-8B | taken: algorithm and depth |
| llama.cpp #28350 (open) | SynthID-Text sampler | read, not copied |
| SynthID-Text, Dathathri et al., Nature 634 (2024), Apache-2.0 reference | tournament sampling, keeps fresh randomness, deployed at scale | **chosen** |
| Kirchenbauer et al., arXiv 2301.10226 | green list; shifts the distribution (quality cost, tunable) | not taken: not distortion-free |
| Aaronson (Gumbel-max); Kuditipudi et al., arXiv 2307.15593 | distortion-free, robust to edits through key sequence alignment | not taken: deterministic given key, or costly alignment detection with a secret key sequence |
| DiPmark, arXiv 2310.07710 | distribution-preserving reweighting | same family; tournament has the better detection per token in the vLLM numbers |
| TextSeal arXiv 2605.12456, Sander et al. arXiv 2602.01428 | dual-key Gumbel-max restoring diversity, speculative decoding | candidate for later; the tournament needs no second key and works with speculative sampling as is |
| Code of practice on transparency (work copy `work/legal-sources/`) | layered marking, best effort; no single technique robust | the mark is one layer; no metadata layer in text |

Search: tools/papers/scan.py has no watermark topic; searched by hand with `gh search prs/issues` (vllm, llama.cpp) and the
arXiv API; window 2023-01..2026-11-29.

## 3. Scheme

SynthID-Text style reweighting, keyed by a public project key, 30 layers, context of the previous 4 tokens.

For the token after context `c`, with the sampler's distribution `p` over its candidates (after temperature, top-k, top-p):
for layers `l = 1..30` draw bits `g_l(x) = bit l of H(key, c, x)` (one 64-bit hash per candidate gives all layers), set
`G = sum_x p(x) g_l(x)` and `p(x) <- p(x) (1 + g_l(x) - G)`. Then draw from the result with the usual random numbers.

**Proof that each step keeps the model's distribution.** `1 + g - G >= 0` and `sum_x p(x)(1 + g - G) = 1 + G - G = 1`, so
each layer yields a distribution. With `g_l(x)` independent fair bits over the key, `E[g_l(x)] = 1/2` and `E[G] = 1/2`
given the earlier layers (layer l's bits are independent of the distribution built by layers before it), so
`E[p_l(x) | p_{l-1}] = p_{l-1}(x)`: the sequence is a martingale and the final distribution averages to `p` over the key.
The draw from it is then distributed as `p`. This is the tournament of Dathathri et al. for two candidates per match
(G.3 of their appendix). A context seen earlier in the same response is left unmarked, which keeps successive draws independent.
`test_one_layer_is_unbiased_exactly` enumerates all bit assignments for one layer; `test_step_keeps_the_distribution`
checks 30 layers by simulation.

**Speculative decoding.** The marked distribution replaces `p` before the acceptance test, and the MTP drafts are drawn
from the marked draft distribution as well, so acceptance stays high and the output distribution is exact for the marked step.
Drafts from the history or DFlash are fixed tokens and use the same test.

**Payload.** Presence only. "Generated by Tona" is what a hit under the Tona key means; no user, machine, time or prompt data.
A generator id in more bits is not added: it would need several keys and each key multiplies the false-positive tests.

**Key.** One public key compiled in (`kKey`). Anyone can detect, which is the purpose of Art. 50(2); anyone can also forge
or strip the mark (paraphrase, translation, re-tokenization, or computing marked text from the open code). Third-party detectability and
unforgeability cannot both hold with an open detector. The hash (MurmurHash3 finalizer) is not a cryptographic PRF.

**Detection.** Retokenize the text, rebuild the gates, for each prose position with a full context and a new context
count the set bits of the 30 layer bits of the token. Without the mark the sum is Binomial(30 n, 1/2); the p-value is the
exact tail. Verdict: p <= 1e-6 (divided by the number of tokenizers tried) "likely marked by Tona", fewer than 30 counted
tokens "too short to tell", else "no mark found". The false-positive rate of one test is at most 1e-6 on text the
mark never touched, by construction; checked on public-domain prose (section 5).

**Limits.** Retokenization of text that was edited changes tokens; each edited token spoils the next 4 contexts. Paraphrase,
translation and heavy rewriting remove the mark. Low-entropy text (lists, boilerplate, code comments) carries little signal.
Detection needs the tokenizer of the generating model (`tona detect` tries all installed models; the server route uses the loaded one).

## 4. Cost

Per marked step: 30 passes over the candidates (20 with top-k 20), a few microseconds; the unrestricted case (no top-k) costs
about 30 x vocabulary fused multiply-adds. *Pending*: decode tok/s before and after with `scripts/ab.py` (A: build of
origin/main, B: this branch; workload with sampling; plan to be written first), greedy and sampled.

## 5. Measurements (pending)

Planned with `scripts/wm_eval.py` (200 prose prompts, 500 tokens, server defaults for sampling):
detection rate at the first 100/200/500 tokens and for the whole text, after edits of 10 % and 30 % of the words, on the
unmarked arm (base build) and on public-domain windows; quality: mean -log p of the drawn token and mean entropy under the
model's own distribution, `TONA_WM_STATS=1`, marked against unmarked build, bootstrap over responses.
Unit-level results (synthetic model stand-in) come from `test_watermark` once it ran.
