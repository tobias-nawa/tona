# Text mark: what Tona marks and how to check a text

Tona marks the prose it writes with a statistical mark (EU AI Act Art. 50(2)). The mark is in the choice of words, not in
metadata, so it survives copy and paste. Design, proof and measurements:
[research/88-text-watermark.md](../../research/88-text-watermark.md).

## Check a text

```sh
tona detect answer.txt                 # score, tokens, false-positive rate, verdict
cat answer.txt | tona detect -         # standard input
tona detect --json a.txt b.txt         # one JSON line per file
tona detect --model <file.gguf> a.txt  # a tokenizer of your choice (default: all installed models)
curl -s localhost:8662/v1/watermark/detect -d '{"text": "..."}'   # the loaded model's tokenizer
```

| Verdict | Meaning |
|---|---|
| likely marked by Tona | p-value at most 1e-6 (divided by the number of tokenizers tried): a text without the mark reaches this once in a million |
| no mark found | the text may be human, from another system, edited too much or too predictable |
| too short to tell | fewer than 30 tokens counted; texts under about 200 tokens give weak evidence |

The detector needs the tokenizer of the model that wrote the text.

## What carries the mark

| Output | Marked |
|---|---|
| prose of a sampled answer (temperature above 0, the default) | yes |
| source code in fenced blocks, tool calls, reasoning | no |
| greedy answers (temperature 0), and `TONA_DETERMINISTIC=1` with temperature 0 | no: there is no random choice to carry it |

There is no switch to turn it off. The mark says only that Tona generated the text: no user, machine, time or prompt data.

## How reliable detection is

The mark is a bias in the choice between likely words, so its strength depends on how much choice the model has (its
entropy per token, measured in nats — a measure of word variety). Share of marked texts that `tona detect` finds (p at most 1e-6), from a simulation of the scheme that
matches the measurement on the reference model (about 0.3 nats per token at the default sampling; 24 % found at 500
tokens measured, 17 % simulated):

| Entropy per token | 200 tokens | 500 | 1000 | 1500 |
|---|---|---|---|---|
| 0.3 nats (reference model, default sampling) | 1 % | 17 % | 69 % | 96 % |
| 0.6 nats | 55 % | 100 % | 100 % | 100 % |
| 1.0 nats | 100 % | 100 % | 100 % | 100 % |

Short answers of a focused model are rarely detectable; long free-form text is. Unmarked text is flagged in about one in a
million tests by construction (0 of 350 texts in the check). Higher detection would need a mark that changes the
distribution of the words (a green list), which Tona does not do. For free-form text the Commission's code of practice
accepts a lower reliability than for other outputs; this mark is one layer, not proof of origin.

## Limits

- The key is public and compiled in, so anyone can check a text, and anyone can forge or strip the mark. Third-party
  detection is the purpose of Art. 50(2).
- Paraphrase, translation and heavy editing remove it; each edited token weakens the next four.
- Predictable text (lists, boilerplate) carries little signal.
- The answer's quality is the model's: each step draws from the same distribution as without the mark.
- `TONA_WM_STATS=1` makes the server print per answer the model's own probability of the tokens drawn (measurement only).
