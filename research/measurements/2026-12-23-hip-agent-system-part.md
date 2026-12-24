# Agent request with a long system part: reuse after a refused RAM stash, HIP (#1644)

Question: an agent sends the same system part (about 8.4K tokens) with a new user text in every request. When no whole
copy of the conversation fits in RAM, does the second request reuse the system part from the file that the first request
wrote to the SSD, and how long does the prompt take against a start without that file?

## Plan (written before the runs)

- Script: `work/tmp/proof_agent.sh` (not in the repository). One server start ("agent arm"): request 1 is the system text
  plus user text A, then 5 s idle (the file for the end of the system text is written while idle), request 2 is the same
  system text plus user text B, no restart. The free RAM is forced (`TONA_TEST_FREE_RAM_GB` = transient floor + `ROOM_GB`,
  default 0.7 GB; `TONA_TEST_STASH_RESERVE_GB=100`), so no whole copy fits. A second start with an empty cache folder
  ("cold arm") sends request 2 alone. The script fails when request 2 reuses fewer than 1000 tokens, and when the answer of
  request 2 differs from the cold answer (`TONA_DETERMINISTIC=1`, temperature 0, 12 tokens).
- Expectation: request 2 reuses the system part (8.4K tokens), computes only the user text, and the prompt time falls from
  about 4 s to well under 1 s.
- Model: Inkling 2 Mini IQ3_S with int4 KV, context 12,288 (from the server log). The system text is 1400 repetitions of
  "ruleN says wordM." (`SYS_WORDS`, default).

## Result

Prompt time of request 2 as the server logs it ("computed in", prompt tokens 8,424, checkpoint at 8,413):

| Run (folder) | Time | Request 2 | Cold arm | Where the system part came from |
|---|---|---|---|---|
| `proofa.CJjopv` | 14:50 | 8,413 reused, 11 computed in 0.3 s | 8,424 computed in 4.2 s | SSD: "written to the SSD in pieces", "restored from its mapping on the SSD" (RAM copy refused: free RAM 2.5 GB) |
| `proofa.8Ic095` | 14:50 | 8,413 reused, 11 computed in 0.3 s | 4.1 s | RAM ("conversation from RAM in 107 ms"): the stash fit, so this run does not test the SSD |
| `proofa.WaBONn` | 14:44 | 8,413 reused, 11 computed in 0.2 s | 4.1 s | RAM, as above |

Request 1 of every run computed all 8,424 tokens in 4.1 to 4.2 s. In `proofa.CJjopv` request 2 took "conversation from
RAM in 95 ms, from the SSD in 105 ms" for the part that is not the 11 new tokens.

Runs per arm: the SSD arm has one run (`proofa.CJjopv`), the RAM-reuse control two (`proofa.8Ic095`, `proofa.WaBONn`), the
cold arm three (one in each of these folders). No spread can be given for the SSD arm.

The numbers of the changelog ("first token after 0.30 to 0.39 s instead of 4.12 to 4.22 s") are the client's time to the
first token, which `proof_req.py` prints. The script's output was not kept, and the logs hold only the server's prompt
time. The table therefore states prompt times (0.2 to 0.3 s against 4.1 to 4.2 s); the first-token times are not in the
logs and are not claimed here. The answer check against the cold arm ran inside the script; its output is not kept either,
so this file does not claim it.

Left out, with the reason:

| Runs | Why |
|---|---|
| `proofa.dNwFv3` (13:03) | Prompt of 16,832 tokens refused at context 16,384. |
| `proofa.3SB8YS`, `proofa.24FP3I`, `proofa.Qnl8Mm` (13:39 to 14:44) | Request 2 reused nothing. `proofa.Qnl8Mm` logs "in pieces not written" (the file would take 7.6 s against 5.0 s for computing again); the other two have a "not stashed" line and no file line. |
| `proofa.INQ4PL`, `proofa.kca3Lm`, `proofa.LSJ66k`, `proofa.ZrCIhi` (14:17 to 14:19) | Only the agent arm and no cold arm in the folder. |
| `proofa.MpFAMS`, `proofa.xOcNV8`, `proofa.HP5b51` (16:34 to 16:36) | No reuse in any request (3.9 s, 5.5 s and 2.9 s computed) and prompts of 8,424 to 10,915 tokens; not the case of this file. |
| `proofa.kGgcgq`, `proofa.9Miiqz` (16:50, 17:19) | Two requests only, nothing reused; the folders also hold a `low.log`, a different check. |

The free RAM that each run forced is not in the logs (only `proofa.CJjopv` names it: 2.5 GB). Why `proofa.8Ic095` kept
the stash in RAM while `proofa.CJjopv` of the same minute refused it follows from a different `ROOM_GB` or `FREE_GB`; this
was not recorded.

## Timed pairs without the deterministic mode (client first-token times)

The runs above ran with `TONA_DETERMINISTIC=1`. On HIP that mode prefills Inkling token by token: the 8,424 tokens took
about 140 s in four attempts on 2026-12-24 with the same build, so times of that mode are not speeds. The pairs below run
without it.

Plan (before the runs): 3 pairs, order alternating (agent arm first in pairs 1 and 3, cold arm first in pair 2),
`work/tmp/proof_agent_ab.sh` (not in the repository; one start per arm and pair, client first-token time of the streamed
request, 12 tokens, temperature 0). Agent arm: request 1 (system part 8.4K tokens, user text A), 5 s idle, request 2
(same system part, user text B), free RAM forced to the transient floor + 0.7 GB (reserve forced to 100 GB) so that no
whole copy stays in RAM, `TONA_MEM_PRESSURE=0`. Cold arm: a start with an empty cache folder and request 2 alone. A pair
counts when request 2 of the agent arm says "from the SSD in" and reuses the system part; the pairs stop when a cold
request is not between 3 and 6 s. Expectation: 8,413 of 8,424 tokens reused, first token well under the cold first token.

Build `6565d749` (binary sha256 `6b1e4240699a1ca1...`, the same at the start and at the end of the run), Inkling 2 Mini
IQ3_S int4 KV with the DSpark drafter, context 12,288, RX 9060 XT, private HOME with copies of the compiled-kernel and
pass-cost caches, one run of three pairs at 00:13 to 00:15 CET.

| Pair | Order | Request 2, chat from the SSD (s) | Cold request 2 (s) | Way of the file |
|---|---|---|---|---|
| 1 | agent, cold | 0.36 | 4.29 | read whole |
| 2 | cold, agent | 0.37 | 4.31 | read whole |
| 3 | agent, cold | 0.36 | 4.37 | read whole |

Request 1 of the agent arm took 4.21 to 4.37 s. In every pair request 2 reused 8,413 of 8,424 tokens and computed 11 in
0.3 s ("conversation from RAM in 41 to 44 ms, from the SSD in 120 to 127 ms"); the 12-token answers of the agent arm and the
cold arm were equal in the three pairs. First token 0.36 to 0.37 s against 4.29 to 4.37 s, a factor of 12. The file was read
whole, not mapped, in all three pairs.

Conditions: `tools/quiet_check.py` before and after the run reported warnings only (1.1 GiB of 15.9 GiB VRAM held by
others, light swapping, GPU 9 % busy after); no other job of ours ran. A restart test on the same build, run quietly
(a start that restores the chat, then two requests), gave 0.37 s and 0.30 s.

Pairs that do not count: an earlier run of three pairs with the same script measured 1.67 to 1.78 s for request 2 with the
cold arm at 4.21 to 4.26 s. Two things differed: a CPU-only test of ours ran beside it (27 to 29 % of the CPU threads), and
the engine saw a forced free RAM of 2.6 GB against the forced reserve of 100 GB. The server log of the agent arm has the
cause: five seconds after request 1 it logs "Sustained critical memory pressure while idle: scheduling model unload", and
request 2 reloads the model (about 1.3 s, outside the prompt clock of 0.3 s). The forced reserve makes the engine read
the free RAM as critical; `TONA_MEM_PRESSURE=0` switches that hook off for the timing server. The first-token times of the
disturbed pairs are therefore the cost of a reload after an idle unload, not of the restore.

## Conditions

Build head of the first table: `c5da67ed` (given by the requester; the logs do not carry the commit). Rented machine: no,
the local RX 9060 XT (gfx1200). `tools/hw_report.py` and `tools/quiet_check.py` were not run for these runs and not before
this write-up; the machine ran other programs in the same hours (see the stop-save file). 
