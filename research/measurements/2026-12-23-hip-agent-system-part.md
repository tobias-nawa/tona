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

## Conditions

Build head of the changelog line: `c5da67ed` (given by the requester; the logs do not carry the commit). Rented machine: no,
the local RX 9060 XT (gfx1200). `tools/hw_report.py` and `tools/quiet_check.py` were not run for these runs and not before
this write-up; the machine ran other programs in the same hours (see the stop-save file). Repeat the SSD arm at least
three times with the output kept, and with the client's first-token time, before the changelog quotes first-token numbers.
