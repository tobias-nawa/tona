# Mac: conversations survive a stop and a restart through the SSD, 2026-12-23

Apple M1 Max, 32 GiB, Metal backend, build `649d5ef2` (the stop save of `cc832293` plus `fix/rc9-ssd-displaced`),
`--ctx 32768`, `TONA_DETERMINISTIC=1`, `TONA_PROMPT_CACHE` in a scratch folder. Per model: a conversation of about
10K tokens (32 tokens answered), SIGTERM, a new server on the same folder, the next turn. Then the same next turn with
0.2 GB of free RAM (`TONA_TEST_FREE_RAM_GB=0.2`).

## Plan (sent before the runs)

- Proof: the next turn after the restart reuses the saved tokens and gives the same answer as a run without the stop;
  the log says "Saving ... Saved ... in ... s". With 0.2 GB free the file is used, or one line says why not (rule: the
  copied part may take at most half the free RAM; mapped parts do not count).
- Size: one run per model. In deterministic mode the equal answer and the reused count are exact, not statistical.
- Stop: at the first unequal answer or crash.
- Models: Ornith 1.5 35B-A3B Q4_K_M, Inkling 2 Mini IQ3_S with DSpark (`--dflash`), Ministral 3 14B Q4_K_M.

## Reference

The first reference ran turn 1 and turn 2 on one server. It reused 8,424 tokens, the 32 answered tokens included,
whose rows were written by decode passes, and computed 20; the restored run computes 52 by prefill. The two compute
different rows, and the Ornith answers differed. The fair reference holds the state at the end of the prompt, as the
saved file does: turn 1 as a warm-up (max_tokens 0), then turn 2 with the same 52 tokens to compute. With it every
answer is equal.

## Results

| Model | Prompt | Stop took | Saved | After the restart | Turn | Answer equal |
|---|---:|---:|---|---|---:|---|
| Ornith | 8,392 | 0.3 s | 0.2 GB in 0.1 s | 8,392 reused, 52 computed, from the SSD in 79 ms (mapping) | 2.5 s | yes |
| Inkling with DSpark | 9,830 | 0.4 s | 0.3 GB in 0.2 s | 9,830 reused, 15 computed, from the SSD in 106 ms | 2.7 s | yes |
| Ministral | 8,134 | 1.1 s | 0.8 GB in 1.0 s | 8,134 reused, 41 computed, from the SSD in 252 ms | 2.4 s | yes |

Turn 1 without a file took 15.5 s, 73.2 s and 58.7 s.

### 0.2 GB of free RAM

The second server saved turn 2 at its stop too, so the folder holds both.

| Model | Result | Answer equal |
|---|---|---|
| Ornith | "restored from its mapping on the SSD": 8,444 reused, 0 computed, turn 2.1 s | yes |
| Inkling with DSpark | not restored, one line: "Checkpoint of 9845 tokens on the SSD not restored: copied state 183 MB, room 95 MB (file 334 MB)"; computed again in 70.9 s | yes |
| Ministral | from its mapping: 8,175 reused, 0 computed, from the SSD in 304 ms | yes |

Inkling copies its recurrent state and the DSpark ring (183 MB) instead of mapping it; by the rule it needs about
0.37 GB of free RAM for a restore from the file. The mapped rows of all three do not count.

### Stop time of the service

The launchd agent waits `ExitTimeOut` = `kServiceStopTimeoutS` = (20,000 + 5,000 ms) / 1000 = 25 s
(installer/core/autostart.cpp, base/stop_event.h), above the 16.7 s the server may spend saving. Checked in the code;
`test_agent_autostart` renders the agent and checks it with `plutil -lint`.

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- GPU: Apple M1 Max, 32.0 GiB unified memory
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- TONA_* variables of the shell: none set; of the servers: as above
- Load average (1, 5, 15 min) before: 8.34, 9.48, 8.88 (a build had just ended); CPU use by other programs 8.8%
- Quiet check before: warning (other programs 7.5% of all threads, load average 8.34); after: ok
