# Mac: acceptance findings (client and installer) re-cut on current main (PR F, #9)

Three code-level findings of the Mac acceptance run, re-cut as one commit on the current `origin/main` (the cherry-pick
applied without a conflict): the Coder speed curve of the Mac estimate, a duplicated result line of `tona update`, and
the Claude Code model-tier variables of the local model. No Metal, no engine and no draft code is touched (files:
`engine/client/agent_claude.cpp`, `engine/client/update_cmd.cpp`, `installer/modules/metal_apple.cpp` and their tests);
the change cannot move the speculative-decoding acceptance.

## Plan

- **Scope**: build `origin/main` plus this commit on the Mac (Metal on), `ctest -L unit` of the engine build, the
  installer tests, the gates through the commit hook. 20 min. No speed run: the Coder estimate is a formula over
  anchors that were measured before (`2026-11-26-mac-coder-anchors.md`), and this change measures nothing new.
- **Expectation**: all unit tests pass (the commit adds cases to `test_update_cmd`, `test_agent_commands`, `test_mac`);
  the Mac estimate of the Coder at 32K stays inside 15 to 21 tok/s (anchor 17.9 with plus or minus 15 %) and at 16K,
  64K and 128K covers the measured anchors 19.0, 13.2 and 7.3 tok/s (source: the commit text, anchors of the file above).
- **Active tooling**: none.

## Results

Engine `ctest -L unit`: 103 of 103 passed (main's tests, with the new cases). Installer tests: 12 of 12 passed
(`test_mac` with the Coder cases at 16K, 32K, 64K, 128K among them). All pre-commit hooks passed at the commit;
clang-tidy does not run on the Mac and runs on the PC.

Decision: no speed run, because the commit changes an estimate formula and client text, not code that decodes; the
anchors it is checked against are in the file named above.

### Test conditions

Build and tests 2026-12-01 06:31 to 06:36 on the Mac (Apple M1 Max, 32 GB unified memory, macOS 27.0.1); no
measurement ran, so no `hw_report` or `quiet_check` is attached to this file.
