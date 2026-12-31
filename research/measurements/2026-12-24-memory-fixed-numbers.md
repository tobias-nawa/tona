# Fixed numbers of the project memory (#1637)

Date: 2026-12-24

Question: where does each fixed number of `engine/context/memory` come from? A formula from the context, the message or the
file size where one exists; a measured value with its source where it is a threshold; a protective limit with one sentence of
reason. Behavior stays the same on the recorded sets: every value below equals the one before (`test_memory_thresholds`
pins them).

| Constant | Value | Kind | Source or reason |
|---|---|---|---|
| `kSameStatement`, `kForgetMatch`, `kForgetMargin`, `kEntryCover`, `kJudgeMinMass` | see `memory_thresholds.h` | measured | [2026-12-24-memory-thresholds.md](2026-12-24-memory-thresholds.md) |
| `kMemoryMaxTextBytes` | 4 x `kMemoryMaxTextChars` | formula | UTF-8 has at most 4 bytes per character |
| `kMemoryMaxNoted` | `kMemoryMaxEntries` / 5 | formula | noted entries are cheap, so a fifth of the project |
| `kMemoryMaxErased` | 2 x `kMemoryMaxEntries` | formula | a forgotten text is kept as long as it could come back |
| `kMemoryMaxPath` | `kMemoryMaxTextChars` | formula | a path is cut to the size of an entry |
| `kMemoryMaxFileBytes` | sum over the caps above | formula | was one already |
| `kMaxOwnLine` | 2/5 x `kMaxOwnChars` | formula | two such lines already exceed a message |
| `kMaxScanned` | `kScanMessages` x 64 | formula | 64 requests of 64 messages, then the hashes start again |
| `kQueryBytes` | `kMaxOwnChars` + a third | formula | the size of a message that counts as typed, plus room for two-byte scripts |
| `kMemoryMaxTextChars` | 400 | measured bound | longest labeled sentence 109 characters (`memory_judge_sets.tsv`), room of almost four times; refuses a paste |
| `kMemoryMaxEntries` | 500 | protective | the notes shown take 2% of the window (`memory_budget_tokens`); at 1M tokens that is at most 200 entries of 100 tokens |
| `kJudgeContextChars` | 700 | protective | longest labeled message 109 characters; shows a message of several sentences whole and keeps the judge prompt short |
| `kJudgeMaxPerMessage`, `kGateMaxPerMessage` | 6, 3 | protective | more sentences than this in one message is a list, and a list is a paste |
| `kMaxOwnChars`, `kMaxOwnLines`, `kMaxParagraphLines`, `kQuoteSpan` | 1500, 30, 8, 25 | protective | tell a paste from typed text; the repository holds no real pasted text, so no threshold can be measured here; a wrong cut loses a candidate and never stores a wrong one |
| `kMaxConversations`, `kMaxSeenProjects` | 256 each | protective | tables in RAM stay under 1 MB; the oldest record goes first |
| `kScanMessages` | 64 | protective | a long agent run holds tens of user turns; older ones were seen by an earlier request |
| `kMemoryMaxName`, `kMemoryEntryOverheadBytes`, `kMemoryErasedJsonBytes`, `kMemoryFileHeaderBytes` | 120, 512, 80, 4096 | format | sizes of the JSON fields (overhead measured in `test_memory_store`, rounded up) |

Open: the paste limits need a set of real pasted and typed messages; the labeled sets hold only short sentences, so the four
paste numbers stay protective until such a set exists. `memory_budget_tokens` (2% of the window) is outside the files of
this item and is unchanged.
