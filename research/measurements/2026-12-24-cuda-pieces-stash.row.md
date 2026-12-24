date: 2026-12-24
question: Do the CUDA pieces (saved conversations written and read in pieces) keep the file bytes, the restored answer and the RAM stash time (#1644)?
setup: RTX 5060 Ti 16 GB, Inkling 2 Mini IQ3_S int4 KV with DSpark for the stash time (9.4K-token chat, 10 stashes per start, rotated order of three builds), six mini models for the file and restore checks; build `6aa77a13`
result: file bytes identical to the whole-stash file and answer equal after restart on all six models; chat displaced into RAM and restored from RAM gives the same answer on three; RAM stash 126 to 130 ms against 129 to 152 ms for the old copy in the rotated runs, with single pairs scattering from 125 to 310 ms by host memory state (first touch of the fresh buffer: 420 ms of 480 ms for 604 MB in the scratch benchmark)
file: research/measurements/2026-12-24-cuda-pieces-stash.md
