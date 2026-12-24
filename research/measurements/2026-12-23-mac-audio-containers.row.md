date: 2026-12-23
question: Mac (M1 Max 32 GB): does the audio container test run on the Mac and decode M4A and AAC through AudioToolbox, and does it survive mutated AAC files?
setup: Apple M1 Max, 32 GiB, macOS 27; Metal build of 29a84c51 and test/rc9-mac-aac-fuzz b62b6307; ctest -R audio_containers -V with HOME in an empty folder; 400 seeded mutated files per AAC kind with a cap of 65,536 samples; a temporary print proved the Apple block runs
result: passed, not skipped; AIFF, AIFC, CAF LPCM, ALAC in M4A and CAF, WebM Opus, AAC in M4A and ADTS decode and match the references; mutated ADTS 256 decoded and 144 clean errors, M4A 231 and 169, no crash, no hang, the cap held
file: research/measurements/2026-12-23-mac-audio-containers.md
