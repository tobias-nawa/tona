# Mac: the audio container test decodes M4A and AAC through AudioToolbox, 2026-12-23

Apple M1 Max, 32 GiB, macOS 27, Metal build of `29a84c51` and of `test/rc9-mac-aac-fuzz` (`b62b6307`, merged into
`feat/rc9-kv-switch` at `ec52c48a`). `ctest -R audio_containers -V` with HOME in an empty scratch folder.

## Plan

- Question: does `audio_containers` run on the Mac, not skipped, and which formats does it decode there? Does the
  system decoder (AudioToolbox) survive cut and mutated M4A and ADTS files like Media Foundation on Windows?
- Size: the test's own cases; 400 mutated files per AAC kind (seeded, 1 to 6 changed bytes, every fourth file cut).
- Proof that the Apple block runs: a temporary print in it, reverted after the run.

## Results

- `test_audio_containers: ok`, passed in 1.4 to 1.8 s; no skip note in the verbose output. All 11 audio tests pass;
  `audio_language_change` is skipped because its model and clips are not on the machine.
- Decoded and compared with the WAV reference on the Mac: AIFF, AIFC (`sowt`, `NONE`), CAF LPCM (16-bit and float32),
  ALAC in M4A and in CAF (stereo 16-bit, mono 24-bit, a pause, a click), WebM Opus, AAC in M4A and in ADTS
  (AudioToolbox, the `__APPLE__` block of `test_aac_system_library`; the temporary print appeared once).
- Mutated files through `decode_platform_pcm16k` with a cap of 65,536 samples:

| Kind | Files | Decoded | Clean error | Crash or hang | Over the cap |
|---|---:|---:|---:|---:|---:|
| AAC in ADTS | 400 | 256 | 144 | 0 | 0 |
| AAC in M4A | 400 | 231 | 169 | 0 | 0 |

- Every decoded result held at most 65,536 finite samples. The output cap and the refusal of cut or empty input are
  checked by one helper for Windows and the Mac (`check_platform_aac_limits`).

## Test conditions

- CPU: Apple M1 Max, 10 cores / 10 threads
- RAM: 32.0 GiB
- OS: macOS 27.0.1, kernel 27.0.0 (arm64)
- A unit test, not a timed run; no quiet check needed for its result.
