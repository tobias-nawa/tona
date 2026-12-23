# Audio and photo formats by platform

What Tona reads without extra software, per platform. `-` means not supported on that platform.

## Audio (transcription)

| Format | Linux | Windows | macOS |
|---|---|---|---|
| WAV, MP3, FLAC, OGG Vorbis, OGG Opus | yes | yes | yes |
| AIFF, AIFC (PCM and float) | yes | yes | yes |
| CAF (PCM, ALAC) | yes | yes | yes |
| M4A and MP4 with ALAC (lossless) | yes | yes | yes |
| M4A, MP4, AAC (`.aac`) with AAC | with the system `fdk-aac` library; in the app also through the browser | yes (Media Foundation) | yes (AudioToolbox) |
| WebM with Opus | yes | yes | yes |
| WebM or MKV with other codecs, MKV | - | - | - |

- AIFF, CAF, ALAC, and WebM with Opus are read by Tona itself on every platform; macOS and Windows hand other AIFF-C
  codecs and AAC to the operating system decoder (AudioToolbox, Media Foundation).
- WebM is read for Opus audio only (mono or stereo, no lacing); recordings with a damaged end are decoded up to the
  damage.
- AAC on Linux uses a decoder library the system already has, never one that Tona ships. Tona's own MP4 and ADTS
  readers cut out single access units; a helper process (`tona --tona-aac-helper`, the `tona` program next to
  `tona-server`) opens `libfdk-aac.so.2` and decodes them. The server never loads the library itself.
- The helper is started with `posix_spawn`: a fresh process image without the server's memory, threads, GPU mappings,
  keys, or descriptors, a clean environment, and one socket as stdin and stdout. It sets no_new_privs and resource
  limits, opens the library from the system library folders only (never a path from the environment or the working
  directory; folder and file must be root-owned and not writable by others), checks the library version and struct
  layout, and then installs a seccomp filter that allows only memory management, futex, read, write, and exit. The
  server validates every record that comes back and ends the helper at a time limit. If the helper cannot start or
  cannot restrict itself, AAC is refused with one sentence.
- The helper turns the library's limiter, loudness normalization, and DRC off, so the same file gives the same samples
  with any build of the library.
- The library: Fedora installs `fdk-aac-free` with its audio system. On Debian and Ubuntu install `libfdk-aac2`
  (Debian 12, Ubuntu 22.04 and 24.04) or `libfdk-aac2t64` (Debian 13; `apt install libfdk-aac2` also finds it there).
  Debian: `non-free` section; Ubuntu: `universe`. Without it, AAC gets one sentence that names the package and the
  formats that work.
- In `tona-app`, a recording the engine refuses (AAC without the library) is decoded by the browser instead: the page
  reads it with WebCodecs in pieces (Chromium and Firefox) or `decodeAudioData` (the whole decoded file must fit, so
  long files are refused with a sentence), shows progress, can be cancelled with the close button, and uploads a 16 kHz
  mono WAV. This covers the transcript panel, dictation, and Documents uploads (the WAV becomes the next version of the
  document). Folder jobs and schedules have no browser and use the system library.

Why AAC is not built into the engine: an own or bundled AAC decoder would ship code that decodes AAC, and the AAC patent
pool (Via LA) still lists AAC licenses; no licensor states that AAC-LC patents have expired. Using a library the user's
distribution installed is the same position as using the operating system decoder on macOS and Windows.

## Photos

| Format | Linux | Windows | macOS |
|---|---|---|---|
| PNG, JPEG, WebP, GIF, BMP, TIFF, SVG, AVIF | yes | yes | yes |
| HEIC, HEIF | needs `heif-convert` | needs the HEIF Image Extensions and HEVC Video Extensions from the Microsoft Store | yes (`sips`) |

HEIC photos use HEVC video coding, which is patent-encumbered, so Tona does not bundle a decoder. When the decoder is
missing, the app says in one sentence what to install, or to convert the photo to PNG, JPEG, or AVIF. On Fedora
`heif-convert` comes from `libheif-tools`, and the HEVC plugin `libheif-freeworld` from RPM Fusion; on Debian and Ubuntu
`libheif-examples` brings both.
