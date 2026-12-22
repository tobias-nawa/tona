# Audio and photo formats by platform

What Tona reads without extra software, per platform. `-` means not supported on that platform.

## Audio (transcription)

| Format | Linux | Windows | macOS |
|---|---|---|---|
| WAV, MP3, FLAC, OGG Vorbis, OGG Opus | yes | yes | yes |
| AIFF, AIFC (PCM and float) | yes | yes | yes |
| CAF (PCM, ALAC) | yes | yes | yes |
| M4A and MP4 with ALAC (lossless) | yes | yes | yes |
| M4A, MP4, AAC (`.aac`) with AAC | with `ffmpeg` installed, through the app only | yes (Media Foundation) | yes (AudioToolbox) |
| WebM, MKV | - | - | - |

- AIFF, CAF, and ALAC are read by Tona itself on every platform; macOS and Windows hand other AIFF-C codecs and
  AAC to the operating system decoder (AudioToolbox, Media Foundation).
- On Linux the engine reads WAV, MP3, FLAC, OGG, AIFF, CAF, and ALAC itself. It has no AAC decoder and answers an AAC
  file with the message `AAC audio cannot be decoded by the built-in decoder on Linux ...`.
- `tona-app` (upload, documents, folder jobs) converts such a recording to 16 kHz mono WAV with `ffmpeg` when it is
  installed and sends the WAV. Without `ffmpeg` it says: install the `ffmpeg` package (`sudo dnf install ffmpeg-free`
  or `sudo apt install ffmpeg`) or convert the file. `tona transcribe` and direct API calls get the engine message.
- The `ffmpeg` call uses no shell, one fixed input name in a private staging folder, only the local file protocol,
  the demuxer chosen from the file's first bytes, the native AAC decoder, the first audio stream only, a limit of
  two hours of audio, a capped output size, a five minute time limit, and a minimal environment.

Why AAC is not built into the Linux engine: an own AAC decoder or a bundled one would ship code that decodes AAC, and
the AAC patent pool (Via LA) still lists AAC licenses; no licensor states that AAC-LC patents have expired, so the
project does not ship an AAC decoder. Fedora ships `ffmpeg-free` and leaves out codecs with patent questions; the user's
own `ffmpeg` is a program the user installed and chose.

## Photos

| Format | Linux | Windows | macOS |
|---|---|---|---|
| PNG, JPEG, WebP, GIF, BMP, TIFF, SVG, AVIF | yes | yes | yes |
| HEIC, HEIF | needs `heif-convert` | needs the HEIF Image Extensions and HEVC Video Extensions from the Microsoft Store | yes (`sips`) |

HEIC photos use HEVC video coding, which is patent-encumbered, so Tona does not bundle a decoder. When the decoder is
missing, the app says in one sentence what to install, or to convert the photo to PNG, JPEG, or AVIF. On Fedora
`heif-convert` comes from `libheif-tools`, and the HEVC plugin `libheif-freeworld` from RPM Fusion; on Debian and Ubuntu
`libheif-examples` brings both.
