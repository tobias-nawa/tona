# Third-party code

Vendored headers:

| File | Project | Version | License | SHA-256 |
|---|---|---|---|---|
| `httplib.h` | [cpp-httplib](https://github.com/yhirose/cpp-httplib) | v0.69.0 | MIT (`LICENSE-httplib`) | `f2505ecaf6e3148a4dea8be7e4edb5caf47ddfc02cc9edd7c75adca91476d05e` |
| `nlohmann/json.hpp` | [nlohmann/json](https://github.com/nlohmann/json) | v3.12.0 | MIT (`LICENSE-nlohmann-json`) | `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` |
| `stb_image.h` | [stb](https://github.com/nothings/stb) `stb_image.h` v2.34, commit `6b5799bae8a1fe3792691ef4b72ae26434c3e799` | MIT or public domain (`LICENSE-stb`) | `dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020` |
| `stb_vorbis.c` | [stb](https://github.com/nothings/stb) `stb_vorbis.c` v1.25, commit `6b5799bae8a1fe3792691ef4b72ae26434c3e799` | MIT or public domain (`LICENSE-stb`) | `97a8febc738e6a29fafc8d8bc557c7f17ad3db7ba6544485f59395cc6008b764` |
| `dr_mp3.h` | [dr_libs](https://github.com/mackron/dr_libs) `dr_mp3.h` v0.7.5, commit `dfbebc36e7a17a0f9511798c1bd77d96f0e74413` | MIT-0 or public domain (`LICENSE-dr-libs`) | `bd539c0cafee96a73b6075607aa3caae375ca1eda7eeb8479b87b33b16212570` |
| `dr_flac.h` | [dr_libs](https://github.com/mackron/dr_libs) `dr_flac.h` v0.13.5, commit `dfbebc36e7a17a0f9511798c1bd77d96f0e74413` | MIT-0 or public domain (`LICENSE-dr-libs`) | `bd569c910a7c465e481fd50af84e2871e81e2154e30ac510d98f953cc0d5a546` |

Built from source, not vendored:
- [FTXUI](https://github.com/ArthurSonzogni/FTXUI) v7.0.3 (FetchContent in `installer/setup.cmake`), linked into `tona`; MIT (`LICENSE-ftxui`).
- [Opus (`libopus`)](https://github.com/xiph/opus) v1.6.1 (FetchContent in `engine/media/audio/module.cmake`, `opus-1.6.1.tar.gz` SHA-256 `6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1`), linked statically into `tona_audio` for in-process OGG Opus decoding; BSD-3-Clause (`LICENSE-opus`).

Taken unchanged; `httplib.h` is the file of the tag `v0.69.0` (tag commit `22a57ffeba9f319d529ae8a1380773eaee591678`, tag tarball sha256 `b3c60c5bc4c86dfa5b84281229d31c5ac975bc1b99707104fa912f9982e342f1`). Check: `sha256sum engine/third_party/httplib.h engine/third_party/nlohmann/json.hpp engine/third_party/stb_image.h engine/third_party/stb_vorbis.c engine/third_party/dr_mp3.h engine/third_party/dr_flac.h`

`stb_image.h` decodes PNG, JPEG and GIF of the image parts of the API (`engine/media/image/image_decode.cpp`, a fuzz target covers it); the
code defines `STBI_ONLY_PNG`, `STBI_ONLY_JPEG`, `STBI_ONLY_GIF`, `STBI_NO_STDIO` and a dimension limit before the include.

`dr_mp3.h`, `dr_flac.h`, and `stb_vorbis.c` decode MP3, FLAC, and OGG Vorbis audio streams in-process (compiled via first-party MIT wrapper `audio_codecs_impl.cpp`, covered by `fuzz_audio`); the code defines `DR_MP3_NO_STDIO`, `DR_MP3_ONLY_MP3`, `DR_FLAC_NO_STDIO`, `STB_VORBIS_NO_STDIO`, `STB_VORBIS_NO_PUSHDATA_API`, `STB_VORBIS_NO_INTEGER_CONVERSION`, and `STB_VORBIS_NO_COMMENTS`, bounds `stb_vorbis` to an 8 MiB `stb_vorbis_alloc` arena, and streams frames with strict output sample caps.

Code ported or taken from [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (b11822), MIT (`LICENSE-ggml`):

| File | What |
|---|---|
| `engine/gguf/quant_tables.h` | lookup tables of the IQ formats (`ggml/src/ggml-common.h`), unchanged |
| `engine/gguf/quant_tables_iq1s.h` | lookup table of `IQ1_S` (`ggml/src/ggml-common.h`), unchanged |
| `engine/gguf/quant_tables_iq2xs.h` | lookup table of `IQ2_XS` (`ggml/src/ggml-common.h`), unchanged |
| `engine/gguf/unicode_tables.h` | Unicode category and whitespace tables, unchanged |
| `engine/gguf/quant.cpp` | dequantization of the GGUF block formats, ported |
| `engine/media/image/preprocess.cpp` | `smart_resize` size plan and the Pillow-compatible bicubic resize (`tools/mtmd/mtmd-image.cpp`), rewritten |
| `engine/media/image/encoder_ref.cpp` | structure, 2D rotary angles and position-table resize of the Qwen3-VL tower (`tools/mtmd/models/qwen3vl.cpp`, `ggml/src/ggml-cpu/ops.cpp`), rewritten |
| `engine/gguf/tokenizer.cpp` | UTF-8 decoding and the qwen35 pre-tokenizer split, ported |
| `engine/backends/hip/models/qwen4exp/mega_mtp.cpp` (`quantize_iq4_*`) | scale search of `quantize_row_iq4_nl_impl` (`ggml/src/ggml-quants.c`): candidate scales and least-squares refit, rewritten |
