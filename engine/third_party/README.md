# Third-party code

Vendored headers:

| File | Project | Version | License | SHA-256 |
|---|---|---|---|---|
| `httplib.h` | [cpp-httplib](https://github.com/yhirose/cpp-httplib) | v0.69.0 | MIT (`LICENSE-httplib`) | `f2505ecaf6e3148a4dea8be7e4edb5caf47ddfc02cc9edd7c75adca91476d05e` |
| `nlohmann/json.hpp` | [nlohmann/json](https://github.com/nlohmann/json) | v3.12.0 | MIT (`LICENSE-nlohmann-json`) | `aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63` |
| `stb_image.h` | [stb](https://github.com/nothings/stb) `stb_image.h` v2.34, commit `6b5799bae8a1fe3792691ef4b72ae26434c3e799` | MIT or public domain (`LICENSE-stb`) | `dfc2aadda6295f67f677587773f25e5bf8c8ad427ed0db7c518525c91e72e020` |

Built from source, not vendored: [FTXUI](https://github.com/ArthurSonzogni/FTXUI) v7.0.3 (FetchContent in
`installer/setup.cmake`), linked into `tona`; MIT (`LICENSE-ftxui`).

Taken unchanged; `httplib.h` is the file of the tag `v0.69.0` (tag commit `22a57ffeba9f319d529ae8a1380773eaee591678`, tag tarball sha256 `b3c60c5bc4c86dfa5b84281229d31c5ac975bc1b99707104fa912f9982e342f1`). Check: `sha256sum engine/third_party/httplib.h engine/third_party/nlohmann/json.hpp engine/third_party/stb_image.h`

`stb_image.h` decodes PNG, JPEG and GIF of the image parts of the API (`engine/media/image/image_decode.cpp`, a fuzz target covers it); the
code defines `STBI_ONLY_PNG`, `STBI_ONLY_JPEG`, `STBI_ONLY_GIF`, `STBI_NO_STDIO` and a dimension limit before the include.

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
