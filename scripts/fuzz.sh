#!/bin/bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# Fuzzing of the server inputs (API parsing, chat rendering, output parser, JSON schema, WAV audio, checkpoints, image decoding), the GGUF loader and the update signature and manifest parsers with libFuzzer, ASan and UBSan; and of the Go parsers in app/ and app/parse/ with Go's fuzzer.
# Usage: scripts/fuzz.sh [seconds per target, default 300] [target...]   (targets: api gguf minisig image schema wav audio checkpoint parse app; default all)
# Every target has its own folder $FUZZ_OUT/<target>/ (default work/fuzz) with the fuzzer, its corpus and its findings,
# so two runs of different targets never share a file. The compiler is the ROCm toolchain's clang++, or FUZZ_CXX
# (CI: the clang of the distribution). All targets run; the exit code is 1 when any of them found a crash, a leak, a
# timeout or an out-of-memory input, and the inputs are in $FUZZ_OUT/<target>/findings/. The target `parse` runs the
# four Go fuzz functions one after the other, each for a quarter of the time; a failing input lands in
# app/parse/internal/<package>/testdata/fuzz/ (commit it as a regression test).
set -euo pipefail
cd "$(dirname "$0")/.."
secs=${1:-300}
[ $# -eq 0 ] || shift
out=${FUZZ_OUT:-work/fuzz}
wanted=("$@")
# The C++ targets need clang++; Go targets (`parse`, `app`) need only the pinned Go
if [ ${#wanted[@]} -eq 0 ] || [[ " ${wanted[*]} " =~ \ (api|gguf|minisig|image|schema|wav|audio|checkpoint)\  ]]; then
    CXX=${FUZZ_CXX:-$(find work/rocm-10.1/lib -path '*/site-packages/_rocm_sdk_core/lib/llvm/bin/clang++' 2>/dev/null | sort | head -1)}
    [ -n "$CXX" ] || { echo "fuzz: no clang++ (set FUZZ_CXX, or run scripts/setup.sh)" >&2; exit 2; }
fi
status=0

# fuzz TARGET SOURCE...: builds engine/testing/fuzz/fuzz_<target>.cpp with the given engine sources and runs it
fuzz() {
    local target=$1
    shift
    if [ ${#wanted[@]} -gt 0 ] && [[ ! " ${wanted[*]} " == *" $target "* ]]; then return 0; fi
    local dir=$out/$target
    mkdir -p "$dir/corpus" "$dir/findings"
    "$CXX" -std=c++23 -O1 -g -fsanitize=fuzzer,address,undefined -fno-sanitize-recover=undefined -Iengine \
        "engine/testing/fuzz/fuzz_$target.cpp" "$@" -o "$dir/fuzz"
    cp -n "engine/testing/fuzz/seeds/$target"/* "$dir/corpus/" 2>/dev/null || true
    "$dir/fuzz" -max_total_time="$secs" -max_len=8192 -timeout=10 -rss_limit_mb=4096 \
        -artifact_prefix="$dir/findings/" -print_final_stats=1 "$dir/corpus" || status=1
}

[ -z "${CXX:-}" ] || fuzz api engine/server/{api,api_anthropic,api_openai,api_image}.cpp \
    engine/server/schema/{schema_compile,schema_automaton}.cpp \
    engine/models/inkling/chat/{chat_inkling_render,chat_inkling_parser}.cpp \
    engine/models/kolibri1/chat/chat_kolibri_render.cpp \
    engine/models/ministral3/chat/chat_ministral3_render.cpp \
    engine/models/granite_docling/chat/chat_granite_docling.cpp \
    engine/models/chat/{chat,chat_format,chat_qwen3_render,chat_qwen3_parser,chat_qwen4}.cpp \
    engine/models/nemotron_h/chat/chat_nemotron_render.cpp engine/media/image/{image_decode,sha256}.cpp
[ -z "${CXX:-}" ] || fuzz gguf engine/gguf/{gguf,quant,quant_iq1,quant_tile}.cpp
[ -z "${CXX:-}" ] || fuzz minisig engine/update/{crypto,minisig,manifest,url}.cpp -lcrypto
[ -z "${CXX:-}" ] || fuzz image engine/media/image/{image_decode,sha256}.cpp
[ -z "${CXX:-}" ] || fuzz schema engine/server/schema/{schema_compile,schema_automaton,schema_mask}.cpp \
    engine/gguf/{tokenizer,pretok_pixtral,gguf,quant,quant_iq1,quant_tile}.cpp
[ -z "${CXX:-}" ] || fuzz wav engine/media/audio/{wav,native_decode,platform_decode}.cpp engine/third_party/audio_codecs_impl.cpp
[ -z "${CXX:-}" ] || fuzz audio engine/media/audio/{wav,native_decode,platform_decode}.cpp engine/third_party/audio_codecs_impl.cpp
[ -z "${CXX:-}" ] || fuzz checkpoint engine/server/checkpoint_file.cpp engine/server/cache/prefix_store.cpp
# fuzz_parse: Go fuzz functions of app/parse (own module, needs the pinned Go and, for PDF, the pinned native PDFium)
fuzz_parse() {
    if [ ${#wanted[@]} -gt 0 ] && [[ ! " ${wanted[*]} " == *" parse "* ]]; then return 0; fi
    local each=$((secs / 4))
    [ "$each" -ge 5 ] || each=5
    eval "$(scripts/pdfium.sh env)"
    local lib
    lib=$(scripts/pdfium.sh)/lib
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    local spec
    for spec in sheet:FuzzXLSX sheet:FuzzODS sheet:FuzzCSV pdf:FuzzPDF; do
        scripts/go.sh -C app/parse test "./internal/${spec%%:*}" -run '^$' -fuzz "^${spec##*:}\$" -fuzztime "${each}s" || status=1
    done
}

# fuzz_app: Go fuzz functions of tona-app (SSE stream parser and notes link/path/store parsers)
fuzz_app() {
    if [ ${#wanted[@]} -gt 0 ] && [[ ! " ${wanted[*]} " == *" app "* ]]; then return 0; fi
    local each=$((secs / 5))
    [ "$each" -ge 5 ] || each=5
    local spec
    for spec in engine:FuzzStream notes:FuzzScanLinks notes:FuzzRewriteLinks notes:FuzzPaths notes:FuzzStoreNames; do
        scripts/go.sh -C app test "./internal/${spec%%:*}" -run '^$' -fuzz "^${spec##*:}\$" -fuzztime "${each}s" || status=1
    done
}

fuzz_parse
fuzz_app
exit "$status"
