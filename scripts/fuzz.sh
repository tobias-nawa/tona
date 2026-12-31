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

# Build pinned libopus 1.6.1 with fuzzer+ASan+UBSan instrumentation once under $out/opus/ for wav/audio targets.
ensure_fuzz_opus() {
    local opus_dir=$out/opus
    local src=$opus_dir/opus-1.6.1
    local obj=$opus_dir/obj
    local stamp=$obj/.built
    if [ -f "$stamp" ]; then return 0; fi
    mkdir -p "$opus_dir" "$obj"
    if [ ! -f "$src/include/opus_multistream.h" ]; then
        local tar=$opus_dir/opus-1.6.1.tar.gz
        local want=6ffcb593207be92584df15b32466ed64bbec99109f007c82205f0194572411a1
        if [ ! -f "$tar" ]; then
            curl -fsSL --retry 5 --retry-all-errors --connect-timeout 30 --proto '=https' --tlsv1.2 \
                -o "$tar" "https://downloads.xiph.org/releases/opus/opus-1.6.1.tar.gz"
        fi
        printf '%s  %s\n' "$want" "$tar" | sha256sum -c - >/dev/null
        tar -xzf "$tar" -C "$opus_dir"
    fi
    local cc=${CXX/clang++/clang}
    local -a srcs=()
    local f
    while IFS= read -r f; do
        [ -n "$f" ] && srcs+=("$src/$f")
    done < <(awk '
        /^(OPUS_SOURCES|OPUS_SOURCES_FLOAT|CELT_SOURCES|SILK_SOURCES|SILK_SOURCES_FLOAT)[[:space:]]*=/ { on = 1; next }
        /^[A-Z0-9_]+[[:space:]]*=/ { on = 0; next }
        on {
            gsub(/\\/, "")
            for (i = 1; i <= NF; i++) if ($i ~ /\.c$/) print $i
        }
    ' "$src/opus_sources.mk" "$src/celt_sources.mk" "$src/silk_sources.mk")
    local idx=0
    for f in "${srcs[@]}"; do
        "$cc" -O1 -g -fsanitize=fuzzer-no-link,address,undefined -fno-sanitize-recover=undefined \
            -DOPUS_BUILD -DVAR_ARRAYS -DHAVE_LRINTF -DHAVE_LRINT -DHAVE_STDINT_H -DHAVE_STDLIB_H \
            -DHAVE_STRING_H -DENABLE_HARDENING -DPACKAGE_VERSION=\"1.6.1\" \
            -I"$src/include" -I"$src/celt" -I"$src/silk" -I"$src/silk/float" -I"$src" \
            -c "$f" -o "$obj/$(printf '%03d' "$idx").o"
        idx=$((idx + 1))
    done
    touch "$stamp"
}

if [ -n "${CXX:-}" ] && { [ ${#wanted[@]} -eq 0 ] || [[ " ${wanted[*]} " =~ \ api\  ]]; }; then
    mkdir -p "$out/api"
    chat_reg="$out/api/models_chat_register_all.cpp"
    cat >"$chat_reg" <<'EOF'
#include "models/chat/chat_format.h"
namespace tona::server {
void register_chat_qwen4exp();
void register_chat_qwen35moe();
void register_chat_nemotron_h();
void register_chat_inkling();
void register_chat_kolibri1();
void register_chat_ministral3();
void register_chat_granite_docling();
void register_builtin_chat_formats() {
    register_chat_qwen4exp();
    register_chat_qwen35moe();
    register_chat_nemotron_h();
    register_chat_inkling();
    register_chat_kolibri1();
    register_chat_ministral3();
    register_chat_granite_docling();
}
}
EOF
    fuzz api engine/server/{api,api_anthropic,api_openai,api_image}.cpp \
        engine/server/schema/{schema_compile,schema_automaton}.cpp \
        engine/models/inkling/chat/{chat_inkling_render,chat_inkling_parser}.cpp \
        engine/models/kolibri1/chat/chat_kolibri_render.cpp \
        engine/models/ministral3/chat/chat_ministral3_render.cpp \
        engine/models/granite_docling/chat/chat_granite_docling.cpp \
        engine/models/qwen35moe/chat_register.cpp engine/models/qwen4exp/chat_register.cpp \
        engine/models/chat/{chat,chat_format,chat_qwen3_render,chat_qwen3_parser,chat_qwen4}.cpp \
        engine/models/nemotron_h/chat/chat_nemotron_render.cpp "$chat_reg" \
        engine/media/image/image_decode.cpp engine/base/sha256.cpp
fi
[ -z "${CXX:-}" ] || fuzz gguf engine/gguf/{gguf,quant,quant_iq1,quant_tile}.cpp
[ -z "${CXX:-}" ] || fuzz minisig engine/update/{crypto,minisig,manifest,url}.cpp engine/base/sha256.cpp -lcrypto
[ -z "${CXX:-}" ] || fuzz image engine/media/image/image_decode.cpp engine/base/sha256.cpp
[ -z "${CXX:-}" ] || fuzz schema engine/server/schema/{schema_compile,schema_automaton,schema_mask}.cpp \
    engine/gguf/{tokenizer,pretok_pixtral,gguf,quant,quant_iq1,quant_tile}.cpp
if [ -n "${CXX:-}" ] && { [ ${#wanted[@]} -eq 0 ] || [[ " ${wanted[*]} " =~ \ (wav|audio)\  ]]; }; then
    ensure_fuzz_opus
    opus_inc="-I$out/opus/opus-1.6.1/include"
    audio_src=(engine/media/audio/{wav,native_decode,opus_decode,platform_decode}.cpp
        engine/media/audio/{container_decode,aiff_caf_decode,alac_decode,mp4_demux,webm_decode,aac_system,aac_lib,aac_isolate}.cpp)
    fuzz wav "$opus_inc" "${audio_src[@]}" \
        engine/third_party/audio_codecs_impl.cpp "$out/opus/obj/"*.o
    fuzz audio "$opus_inc" "${audio_src[@]}" \
        engine/third_party/audio_codecs_impl.cpp "$out/opus/obj/"*.o
fi
[ -z "${CXX:-}" ] || fuzz checkpoint engine/server/checkpoint_file.cpp engine/server/cache/prefix_store.cpp engine/core/fresh_pages.cpp
# fuzz_parse: Go fuzz functions of app/parse (own module, needs the pinned Go and, for PDF, the pinned native PDFium)
fuzz_parse() {
    if [ ${#wanted[@]} -gt 0 ] && [[ ! " ${wanted[*]} " == *" parse "* ]]; then return 0; fi
    local each=$((secs / 5))
    [ "$each" -ge 5 ] || each=5
    eval "$(scripts/pdfium.sh env)"
    local lib
    lib=$(scripts/pdfium.sh)/lib
    export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    local spec
    for spec in sheet:FuzzXLSX sheet:FuzzODS sheet:FuzzCSV pdf:FuzzPDF office:FuzzRTF; do
        scripts/go.sh -C app/parse test "./internal/${spec%%:*}" -run '^$' -fuzz "^${spec##*:}\$" -fuzztime "${each}s" || status=1
    done
}

# fuzz_app: Go fuzz functions of tona-app (SSE stream parser and notes link/path/store parsers)
fuzz_app() {
    if [ ${#wanted[@]} -gt 0 ] && [[ ! " ${wanted[*]} " == *" app "* ]]; then return 0; fi
    local each=$((secs / 6))
    [ "$each" -ge 5 ] || each=5
    local spec
    for spec in extract:FuzzExtract engine:FuzzStream notes:FuzzScanLinks notes:FuzzRewriteLinks notes:FuzzPaths notes:FuzzStoreNames; do
        scripts/go.sh -C app test "./internal/${spec%%:*}" -run '^$' -fuzz "^${spec##*:}\$" -fuzztime "${each}s" || status=1
    done
}

fuzz_parse
fuzz_app
exit "$status"
