// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// libFuzzer: JSON Schema compilation and incremental byte-level automaton + token mask computation.
// Build and run: scripts/fuzz.sh
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "base/json_safe.h"
#include "server/schema/json_schema.h"
#include "server/schema/json_schema_compile.h"

namespace {

using namespace tona::server::schema;

const VocabIndex& fuzz_vocab() {
    static const VocabIndex kVocab = [] {
        std::vector<std::string> pieces;
        for (int c = 0x20; c < 0x7F; ++c) pieces.emplace_back(1, static_cast<char>(c));
        pieces.emplace_back("\n");
        pieces.emplace_back("true");
        pieces.emplace_back("false");
        pieces.emplace_back("null");
        pieces.emplace_back(R"("a":)");
        const auto eos = static_cast<int32_t>(pieces.size());
        pieces.emplace_back("<eos>");
        return VocabIndex::from_pieces(pieces, {eos});
    }();
    return kVocab;
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    if (size < 3) return 0;
    const size_t split =
        std::min<size_t>(size - 2, (static_cast<size_t>(data[0]) | (static_cast<size_t>(data[1]) << 8)));
    const std::string_view schema_sv(reinterpret_cast<const char*>(data + 2), split);
    const std::string_view stream_sv(reinterpret_cast<const char*>(data + 2 + split), size - 2 - split);

    const json doc = tona::safe_json_parse(schema_sv);
    if (doc.is_discarded() || !doc.is_object()) return 0;

    std::shared_ptr<const CompiledSchema> cs;
    try {
        cs = compile_json_schema(doc);
    } catch (const std::invalid_argument&) {
        return 0;  // allowed: malformed or unsupported schema rejected
    }

    JsonSchemaConstrainer c(cs);
    std::vector<uint8_t> mask;
    c.compute_mask(fuzz_vocab(), mask);
    (void)c.can_accept(stream_sv);
    for (size_t i = 0; i < stream_sv.size(); i += 3) {
        const std::string_view chunk = stream_sv.substr(i, std::min<size_t>(3, stream_sv.size() - i));
        if (!c.advance(chunk)) break;
        c.compute_mask(fuzz_vocab(), mask);
        (void)c.is_complete();
        (void)c.can_continue();
    }
    return 0;
}
