// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// TONA_KV_FORMAT against the registry: a value that a model cannot take on a graphics backend gives its one line, for
// every model and backend, so that no engine ignores the setting without a word (the AMD Ornith family and the Mac
// engines used to). A value the model supports gives nothing.
#include <string>

#include "core/registry.h"
#include "models/model_registry.h"
#include "testing/test_support.h"

namespace {

using tona::ArchId;
using tona::backend::registry::kv_format_notice;

void test_the_named_cases() {
    tona::test::set_env("TONA_KV_FORMAT", "int8");
    EXPECT(kv_format_notice("hip", ArchId::Qwen35Moe).empty());
    EXPECT(kv_format_notice("cuda", ArchId::Qwen35Moe).empty());
    const std::string mac = kv_format_notice("metal", ArchId::Qwen35Moe);
    EXPECT(mac.find("does not support TONA_KV_FORMAT=int8 on Mac") != std::string::npos);
    tona::test::set_env("TONA_KV_FORMAT", "f16");
    const std::string amd = kv_format_notice("hip", ArchId::Qwen4Exp);
    EXPECT(amd.find("does not support TONA_KV_FORMAT=f16 on AMD") != std::string::npos);
    EXPECT(amd.find("one format, int8") != std::string::npos);
    EXPECT(kv_format_notice("cuda", ArchId::NemotronHMoe).empty());
    EXPECT(kv_format_notice("cpu", ArchId::Qwen35Moe).empty());
    tona::test::unset_env("TONA_KV_FORMAT");
    EXPECT(kv_format_notice("hip", ArchId::Qwen35Moe).empty());
}

// Every registered model on every graphics backend: each format the table does not list gives a notice, each one it
// lists gives none
void test_every_model_and_backend() {
    const char* words[] = {"f16", "int8", "int4", "k8v4"};
    const struct {
        const char* name;
        tona::KvPlatform platform;
    } backends[] = {
        {"hip", tona::KvPlatform::Hip}, {"cuda", tona::KvPlatform::Cuda}, {"metal", tona::KvPlatform::Metal}};
    for (const tona::ModelDescriptor& d : tona::registered_models())
        for (const auto& b : backends) {
            const size_t i = tona::kv8::platform_index(b.platform);
            for (int w = 0; w < 4; ++w) {
                tona::test::set_env("TONA_KV_FORMAT", words[w]);
                const auto f = tona::kv8::format_of(tona::kv8::parse_request(words[w]), tona::kv8::StateFormat::None);
                const bool supported =
                    d.kv_formats.native[i] == nullptr && (d.kv_formats.supported[i] & tona::kv8::format_bit(f));
                EXPECT(kv_format_notice(b.name, d.id).empty() == supported);
            }
        }
    tona::test::unset_env("TONA_KV_FORMAT");
}

}  // namespace

int main() {
    return tona::test::run("test_kv_format_notice", [] {
        test_the_named_cases();
        test_every_model_and_backend();
    });
}
