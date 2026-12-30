// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// models/kv_choice.h: one setting for every model. Unset and "auto" give the start of the model, a supported word gives
// that format, an unsupported word gives the start with one plain notice, and a word nobody knows is an error.
#include <stdexcept>
#include <string>

#include "models/kv_choice.h"
#include "testing/test_support.h"

namespace {

using namespace tona::kv8;
using tona::KvPlatform;

void test_parse() {
    EXPECT(parse_request(nullptr) == Request::Auto);
    EXPECT(parse_request("") == Request::Auto);
    EXPECT(parse_request("auto") == Request::Auto);
    EXPECT(parse_request("f16") == Request::F16);
    EXPECT(parse_request("int8") == Request::Int8);
    EXPECT(parse_request("int4") == Request::Int4);
    EXPECT(parse_request("k8v4") == Request::K8V4);
    std::string what;
    try {
        parse_request("int2");
    } catch (const std::invalid_argument& e) {
        what = e.what();
    }
    EXPECT(what.contains("TONA_KV_FORMAT=int2"));
    EXPECT(what.contains("auto, f16, int8, int4, k8v4"));
}

// A made-up model: starts with int8 everywhere, supports f16 and int8 on CUDA, Metal and CPU, everything on HIP
ModelFormats toy() {
    const uint32_t basic = format_bit(StateFormat::F16) | format_bit(StateFormat::Int8);
    ModelFormats m;
    m.model = "Toy";
    m.start = {StateFormat::Int8, StateFormat::Int8, StateFormat::Int8, StateFormat::Int8};
    m.supported = {basic | format_bit(StateFormat::Int4) | format_bit(StateFormat::K8V4), basic, basic, basic};
    return m;
}

void test_resolve() {
    const ModelFormats m = toy();
    Resolved r = resolve(m, KvPlatform::Cuda, Request::Auto);
    EXPECT(r.format == StateFormat::Int8 && r.notice.empty());
    r = resolve(m, KvPlatform::Cuda, Request::F16);
    EXPECT(r.format == StateFormat::F16 && r.notice.empty());
    r = resolve(m, KvPlatform::Hip, Request::K8V4);
    EXPECT(r.format == StateFormat::K8V4 && r.notice.empty());
    r = resolve(m, KvPlatform::Cuda, Request::K8V4);
    EXPECT(r.format == StateFormat::Int8);
    EXPECT(r.notice == "Toy does not support TONA_KV_FORMAT=k8v4 on NVIDIA; it supports f16 and int8 and uses int8.");
}

void test_words() {
    EXPECT(supported_words(format_bit(StateFormat::F16)) == "f16");
    EXPECT(supported_words(format_bit(StateFormat::F16) | format_bit(StateFormat::K8V4)) == "f16 and k8v4");
    EXPECT(supported_words(format_bit(StateFormat::F16) | format_bit(StateFormat::Int8) |
                           format_bit(StateFormat::K8V4)) == "f16, int8 and k8v4");
    EXPECT(std::string(format_word(StateFormat::None)) == "none");
}

void test_single_format_and_native() {
    const ModelFormats one = single_format_rows("Mono", StateFormat::F16);
    const Resolved r = resolve(one, KvPlatform::Metal, Request::Int8);
    EXPECT(r.format == StateFormat::F16);
    EXPECT(r.notice == "Mono does not support TONA_KV_FORMAT=int8 on Mac; its cache has one format, f16.");
    EXPECT(resolve(one, KvPlatform::Metal, Request::F16).notice.empty());
    const ModelFormats nat = native_rows("Fp", "nvfp4");
    const Resolved n = resolve(nat, KvPlatform::Hip, Request::K8V4);
    EXPECT(n.native_only);
    EXPECT(n.notice == "Fp does not support TONA_KV_FORMAT=k8v4 on AMD; its cache has one format, nvfp4.");
    EXPECT(resolve(nat, KvPlatform::Cuda, Request::Auto).notice.empty());
    const ModelFormats card = int8_card_rows("Dense");
    EXPECT(resolve(card, KvPlatform::Cuda, Request::F16).format == StateFormat::F16);
    EXPECT(resolve(card, KvPlatform::Hip, Request::F16).format == StateFormat::Int8);
    EXPECT(resolve(card, KvPlatform::Metal, Request::Auto).format == StateFormat::F16);
    EXPECT(resolve(card, KvPlatform::Cpu, Request::Auto).native_only);
    EXPECT(resolve(card, KvPlatform::Cpu, Request::Int8).notice ==
           "Dense does not support TONA_KV_FORMAT=int8 on CPU; its cache has one format, f32.");
}

}  // namespace

int main() {
    return tona::test::guard("kv_choice", [&] {
        test_parse();
        test_resolve();
        test_words();
        test_single_format_and_native();
        return tona::test::finish("kv_choice");
    });
}
