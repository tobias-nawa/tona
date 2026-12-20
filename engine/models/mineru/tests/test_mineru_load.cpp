// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Loading and validating the GGUF pair: the synthetic pair, refusals with plain messages, and the real files when
// they are present under work/models/mineru-2.5-pro/.
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>

#include "models/mineru/hparams.h"
#include "models/mineru/mineru_model.h"
#include "models/mineru/tests/mini_mineru_fixture.h"

namespace {

using namespace tona::mineru;
namespace fs = std::filesystem;

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Loads and returns the error text, empty when the load worked.
std::string load_error(const std::string& text, const std::string& vision) {
    try {
        (void)Model::load(text, vision);
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return {};
}

bool mentions(const std::string& msg, std::string_view needle) { return msg.find(needle) != std::string::npos; }

void test_mini_pair(const fs::path& dir) {
    const std::string text = (dir / "t.gguf").string(), vision = (dir / "v.gguf").string();
    for (uint32_t type : {0u, 1u, 8u}) {
        test::MiniOptions o;
        o.text_type = type;
        o.vision_type = type == 8 ? 1 : type;
        test::write_text(text, o);
        test::write_vision(vision, o);
        check(load_error(text, vision).empty(), "the synthetic pair loads");
    }
    test::MiniOptions o;
    test::write_text(text, o);
    test::write_vision(vision, o);
    check(mentions(load_error(vision, text), "vision projector"), "swapped files are named");
    check(mentions(load_error(text, text), "text model") || mentions(load_error(text, text), "expected 'clip'"),
          "two text models are refused");

    o.proj_dim_delta = 32;
    test::write_vision(vision, o);
    check(mentions(load_error(text, vision), "do not belong together"), "a mismatched pair is refused");

    o = {};
    o.drop_text_tensor = true;
    test::write_text(text, o);
    test::write_vision(vision, o);
    check(mentions(load_error(text, vision), "attn_output.weight"), "a missing tensor is named");

    check(!load_error((dir / "missing.gguf").string(), vision).empty(), "a missing file is an error");
}

void test_hparams_of_mini(const fs::path& dir) {
    const std::string text = (dir / "t2.gguf").string(), vision = (dir / "v2.gguf").string();
    test::MiniOptions o;
    test::write_text(text, o);
    test::write_vision(vision, o);
    const tona::Gguf gt(text), gv(vision);
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    check(th.n_layer == 2 && th.head_dim == 16 && th.n_vocab == test::MiniDims::kVocab, "text hparams");
    check(th.mrope_sections[0] == 2 && th.mrope_sections[1] == 3 && th.mrope_sections[2] == 3, "rope sections");
    check(vh.n_layer == 2 && vh.head_dim == 16 && vh.n_ff == 128 && vh.proj_dim == 64, "vision hparams");
    check(std::fabs(vh.mean[0] - 0.48145466f) < 1e-6f, "image mean");
    const TextWeights tw = bind_text(gt, th);
    const VisionWeights vw = bind_vision(gv, vh);
    check(tw.layers.size() == 2 && vw.layers.size() == 2 && vw.patch_embd[1] != nullptr, "bindings");
}

void test_real_files() {
    const fs::path root = fs::path(__FILE__).parent_path() / "../../../../work/models/mineru-2.5-pro";
    const fs::path text = root / "MinerU2.5-Pro-2605-1.2B.Q8_0.gguf",
                   vision = root / "MinerU2.5-Pro-2605-1.2B.mmproj-f16.gguf";
    if (!fs::exists(text) || !fs::exists(vision)) {
        std::printf("mineru_load: real files not present, skipped\n");
        return;
    }
    check(load_error(text.string(), vision.string()).empty(), "the real pair loads");
    const tona::Gguf gt(text.string()), gv(vision.string());
    const TextHparams th = read_text_hparams(gt);
    const VisionHparams vh = read_vision_hparams(gv);
    check(th.n_layer == 24 && th.n_embd == 896 && th.n_head == 14 && th.n_head_kv == 2 && th.n_vocab == 151936,
          "real text hparams");
    check(vh.n_layer == 32 && vh.n_embd == 1280 && vh.n_head == 16 && vh.n_ff == 5120 && vh.proj_dim == 896,
          "real vision hparams");
    check(mentions(load_error(vision.string(), text.string()), "vision projector"), "real files swapped");
}

}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / "tona_mineru_load_test";
    fs::create_directories(dir);
    test_mini_pair(dir);
    test_hparams_of_mini(dir);
    test_real_files();
    fs::remove_all(dir);
    if (g_failures == 0) std::printf("mineru_load: ok\n");
    return g_failures == 0 ? 0 : 1;
}
