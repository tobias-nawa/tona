// The hyperparameters of qwen4exp from the metadata alone (no tensors): the M-RoPE sections and the image token id of
// the PLE hash reach the Hparams and the MoeShape, and a file without sections leaves them 0.
#include <string>
#include <utility>
#include <vector>

#include "models/qwen4exp/qwen4exp.h"
#include "testing/test_support.h"

using tona::test::GgufWriter;

namespace {

// 4 layers, every 2nd one QSA (indexer block 4); d 8 = 4 PLE heads of 2
void write_keys(GgufWriter& w, bool sections) {
    const std::string p = "qwen4exp.";
    w.header(0, sections ? 37 : 36);
    w.kv_str("general.architecture", "qwen4exp");
    for (const auto& [k, v] : std::vector<std::pair<std::string, uint32_t>>{{"block_count", 4},
                                                                            {"embedding_length", 8},
                                                                            {"hyper_connection.count", 2},
                                                                            {"hyper_connection.low_rank", 2},
                                                                            {"full_attention_interval", 2},
                                                                            {"ssm.group_count", 2},
                                                                            {"ssm.time_step_rank", 4},
                                                                            {"ssm.state_size", 4},
                                                                            {"ssm.conv_kernel", 4},
                                                                            {"ssm.inner_size", 16},
                                                                            {"attention.head_count", 4},
                                                                            {"attention.head_count_kv", 2},
                                                                            {"attention.key_length", 4},
                                                                            {"attention.value_length", 4},
                                                                            {"rope.dimension_count", 4},
                                                                            {"attention.indexer.head_count", 4},
                                                                            {"attention.indexer.key_length", 128},
                                                                            {"attention.indexer.top_k", 8},
                                                                            {"expert_count", 4},
                                                                            {"expert_used_count", 2},
                                                                            {"expert_feed_forward_length", 4},
                                                                            {"expert_shared_feed_forward_length", 4},
                                                                            {"embedding_length_per_layer_input", 2},
                                                                            {"ple.ngram_size", 3},
                                                                            {"ple.heads_per_ngram", 2},
                                                                            {"ple.conv_kernel", 4},
                                                                            {"ple.eos_token_id", 1},
                                                                            {"ple.image_token_id", 7}})
        w.kv_u32(p + k, v);
    w.kv_f32(p + "attention.layer_norm_rms_epsilon", 1e-6f);
    w.kv_f32(p + "rope.freq_base", 10000.0f);
    w.kv_arr_i32(p + "attention.compress_ratios", {0, 4, 0, 4});
    w.kv_arr_i32(p + "ple.layers", {0});
    w.kv_arr_i32(p + "ple.layer_multipliers", {1, 2, 3});
    w.kv_arr_i32(p + "ple.head_vocab_sizes", {10, 10, 10, 10});
    w.kv_arr_i32(p + "ple.head_offsets", {0, 10, 20, 30});
    if (sections) w.kv_arr_i32(p + "rope.dimension_sections", {11, 11, 10, 0, 99});
}

tona::Hparams read(const tona::test::TempDir& dir, bool sections) {
    GgufWriter w;
    write_keys(w, sections);
    const auto path = dir.path() / (sections ? "with.gguf" : "without.gguf");
    w.save(path);
    const tona::Gguf g(path.string());
    return tona::read_hparams(tona::Binder(g, "qwen4exp"));
}

void test_sections(const tona::test::TempDir& dir) {
    const tona::Hparams h = read(dir, true);
    // A fifth value does not fit the four sections and is dropped
    EXPECT(h.rope_sections[0] == 11 && h.rope_sections[1] == 11 && h.rope_sections[2] == 10 && h.rope_sections[3] == 0);
    EXPECT(h.ple_image_token == 7);
    const tona::MoeShape s = tona::moe_shape_of(h);
    EXPECT(s.ple_image_token == 7 && s.ple_ngram == 3 && s.ple_heads == 4 && s.qsa_interval == 2);
}

void test_no_sections(const tona::test::TempDir& dir) {
    const tona::Hparams h = read(dir, false);
    for (const uint32_t v : h.rope_sections) EXPECT(v == 0);
}

}  // namespace

int main() {
    return tona::test::run("qwen4exp_hparams", [] {
        const tona::test::TempDir dir("qwen4exp-hparams");
        test_sections(dir);
        test_no_sections(dir);
    });
}
