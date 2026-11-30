// The sidecar of the learned gate: round trip, the checks against the model (hash, shape, length), the model hash.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "backend/cuda/gate_sidecar.h"
#include "tests/test_support.h"

namespace {

using namespace tona::cuda;
using tona::test::GgufWriter;

constexpr uint32_t kD = 8, kE = 4, kRank = 2, kLayers = 3;

GateFile make_file(uint64_t hash) {
    GateFile f;
    f.rank = kRank, f.d = kD, f.n_expert = kE, f.n_pairs = kLayers - 1, f.model_hash = hash;
    for (size_t i = 0; i < f.n_pairs * f.a_per(); ++i) f.a.push_back(static_cast<uint16_t>(i + 1));
    for (size_t i = 0; i < f.n_pairs * f.b_per(); ++i) f.b.push_back(static_cast<uint16_t>(1000 + i));
    return f;
}

// A GGUF with two router tensors; `fill` is their content
std::string write_model(const std::filesystem::path& dir, float fill, const std::string& name) {
    GgufWriter w;
    w.header(3, 1);
    w.kv_str("general.architecture", "qwen4exp");
    w.tensor("blk.0.ffn_gate_inp.weight", {4, 2}, 0, 0);
    w.tensor("blk.1.ffn_gate_inp.weight", {4, 2}, 0, 32);
    w.tensor("blk.1.ffn_gate_inp_shexp.weight", {4}, 0, 64);
    w.align();
    for (int i = 0; i < 8; ++i) w.put<float>(fill + static_cast<float>(i));
    for (int i = 0; i < 8; ++i) w.put<float>(fill - static_cast<float>(i));
    for (int i = 0; i < 4; ++i) w.put<float>(3.0f);
    const std::filesystem::path p = dir / name;
    w.save(p);
    return p.string();
}

void test_round_trip_and_checks() {
    tona::test::TempDir dir("gate_sidecar");
    const std::string path = (dir.path() / "m.gguf.gate").string();
    const GateModel ok_model{0xabcdef12ull, kD, kE, kLayers};
    const GateFile f = make_file(0xabcdef12ull);
    EXPECT(write_gate_file(path, f));
    GateFile g;
    std::string why;
    EXPECT(read_gate_file(path, ok_model, g, why));
    EXPECT(g.rank == kRank && g.a == f.a && g.b == f.b && g.model_hash == f.model_hash);
    EXPECT(!read_gate_file(path, GateModel{0x1ull, kD, kE, kLayers}, g, why) &&
           why.find("another model") != std::string::npos);
    EXPECT(!read_gate_file(path, GateModel{0xabcdef12ull, kD + 1, kE, kLayers}, g, why) &&
           why.find("shape") != std::string::npos);
    EXPECT(!read_gate_file(path, GateModel{0xabcdef12ull, kD, kE, kLayers + 1}, g, why));
    EXPECT(!read_gate_file((dir.path() / "missing").string(), ok_model, g, why));
    std::filesystem::resize_file(path, std::filesystem::file_size(path) - 2);
    EXPECT(!read_gate_file(path, ok_model, g, why) && why.find("shorter") != std::string::npos);
    {
        std::ofstream junk(path, std::ios::binary | std::ios::trunc);
        junk << "this is not a gate file at all, just text";
    }
    EXPECT(!read_gate_file(path, GateModel{0, kD, kE, kLayers}, g, why) && why.find("not a gate") != std::string::npos);
}

void test_model_hash() {
    tona::test::TempDir dir("gate_hash");
    const tona::Gguf a(write_model(dir.path(), 1.0f, "a.gguf"));
    const tona::Gguf a2(write_model(dir.path(), 1.0f, "a2.gguf"));
    const tona::Gguf b(write_model(dir.path(), 2.0f, "b.gguf"));
    EXPECT(gate_model_hash(a) == gate_model_hash(a2));
    EXPECT(gate_model_hash(a) != gate_model_hash(b));  // a router matrix differs
    EXPECT(gate_sidecar_path(a) == (dir.path() / "a.gguf").string() + ".gate");
}

}  // namespace

int main() {
    return tona::test::run("gate sidecar", [] {
        test_round_trip_and_checks();
        test_model_hash();
    });
}
