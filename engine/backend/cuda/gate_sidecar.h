// The sidecar of the learned gate: per layer a low-rank correction of the stale gate of the expert prefetch (the router
// of layer l + 1 applied to the input of layer l), fitted offline by tools/fit_gate.py from router traces of the model
// (research/measurements/2026-11-30-cuda-expert-cache-4090.md, "low-rank correction"). Host only, so the unit test
// covers it.
//
// File `<model>.gate` next to the first GGUF file: header, then per layer pair l (0 .. n_layer - 2) the matrix A
// (rank x d, fp16, row j = the projection of the router input onto direction j) and B (n_expert x rank, fp16): the
// stale logits of layer l + 1 get B * (A * x) added. The header carries a hash of the model the file was fitted for.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "model/gguf.h"
#include "model/hasher.h"

namespace tona::cuda {

struct GateFile {
    uint32_t rank = 0, d = 0, n_expert = 0, n_pairs = 0;
    uint64_t model_hash = 0;
    std::vector<uint16_t> a, b;  // n_pairs * rank * d, n_pairs * n_expert * rank (fp16 bits)
    size_t a_per() const { return static_cast<size_t>(rank) * d; }
    size_t b_per() const { return static_cast<size_t>(n_expert) * rank; }
};

constexpr char kGateMagic[8] = {'T', 'G', 'A', 'T', 'E', '0', '0', '1'};

// What the correction depends on: the tensor table (names, types, shapes, sizes) and the bytes of every router matrix
inline uint64_t gate_model_hash(const Gguf& g) {
    Hasher h;
    std::vector<uint8_t> buf;
    for (const TensorInfo& t : g.tensors()) {
        h.bytes(t.name.data(), t.name.size());
        h.value(t.type);
        h.value(t.bytes);
        for (const uint64_t dim : t.dims) h.value(dim);
        const std::string suffix = "ffn_gate_inp.weight";
        if (t.name.size() < suffix.size() || t.name.compare(t.name.size() - suffix.size(), suffix.size(), suffix) != 0)
            continue;
        buf.resize(t.bytes);
        g.read(t, 0, buf.data(), buf.size());
        h.bytes(buf.data(), buf.size());
    }
    return h.digest();
}

inline std::string gate_sidecar_path(const Gguf& g) { return g.file_path(0) + ".gate"; }

inline bool write_gate_file(const std::string& path, const GateFile& f) {
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (fp == nullptr) return false;
    const uint32_t hdr[4] = {f.rank, f.d, f.n_expert, f.n_pairs};
    bool ok = std::fwrite(kGateMagic, 1, 8, fp) == 8 && std::fwrite(hdr, 4, 4, fp) == 4 &&
              std::fwrite(&f.model_hash, 8, 1, fp) == 1 && std::fwrite(f.a.data(), 2, f.a.size(), fp) == f.a.size() &&
              std::fwrite(f.b.data(), 2, f.b.size(), fp) == f.b.size();
    ok = (std::fclose(fp) == 0) && ok;
    return ok;
}

// What the file must match
struct GateModel {
    uint64_t hash = 0;
    uint32_t d = 0, n_expert = 0, n_layer = 0;
};

// Reads and validates the file against the model: `why` says what is wrong when it returns false. A missing file is
// not an error of the model (the stale gate stays), the caller tests for it first.
inline bool read_gate_file(const std::string& path, const GateModel& m, GateFile& out, std::string& why) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (fp == nullptr) {
        why = "cannot open " + path;
        return false;
    }
    const auto fail = [&](const std::string& msg) {
        std::fclose(fp);
        why = msg;
        return false;
    };
    char magic[8];
    uint32_t hdr[4];
    GateFile f;
    if (std::fread(magic, 1, 8, fp) != 8 || std::memcmp(magic, kGateMagic, 8) != 0) return fail("not a gate file");
    if (std::fread(hdr, 4, 4, fp) != 4 || std::fread(&f.model_hash, 8, 1, fp) != 1) return fail("short header");
    f.rank = hdr[0], f.d = hdr[1], f.n_expert = hdr[2], f.n_pairs = hdr[3];
    if (f.model_hash != m.hash) return fail("fitted for another model (hash differs)");
    if (f.d != m.d || f.n_expert != m.n_expert || f.n_pairs + 1 != m.n_layer)
        return fail("shape differs from the model");
    if (f.rank == 0 || f.rank > 1024) return fail("rank out of range");
    f.a.resize(f.n_pairs * f.a_per());
    f.b.resize(f.n_pairs * f.b_per());
    if (std::fread(f.a.data(), 2, f.a.size(), fp) != f.a.size() ||
        std::fread(f.b.data(), 2, f.b.size(), fp) != f.b.size())
        return fail("file is shorter than its header says");
    std::fclose(fp);
    out = std::move(f);
    return true;
}

}  // namespace tona::cuda
