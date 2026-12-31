// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Host unit tests verifying every advertised Metal weight type has matching kernel instantiations.
#pragma once

#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <string>

#include "testing/test_support.h"

namespace test_metal_kernel_types {

inline std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    EXPECT(f.is_open());
    if (!f.is_open()) return {};
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

inline std::set<std::string> extract_quoted_in_init(const std::string& src, const std::string& anchor) {
    std::set<std::string> out;
    const size_t pos = src.find(anchor);
    if (pos == std::string::npos) return out;
    const size_t open = src.find("= {", pos + anchor.size());
    const size_t end = open == std::string::npos ? std::string::npos : src.find("};", open);
    if (open == std::string::npos || end == std::string::npos) return out;
    for (size_t i = open; i < end; ++i) {
        if (src[i] != '"') continue;
        const size_t close = src.find('"', i + 1);
        if (close == std::string::npos || close > end) break;
        out.insert(src.substr(i + 1, close - i - 1));
        i = close;
    }
    return out;
}

inline std::string strip_line_comment(const std::string& line) {
    const size_t slash = line.find("//");
    const std::string code = slash == std::string::npos ? line : line.substr(0, slash);
    size_t start = 0;
    while (start < code.size() && std::isspace(static_cast<unsigned char>(code[start]))) ++start;
    return code.substr(start);
}

inline bool is_ident_char(char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_'; }

inline std::set<std::string> extract_macro_types(const std::string& src, const std::string& macro) {
    std::set<std::string> out;
    const std::string needle = macro + "(";
    std::istringstream in(src);
    std::string raw;
    while (std::getline(in, raw)) {
        const std::string line = strip_line_comment(raw);
        if (line.empty() || line[0] == '#') continue;
        size_t pos = 0;
        while ((pos = line.find(needle, pos)) != std::string::npos) {
            if (pos > 0 && is_ident_char(line[pos - 1])) {
                pos += needle.size();
                continue;
            }
            const size_t arg = pos + needle.size();
            const size_t close = line.find(')', arg);
            if (close == std::string::npos) break;
            const std::string name = line.substr(arg, close - arg);
            if (!name.empty()) out.insert(name);
            pos = close + 1;
        }
    }
    return out;
}

inline std::set<std::string> extract_struct_names(const std::string& src) {
    std::set<std::string> out;
    std::istringstream in(src);
    std::string raw;
    while (std::getline(in, raw)) {
        const std::string line = strip_line_comment(raw);
        if (!line.starts_with("struct ")) continue;
        size_t i = 7;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        size_t j = i;
        while (j < line.size() && is_ident_char(line[j])) ++j;
        if (j > i) out.insert(line.substr(i, j - i));
    }
    return out;
}

inline void check_all_present(const std::set<std::string>& required, const std::set<std::string>& actual,
                              const char* label) {
    for (const std::string& t : required) {
        if (!actual.contains(t)) {
            std::fprintf(stderr, "Metal kernel table missing %s(%s)\n", label, t.c_str());
        }
        EXPECT(actual.contains(t));
    }
}

inline void test_advertised_types_completeness(const std::filesystem::path& metal_dir) {
    const std::filesystem::path kernels_dir = metal_dir / "kernels";
    const std::string weights_src = read_text_file(metal_dir / "weights.mm");
    const std::string matmul_src = read_text_file(metal_dir / "matmul.mm");

    const std::set<std::string> all_types = extract_quoted_in_init(weights_src, "kernel_types()");
    EXPECT(all_types.size() >= 20u);
    EXPECT(all_types.contains("NVFP4"));
    EXPECT(all_types.contains("Q6KT"));

    std::set<std::string> non_tiled = all_types;
    non_tiled.erase("Q6KT");
    EXPECT(non_tiled.size() >= 19u);

    const std::string decode_src = read_text_file(kernels_dir / "decode.metal");
    const std::string matvec_src = read_text_file(kernels_dir / "matvec.metal");
    const std::string gemm_src = read_text_file(kernels_dir / "gemm.metal");
    const std::string gemm_moe_src = read_text_file(kernels_dir / "gemm_moe.metal");
    const std::string moe_tab_src = read_text_file(kernels_dir / "moe_table.metal");
    const std::string mma_src = read_text_file(kernels_dir / "matvec_mma.metal");
    const std::string dequant_src = read_text_file(kernels_dir / "dequant_f16.metal");

    check_all_present(all_types, extract_struct_names(decode_src), "decode.metal struct");
    check_all_present(non_tiled, extract_macro_types(matvec_src, "MV_TYPE"), "MV_TYPE");
    check_all_present(non_tiled, extract_macro_types(matvec_src, "GATHER"), "GATHER");
    check_all_present(non_tiled, extract_macro_types(gemm_src, "GEMM"), "GEMM");
    check_all_present(non_tiled, extract_macro_types(gemm_moe_src, "GEMM_MOE16"), "GEMM_MOE16");
    check_all_present(non_tiled, extract_macro_types(moe_tab_src, "MOE_TAB"), "MOE_TAB");

    // Dense-only tiled type Q6KT: dense matvec and dense GEMM instantiations.
    EXPECT(extract_macro_types(matvec_src, "MV_DENSE").contains("Q6KT"));
    EXPECT(gemm_src.contains("host_name(\"gemm_Q6KT\")"));
    EXPECT(gemm_src.contains("host_name(\"gemv_narrow_Q6KT\")"));

    // Guarded fast-path sets in matmul.mm must be subsets of advertised types and match their kernel tables.
    const std::set<std::string> mma_types = extract_quoted_in_init(matmul_src, "use_mma(");
    const std::set<std::string> dequant_types = extract_quoted_in_init(matmul_src, "use_dequant_gemm(");
    EXPECT(mma_types.size() >= 10u);
    EXPECT(dequant_types.size() >= 16u);
    check_all_present(mma_types, all_types, "kernel_types (from use_mma)");
    check_all_present(dequant_types, all_types, "kernel_types (from use_dequant_gemm)");
    check_all_present(mma_types, extract_macro_types(mma_src, "MVM"), "MVM");
    check_all_present(dequant_types, extract_macro_types(dequant_src, "DEQUANT_F16"), "DEQUANT_F16");
}

inline void test_parser_guards() {
    const std::string macro_sample =
        "#define GATHER(T) template void gather<T>();\n"
        "// GATHER(COMMENTED)\n"
        "OTHER_GATHER(PREFIXED)\n"
        "GATHER(F32)\n"
        "  GATHER(NVFP4) // GATHER(TRAILING)\n";
    const std::set<std::string> got = extract_macro_types(macro_sample, "GATHER");
    EXPECT(got.size() == 2u);
    EXPECT(got.contains("F32"));
    EXPECT(got.contains("NVFP4"));

    const std::string init_sample =
        "bool use_foo() {\n"
        "    const bool on = env(\"IGNORE_BEFORE\", 1);\n"
        "    static const std::set<std::string> xs = {\"Q4K\", \"NVFP4\"};\n"
        "    return xs.contains(\"IGNORE_AFTER\");\n"
        "}\n";
    const std::set<std::string> q = extract_quoted_in_init(init_sample, "use_foo(");
    EXPECT(q.size() == 2u);
    EXPECT(q.contains("Q4K"));
    EXPECT(q.contains("NVFP4"));
}

inline bool has_cast_with_offset(const std::string& line, const char* cast_tok, const char* off_tok) {
    const size_t pos = line.find(cast_tok);
    if (pos == std::string::npos) return false;
    const size_t cast_len = std::char_traits<char>::length(cast_tok);
    const size_t off_len = std::char_traits<char>::length(off_tok);
    size_t at = pos + cast_len;
    while ((at = line.find(off_tok, at)) != std::string::npos) {
        const size_t end = at + off_len;
        if (end >= line.size() || std::isdigit(static_cast<unsigned char>(line[end])) == 0) return true;
        at += off_len;
    }
    return false;
}

inline bool line_has_misaligned_vector_cast(const std::string& line) {
    // Reject non-packed device vector casts on known sub-aligned quant blocks and split-K strides:
    // IQ4_XS (136 B, 8 mod 16) -> uint4*, NVFP4 (36 B, 4 mod 8) -> uint2*,
    // Kolibri split-K part (130 floats = 520 B, 8 mod 16) + 2u -> float4*.
    static constexpr struct {
        const char* cast_tok;
        const char* off_tok;
    } kBadPatterns[] = {
        {"device const uint4*)", "blk + 8"}, {"device uint4*)", "blk + 8"},       {"device const uint4*)", "b + 8"},
        {"device uint4*)", "b + 8"},         {"device const uint2*)", "blk + 4"}, {"device uint2*)", "blk + 4"},
        {"device const uint2*)", "b + 4"},   {"device uint2*)", "b + 4"},         {"device float4*)", "+ 2u)"},
        {"device const float4*)", "+ 2u)"},  {"device float4*)", "+ 2)"},         {"device const float4*)", "+ 2)"},
    };
    for (const auto& pat : kBadPatterns) {
        if (has_cast_with_offset(line, pat.cast_tok, pat.off_tok)) return true;
    }
    return false;
}

inline void test_vector_cast_alignment_guards(const std::filesystem::path& metal_dir) {
    // Self-test: ensure known misaligned patterns are rejected and packed equivalents pass.
    EXPECT(line_has_misaligned_vector_cast("const uint4 q = *(device const uint4*)(blk + 8u + (ib << 4));"));
    EXPECT(line_has_misaligned_vector_cast("const uint2 q = *(device const uint2*)(blk + 4u + (s << 3));"));
    EXPECT(line_has_misaligned_vector_cast("const uint2 q = *(device const uint2*)(b + 4 + 8 * s);"));
    EXPECT(line_has_misaligned_vector_cast("((device float4*)(dst + 2u))[lane] = acc;"));
    EXPECT(line_has_misaligned_vector_cast("acc = fma(float4(c), ((device const float4*)(src + 2u))[lane], acc);"));
    EXPECT(!line_has_misaligned_vector_cast("const uint4 q = uint4(*(device const packed_uint4*)(blk + 8u));"));
    EXPECT(!line_has_misaligned_vector_cast("const packed_uint2 q = *(device const packed_uint2*)(blk + 4u);"));
    EXPECT(!line_has_misaligned_vector_cast("((device packed_float4*)(dst + 2u))[lane] = packed_float4(acc);"));
    EXPECT(!line_has_misaligned_vector_cast("uint2 q = *(device const uint2*)(b + 48 + 32 * c + 8 * sub);"));

    const std::filesystem::path kernels_dir = metal_dir / "kernels";
    size_t checked_files = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(kernels_dir)) {
        if (!entry.is_regular_file() || entry.path().extension() != ".metal") continue;
        ++checked_files;
        std::istringstream in(read_text_file(entry.path()));
        std::string raw;
        size_t lineno = 0;
        while (std::getline(in, raw)) {
            ++lineno;
            const std::string line = strip_line_comment(raw);
            if (line_has_misaligned_vector_cast(line)) {
                std::fprintf(stderr, "Misaligned Metal vector cast in %s:%zu: %s\n",
                             entry.path().filename().string().c_str(), lineno, line.c_str());
                EXPECT(false);
            }
        }
    }
    EXPECT(checked_files >= 30u);

    // Confirm fixed sites explicitly use packed_* loads and stores.
    const std::string gemm_load = read_text_file(kernels_dir / "gemm_load.metal");
    const std::string decode = read_text_file(kernels_dir / "decode.metal");
    const std::string kolibri_attn = read_text_file(kernels_dir / "models/kolibri_attn.metal");
    EXPECT(gemm_load.contains("(device const packed_uint4*)(blk + 8u + (ib << 4))"));
    EXPECT(gemm_load.contains("(device const packed_uint2*)(blk + 4u + (s << 3))"));
    EXPECT(decode.contains("(device const packed_uint2*)(b + 4 + 8 * s)"));
    EXPECT(kolibri_attn.contains("(device packed_float4*)(dst + 2u)"));
    EXPECT(kolibri_attn.contains("(device const packed_float4*)(src + 2u)"));
}

inline void run_all(const std::filesystem::path& metal_dir) {
    test_parser_guards();
    test_advertised_types_completeness(metal_dir);
    test_vector_cast_alignment_guards(metal_dir);
}

}  // namespace test_metal_kernel_types
