// Dynamic cuBLASLt wrapper (dlopen libcublasLt.so.13/12) for FP16 Tensor-Core GEMMs during chunked prefill.
// Caches descriptors, layouts, and heuristic algos per (M, N, K, fp16_acc, ws_mode) and supports disjoint workspace
// slices for concurrent multi-stream MoE expert GEMMs.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <cstdlib>
#include <filesystem>
#else
#include <dlfcn.h>
#endif
#include <library_types.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/gemm_rows.h"
#include "backends/cuda/win/dll_search.h"

// Runtime loading of the cuBLASLt library: dlopen on Linux, LoadLibrary on Windows (the library ships with the driver
// package or the toolkit, so it is not linked at build time).
namespace tona::cuda::dyn {
#ifdef _WIN32
// The optional cuBLASLt of the user's CUDA installation, never found through PATH or the current directory: only by
// absolute path from the application folder or %CUDA_PATH%\bin, loaded with the application folder and System32 as the
// only places for its own dependencies. The release ships no NVIDIA library; without one the fallback kernels run.
inline void* open_cublaslt() {
    wchar_t exe[MAX_PATH];
    const DWORD n = GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::filesystem::path app = n > 0 && n < MAX_PATH ? std::filesystem::path(exe).parent_path() : "";
    const char* cuda = std::getenv("CUDA_PATH");
    for (const auto& file : dll::candidates(app, cuda ? cuda : "", {"cublasLt64_13.dll", "cublasLt64_12.dll"})) {
        HMODULE m =
            LoadLibraryExW(file.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (m) {
            std::fprintf(stderr, "cuBLASLt: loaded %s\n", file.string().c_str());
            return reinterpret_cast<void*>(m);
        }
    }
    std::fprintf(stderr, "cuBLASLt: not found next to the program or in CUDA_PATH\\bin, the fallback runs\n");
    return nullptr;
}
inline void* sym(void* lib, const char* name) {
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
}
inline void close(void* lib) { FreeLibrary(static_cast<HMODULE>(lib)); }
#else
inline void* open(const char* name) { return dlopen(name, RTLD_LAZY); }
inline void* sym(void* lib, const char* name) { return dlsym(lib, name); }
inline void close(void* lib) { dlclose(lib); }
#endif
}  // namespace tona::cuda::dyn

namespace tona::cuda {

constexpr int kLtWsSlices = 4;

// A prompt cut at another token must leave the same state (docs/use/prompt-cache.md), so a row must be summed in the
// same order whatever M is. cuBLASLt breaks that in two ways (measured with the cut check of tona-check,
// research/measurements/2026-11-29-cuda-spark-unified.md). TONA_CUDA_LT_CANON selects what the plan does about it:
//  0: nothing, every shape takes the heuristic's algorithm;
//  1 (default; Bolt: 2): dense GEMMs below the prefill chunk reuse the algorithm of M = chunk (set_canon_m), and thin
//  shapes
//     (N <= 64, DeltaNet beta and alpha) run a kernel with one fixed order (kernels/gemm_rows.h); free in speed;
//  2: also the experts' GEMMs (M = tokens routed to one expert) use the algorithm of M = kLtExpertCanonM. Below that
//     M the order still changed with M (measured), and it costs prefill speed (Coder about -21 %).
constexpr int kLtExpertCanonM = 512;

struct LtAlgo {
    uint64_t data[8];
};

struct LtHeuristic {
    LtAlgo algo;
    size_t workspace_size;
    int state;
    float waves_count;
    int reserved[4];
};

struct LtShapeKey {
    int m;
    int n;
    int k;
    int flags;      // bit 0: fp16_acc, bit 1: sliced workspace
    int canon = 0;  // GemmShape::canon_m
    bool operator==(const LtShapeKey& o) const {
        return m == o.m && n == o.n && k == o.k && flags == o.flags && canon == o.canon;
    }
};

struct LtShapeHash {
    size_t operator()(const LtShapeKey& s) const noexcept {
        size_t h = static_cast<size_t>(s.m) * 2654435761ull;
        h ^= static_cast<size_t>(s.n) * 2246822519ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(s.k) * 3266489917ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(s.flags) * 668265263ull + static_cast<size_t>(s.canon) * 374761393ull;
        return h;
    }
};

struct LtPlan {
    void* desc = nullptr;
    void* la = nullptr;
    void* lb = nullptr;
    void* lc = nullptr;
    LtAlgo algo{};
};

struct GemmShape {
    int m = 0;
    int n = 0;
    int k = 0;
    bool fp16_acc = false;
    int ws_slice = -1;  // -1: full 32 MiB workspace; 0..3: disjoint 8 MiB slice for concurrent streams
    int canon_m =
        0;  // 0: the algorithm of the prefill chunk below the chunk size; > 0: the algorithm of M = canon_m for every M
};

class CublasLt {
public:
    CublasLt() {
#ifdef _WIN32
        lib_ = dyn::open_cublaslt();
#else
        const char* libs[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
        for (const char* name : libs) {
            lib_ = dyn::open(name);
            if (lib_) break;
        }
#endif
        if (!lib_) return;
        load_syms();
        if (!create_ || !matmul_ || !get_heur_) return;
        if (create_(&handle_) != 0) {
            handle_ = nullptr;
            return;
        }
        ws_.alloc(32ull * 1024 * 1024);
    }

    ~CublasLt() {
        for (auto& [_, pl] : cache_) {
            if (pl.la && layout_destroy_) layout_destroy_(pl.la);
            if (pl.lb && layout_destroy_) layout_destroy_(pl.lb);
            if (pl.lc && layout_destroy_) layout_destroy_(pl.lc);
            if (pl.desc && desc_destroy_) desc_destroy_(pl.desc);
        }
        cache_.clear();
        if (handle_ && destroy_) destroy_(handle_);
        if (lib_) dyn::close(lib_);
    }

    CublasLt(const CublasLt&) = delete;
    CublasLt& operator=(const CublasLt&) = delete;

    bool available() const { return handle_ != nullptr; }
    // The largest M the prefill uses (its chunk size); call before the first gemm_nt
    void set_canon_m(int m) { canon_m_ = m; }
    // The engine's default level of TONA_CUDA_LT_CANON (the variable still wins)
    void set_default_level(int level) {
        level_ = level_env_ >= 0 ? static_cast<int>(level_env_) : level;
        canon_ = level_ >= 1;
        experts_canon_ = level_ >= 2;
    }
    size_t workspace_bytes() const { return ws_.bytes(); }

    // Row-major C[M, N] = A[M, K] * B[N, K]^T (A, B are __half; C is float when !fp16_acc, __half when fp16_acc).
    void gemm_nt_stream(const __half* a, const __half* b, void* c, GemmShape sh, int ws_slice, cudaStream_t st) {
        sh.ws_slice = ws_slice;
        gemm_nt(a, b, c, sh, st);
    }

    void gemm_nt(const __half* a, const __half* b, void* c, const GemmShape& sh, cudaStream_t st) {
        if (!handle_) throw std::runtime_error("CUDA backend: libcublasLt is not available");
        if (sh.m <= 0 || sh.n <= 0 || sh.k <= 0) return;

        if (canon_ && !sh.fp16_acc && kern::launch_gemm_rows_nt({a, b, static_cast<float*>(c), sh.m, sh.n, sh.k}, st))
            return;

        const bool sliced = (sh.ws_slice >= 0 && sh.ws_slice < kLtWsSlices);
        const size_t slice_b = ws_.bytes() / kLtWsSlices;
        void* ws_ptr = sliced ? (ws_.as<uint8_t>() + static_cast<size_t>(sh.ws_slice) * slice_b) : ws_.raw();
        const size_t ws_len = sliced ? slice_b : ws_.bytes();

        const LtPlan& pl = get_plan(shape_key(sh, sliced), ws_len);
        const float af = 1.0f;
        const float bf = 0.0f;
        const __half ah = __float2half(1.0f);
        const __half bh = __float2half(0.0f);
        const void* alpha = sh.fp16_acc ? static_cast<const void*>(&ah) : static_cast<const void*>(&af);
        const void* beta = sh.fp16_acc ? static_cast<const void*>(&bh) : static_cast<const void*>(&bf);

        const int rc = matmul_(handle_, pl.desc, alpha, b, pl.la, a, pl.lb, beta, c, pl.lc, c, pl.lc, &pl.algo, ws_ptr,
                               ws_len, st);
        check_lt(rc, "cublasLtMatmul");
    }

private:
    // canon < 0: this shape keeps the heuristic's algorithm (experts' GEMMs unless TONA_CUDA_LT_CANON=2)
    LtShapeKey shape_key(const GemmShape& sh, bool sliced) const {
        const int canon = (sh.canon_m > 0 && !experts_canon_) ? -1 : sh.canon_m;
        return {sh.m, sh.n, sh.k, (sh.fp16_acc ? 1 : 0) | (sliced ? 2 : 0), canon};
    }

    const LtPlan& get_plan(const LtShapeKey& key, size_t max_ws) {
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        constexpr int kCompute32F = 68;
        constexpr int kCompute16F = 64;
        constexpr int kOpN = 0;
        constexpr int kOpT = 1;
        constexpr int kAttrTransA = 3;
        constexpr int kAttrTransB = 4;
        const bool fp16_acc = (key.flags & 1) != 0;
        const cudaDataType_t c_type = fp16_acc ? CUDA_R_16F : CUDA_R_32F;
        const cudaDataType_t scale_type = fp16_acc ? CUDA_R_16F : CUDA_R_32F;
        const int comp = fp16_acc ? kCompute16F : kCompute32F;

        LtPlan pl{};
        check_lt(desc_create_(&pl.desc, comp, scale_type), "desc_create");
        int op_a = kOpT;
        int op_b = kOpN;
        check_lt(desc_set_(pl.desc, kAttrTransA, &op_a, sizeof(op_a)), "desc_set transA");
        check_lt(desc_set_(pl.desc, kAttrTransB, &op_b, sizeof(op_b)), "desc_set transB");
        check_lt(layout_create_(&pl.la, CUDA_R_16F, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.n), key.k),
                 "layout A");
        check_lt(layout_create_(&pl.lb, CUDA_R_16F, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.m), key.k),
                 "layout B");
        check_lt(layout_create_(&pl.lc, c_type, static_cast<uint64_t>(key.n), static_cast<uint64_t>(key.m), key.n),
                 "layout C");

        if (!pick_algo(pl, key, max_ws)) {
            layout_destroy_(pl.la);
            layout_destroy_(pl.lb);
            layout_destroy_(pl.lc);
            desc_destroy_(pl.desc);
            throw std::runtime_error("CUDA cuBLASLt: no heuristic algorithm found");
        }
        return cache_.emplace(key, pl).first->second;
    }

    // One algorithm per plan: the one of M = canon_m_ when M is below it and the algorithm fits, else the heuristic's
    bool pick_algo(LtPlan& pl, const LtShapeKey& key, size_t max_ws) {
        void* pref = nullptr;
        constexpr int kPrefMaxWs = 1;
        check_lt(pref_create_(&pref), "pref_create");
        check_lt(pref_set_(pref, kPrefMaxWs, &max_ws, sizeof(max_ws)), "pref_set ws");
        LtHeuristic heur{};
        int found = 0;
        const int rc = get_heur_(handle_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &found);
        pref_destroy_(pref);
        if (rc != 0 || found == 0) return false;
        pl.algo = heur.algo;
        const int cm = key.canon > 0 ? key.canon : canon_m_;
        if (!canon_ || !check_ || key.canon < 0 || (key.canon == 0 && key.m >= cm) || key.m == cm) return true;
        const LtAlgo canon = get_plan({cm, key.n, key.k, key.flags, key.canon}, max_ws).algo;
        LtHeuristic res{};
        if (check_(handle_, pl.desc, pl.la, pl.lb, pl.lc, pl.lc, &canon, &res) == 0 && res.state == 0 &&
            res.workspace_size <= max_ws)
            pl.algo = canon;
        return true;
    }

    static void check_lt(int rc, const char* what) {
        if (rc != 0)
            throw std::runtime_error(std::string("CUDA cuBLASLt error in ") + what + ": " + std::to_string(rc));
    }

    void load_syms() {
        create_ = reinterpret_cast<decltype(create_)>(dyn::sym(lib_, "cublasLtCreate"));
        destroy_ = reinterpret_cast<decltype(destroy_)>(dyn::sym(lib_, "cublasLtDestroy"));
        desc_create_ = reinterpret_cast<decltype(desc_create_)>(dyn::sym(lib_, "cublasLtMatmulDescCreate"));
        desc_destroy_ = reinterpret_cast<decltype(desc_destroy_)>(dyn::sym(lib_, "cublasLtMatmulDescDestroy"));
        desc_set_ = reinterpret_cast<decltype(desc_set_)>(dyn::sym(lib_, "cublasLtMatmulDescSetAttribute"));
        layout_create_ = reinterpret_cast<decltype(layout_create_)>(dyn::sym(lib_, "cublasLtMatrixLayoutCreate"));
        layout_destroy_ = reinterpret_cast<decltype(layout_destroy_)>(dyn::sym(lib_, "cublasLtMatrixLayoutDestroy"));
        pref_create_ = reinterpret_cast<decltype(pref_create_)>(dyn::sym(lib_, "cublasLtMatmulPreferenceCreate"));
        pref_destroy_ = reinterpret_cast<decltype(pref_destroy_)>(dyn::sym(lib_, "cublasLtMatmulPreferenceDestroy"));
        pref_set_ = reinterpret_cast<decltype(pref_set_)>(dyn::sym(lib_, "cublasLtMatmulPreferenceSetAttribute"));
        get_heur_ = reinterpret_cast<decltype(get_heur_)>(dyn::sym(lib_, "cublasLtMatmulAlgoGetHeuristic"));
        check_ = reinterpret_cast<decltype(check_)>(dyn::sym(lib_, "cublasLtMatmulAlgoCheck"));
        matmul_ = reinterpret_cast<decltype(matmul_)>(dyn::sym(lib_, "cublasLtMatmul"));
    }

    void* lib_ = nullptr;
    void* handle_ = nullptr;
    DevBuf ws_;
    int canon_m_ = 2048;
    int64_t level_env_ = env::integer("TONA_CUDA_LT_CANON", -1);  // < 0: not set, the engine's default holds
    int level_ = 1;
    bool canon_ = true;
    bool experts_canon_ = false;
    std::unordered_map<LtShapeKey, LtPlan, LtShapeHash> cache_;

    int (*create_)(void**) = nullptr;
    int (*destroy_)(void*) = nullptr;
    int (*desc_create_)(void**, int, cudaDataType_t) = nullptr;
    int (*desc_destroy_)(void*) = nullptr;
    int (*desc_set_)(void*, int, const void*, size_t) = nullptr;
    int (*layout_create_)(void**, cudaDataType_t, uint64_t, uint64_t, int64_t) = nullptr;
    int (*layout_destroy_)(void*) = nullptr;
    int (*pref_create_)(void**) = nullptr;
    int (*pref_destroy_)(void*) = nullptr;
    int (*pref_set_)(void*, int, const void*, size_t) = nullptr;
    int (*get_heur_)(void*, void*, void*, void*, void*, void*, void*, int, LtHeuristic*, int*) = nullptr;
    int (*check_)(void*, void*, void*, void*, void*, void*, const LtAlgo*, LtHeuristic*) = nullptr;
    int (*matmul_)(void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*, void*,
                   void*, void*, const LtAlgo*, void*, size_t, cudaStream_t) = nullptr;
};

}  // namespace tona::cuda
