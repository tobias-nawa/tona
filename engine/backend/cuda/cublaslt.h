// Dynamic cuBLASLt wrapper (dlopen libcublasLt.so.13/12) for FP16 Tensor-Core GEMMs during chunked prefill.
// Requires no cublasLt-dev headers at compile time and caches heuristic algos per (M, N, K, fp16_acc) shape.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <library_types.h>

#include <cstdint>
#include <stdexcept>
#include <unordered_map>

#include "backend/cuda/device.h"

namespace tona::cuda {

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

constexpr int kLtWsSlices = 4;

struct LtShapeKey {
    int m;
    int n;
    int k;
    int fp16_acc;
    int sliced;
    bool operator==(const LtShapeKey& o) const {
        return m == o.m && n == o.n && k == o.k && fp16_acc == o.fp16_acc && sliced == o.sliced;
    }
};

struct LtShapeHash {
    size_t operator()(const LtShapeKey& s) const noexcept {
        size_t h = static_cast<size_t>(s.m) * 2654435761ull;
        h ^= static_cast<size_t>(s.n) * 2246822519ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(s.k) * 3266489917ull + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(s.fp16_acc) * 668265263ull;
        h ^= static_cast<size_t>(s.sliced) * 374761393ull;
        return h;
    }
};

struct GemmShape {
    int m = 0;
    int n = 0;
    int k = 0;
    bool fp16_acc = false;
};

class CublasLt {
public:
    CublasLt() {
        const char* libs[] = {"libcublasLt.so.13", "libcublasLt.so.12", "libcublasLt.so"};
        for (const char* name : libs) {
            lib_ = dlopen(name, RTLD_LAZY);
            if (lib_) break;
        }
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
        for (const auto& [_, p] : cache_) {
            if (p.lc && layout_destroy_) layout_destroy_(p.lc);
            if (p.lb && layout_destroy_) layout_destroy_(p.lb);
            if (p.la && layout_destroy_) layout_destroy_(p.la);
            if (p.desc && desc_destroy_) desc_destroy_(p.desc);
        }
        cache_.clear();
        if (handle_ && destroy_) destroy_(handle_);
        if (lib_) dlclose(lib_);
    }

    CublasLt(const CublasLt&) = delete;
    CublasLt& operator=(const CublasLt&) = delete;

    bool available() const { return handle_ != nullptr; }
    size_t workspace_bytes() const { return ws_.bytes(); }

    // Row-major C[M, N] = A[M, K] * B[N, K]^T (A, B are __half; C is float when !fp16_acc, __half when fp16_acc).
    void gemm_nt(const __half* a, const __half* b, void* c, const GemmShape& sh, cudaStream_t st) {
        gemm_nt_impl(a, b, c, sh, -1, st);
    }

    void gemm_nt_stream(const __half* a, const __half* b, void* c, const GemmShape& sh, int ws_slice, cudaStream_t st) {
        gemm_nt_impl(a, b, c, sh, ws_slice, st);
    }

    void gemm_nt_impl(const __half* a, const __half* b, void* c, const GemmShape& sh, int ws_slice, cudaStream_t st) {
        if (!handle_) throw std::runtime_error("CUDA backend: libcublasLt is not available");
        if (sh.m <= 0 || sh.n <= 0 || sh.k <= 0) return;
        const int sliced = (ws_slice >= 0) ? 1 : 0;
        const LtPlan& plan = get_plan({sh.m, sh.n, sh.k, sh.fp16_acc ? 1 : 0, sliced});
        const float af = 1.0f;
        const float bf = 0.0f;
        const __half ah = __float2half(1.0f);
        const __half bh = __float2half(0.0f);
        const void* alpha = sh.fp16_acc ? static_cast<const void*>(&ah) : static_cast<const void*>(&af);
        const void* beta = sh.fp16_acc ? static_cast<const void*>(&bh) : static_cast<const void*>(&bf);
        const size_t slice_bytes = ws_.bytes() / kLtWsSlices;
        void* ws_ptr =
            sliced ? static_cast<uint8_t*>(ws_.raw()) + static_cast<size_t>(ws_slice) * slice_bytes : ws_.raw();
        const size_t ws_len = sliced ? slice_bytes : ws_.bytes();
        const int rc = matmul_(handle_, plan.desc, alpha, b, plan.la, a, plan.lb, beta, c, plan.lc, c, plan.lc,
                               &plan.algo, ws_ptr, ws_len, st);
        check_lt(rc, "cublasLtMatmul");
    }

private:
    struct LtPlan {
        LtAlgo algo{};
        void* desc = nullptr;
        void* la = nullptr;
        void* lb = nullptr;
        void* lc = nullptr;
    };

    // Cache descriptors, layouts, and heuristic algo per (M, N, K, fp16_acc) to avoid per-expert API churn.
    const LtPlan& get_plan(const LtShapeKey& key) {
        auto it = cache_.find(key);
        if (it != cache_.end()) return it->second;
        constexpr int kCompute32F = 68;
        constexpr int kCompute16F = 64;
        constexpr int kOpN = 0;
        constexpr int kOpT = 1;
        constexpr int kAttrTransA = 3;
        constexpr int kAttrTransB = 4;
        constexpr int kPrefMaxWs = 1;

        const bool fp16_acc = (key.fp16_acc != 0);
        const cudaDataType_t c_type = fp16_acc ? CUDA_R_16F : CUDA_R_32F;
        const cudaDataType_t scale_type = fp16_acc ? CUDA_R_16F : CUDA_R_32F;
        const int comp = fp16_acc ? kCompute16F : kCompute32F;

        LtPlan p{};
        check_lt(desc_create_(&p.desc, comp, scale_type), "desc_create");
        int op_a = kOpT;
        int op_b = kOpN;
        check_lt(desc_set_(p.desc, kAttrTransA, &op_a, sizeof(op_a)), "desc_set transA");
        check_lt(desc_set_(p.desc, kAttrTransB, &op_b, sizeof(op_b)), "desc_set transB");
        check_lt(layout_create_(&p.la, CUDA_R_16F, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.n), key.k),
                 "layout A");
        check_lt(layout_create_(&p.lb, CUDA_R_16F, static_cast<uint64_t>(key.k), static_cast<uint64_t>(key.m), key.k),
                 "layout B");
        check_lt(layout_create_(&p.lc, c_type, static_cast<uint64_t>(key.n), static_cast<uint64_t>(key.m), key.n),
                 "layout C");

        void* pref = nullptr;
        check_lt(pref_create_(&pref), "pref_create");
        const size_t max_ws = key.sliced ? (ws_.bytes() / kLtWsSlices) : ws_.bytes();
        check_lt(pref_set_(pref, kPrefMaxWs, &max_ws, sizeof(max_ws)), "pref_set ws");
        LtHeuristic heur{};
        int found = 0;
        const int st_h = get_heur_(handle_, p.desc, p.la, p.lb, p.lc, p.lc, pref, 1, &heur, &found);
        pref_destroy_(pref);
        if (st_h != 0 || found == 0) {
            layout_destroy_(p.lc);
            layout_destroy_(p.lb);
            layout_destroy_(p.la);
            desc_destroy_(p.desc);
            throw std::runtime_error("CUDA cuBLASLt: no heuristic algorithm found");
        }
        p.algo = heur.algo;
        return cache_.emplace(key, p).first->second;
    }
    static void check_lt(int rc, const char* what) {
        if (rc != 0)
            throw std::runtime_error(std::string("CUDA cuBLASLt error in ") + what + ": " + std::to_string(rc));
    }

    void load_syms() {
        create_ = reinterpret_cast<decltype(create_)>(dlsym(lib_, "cublasLtCreate"));
        destroy_ = reinterpret_cast<decltype(destroy_)>(dlsym(lib_, "cublasLtDestroy"));
        desc_create_ = reinterpret_cast<decltype(desc_create_)>(dlsym(lib_, "cublasLtMatmulDescCreate"));
        desc_destroy_ = reinterpret_cast<decltype(desc_destroy_)>(dlsym(lib_, "cublasLtMatmulDescDestroy"));
        desc_set_ = reinterpret_cast<decltype(desc_set_)>(dlsym(lib_, "cublasLtMatmulDescSetAttribute"));
        layout_create_ = reinterpret_cast<decltype(layout_create_)>(dlsym(lib_, "cublasLtMatrixLayoutCreate"));
        layout_destroy_ = reinterpret_cast<decltype(layout_destroy_)>(dlsym(lib_, "cublasLtMatrixLayoutDestroy"));
        pref_create_ = reinterpret_cast<decltype(pref_create_)>(dlsym(lib_, "cublasLtMatmulPreferenceCreate"));
        pref_destroy_ = reinterpret_cast<decltype(pref_destroy_)>(dlsym(lib_, "cublasLtMatmulPreferenceDestroy"));
        pref_set_ = reinterpret_cast<decltype(pref_set_)>(dlsym(lib_, "cublasLtMatmulPreferenceSetAttribute"));
        get_heur_ = reinterpret_cast<decltype(get_heur_)>(dlsym(lib_, "cublasLtMatmulAlgoGetHeuristic"));
        matmul_ = reinterpret_cast<decltype(matmul_)>(dlsym(lib_, "cublasLtMatmul"));
    }

    void* lib_ = nullptr;
    void* handle_ = nullptr;
    DevBuf ws_;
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
    int (*matmul_)(void*, void*, const void*, const void*, void*, const void*, void*, const void*, const void*, void*,
                   void*, void*, const LtAlgo*, void*, size_t, cudaStream_t) = nullptr;
};

}  // namespace tona::cuda
