// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Internal state of IkForward (ik_forward.cu, ik_visit.cu): weights on the device, the state of every visit slot, the
// block list of the depth attention and the scratch vectors of one token.
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <climits>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "backends/cuda/device.h"
#include "backends/cuda/kernels/inkling/ik_mix.h"
#include "backends/cuda/kernels/matvec.h"
#include "backends/cuda/models/inkling2/ik_expert_order.h"
#include "backends/cuda/models/inkling2/ik_forward.h"
#include "backends/cuda/models/inkling2/ik_host_probe.h"
#include "backends/cuda/models/inkling2/ik_host_ring.h"
#include "backends/cuda/models/inkling2/ik_prof.h"
#include "core/backend.h"
#include "core/memory/state_block.h"
#include "models/inkling/host_ring_split.h"
#include "models/ref/ref_ops.h"

namespace tona::cuda {

struct IkConvArgs;

// An int8 copy of a vector the matvecs read (per 32 values with a scale)
struct IkQuantX {
    DevBuf xq, meta, xh;     // xh: the F16 copy the GEMMs of the wide passes read
    bool ensure(size_t n) {  // room for n values; returns true when an existing buffer reallocated
        if (xq.bytes() >= n) return false;
        const bool had = xq.bytes() > 0;
        xq.alloc(n);
        meta.alloc(n / 32 * sizeof(kern::Q8Meta));
        return had;
    }
    bool ensure_half(size_t n) {
        if (xh.bytes() >= n * 2) return false;
        const bool had = xh.bytes() > 0;
        xh.alloc(n * 2);
        return had;
    }
};

// The state of one visit: convolution histories of K, V, the attention output and the MoE output, and the KV cache
struct IkSlot {
    DevBuf hist_k, hist_v, hist_o, hist_f, kc,
        vc;                                     // global visit with the int8 cache: kc and vc stay empty, kv8 is used
    DevBuf kv8;                                 // [max_ctx][kv8::row_bytes] (models/kv_int8.h)
    DevBuf trail_k, trail_v, trail_o, trail_f;  // [taps - 1 + 8][channels] for zero-replay partial commit
    bool local = false;
};

constexpr int kSideK = 0, kSideV = 1, kSideG = 2;
constexpr int kMaxPass = kIkMaxPass;  // the buffers are sized for it by warm_up()

// RAII guard for CUDA graph capture: ends capture, restores profiler, and destroys intermediate cudaGraph_t on exit.
struct IkCapGuard {
    cudaStream_t s;
    IkProf& p;
    bool& cap;
    cudaGraph_t g = nullptr;
    bool active = false;
    ~IkCapGuard() {
        if (active) {
            cap = false;
            p.suspend(false);
            cudaStreamEndCapture(s, &g);
        }
        if (g) cudaGraphDestroy(g);
    }
};

// Split expert tensor: the first vram_experts of the pick order in VRAM, the remainder in zero-copy mapped host RAM,
// indexed by expert via ptrs[E].
struct IkOffloadExp {
    DevBuf vram;
    PinnedBuf host;
    DevBuf ptrs;
    inkling::ExpertSplit split;  // which experts are in VRAM and where, and the experts of the host block in its order
};

// Persistent Ada/Blackwell (sm_89+) FP8 E4M3 copy of a looped dense layer matrix (quantized once, reused across loops).
struct IkFp8Mat {
    DevBuf w8, sw;
};

struct IkForward::Impl {
    Impl(const Inkling2LoopModel& model, int64_t max_ctx, int max_pass, int vram_experts = -1,
         std::vector<int> vram_experts_by_layer = {}, IkForwardFlags flags = {});
    ~Impl();
    void reset();
    void invalidate_graphs();
    void recover();

    // Weights
    const DevBuf& raw(const TensorInfo& t);  // the bytes of a tensor, uploaded once
    void exp_host_range(const TensorInfo& t, const uint8_t*& lo, const uint8_t*& hi) const;  // the mapped block
    const uint8_t* const* exp_ptrs(uint32_t layer, const TensorInfo& t);  // null when layer's experts all fit in VRAM
    int vram_experts_for(uint32_t layer) const;
    bool all_experts_resident() const;
    const float* w32(const TensorInfo& t);          // a small tensor as F32, uploaded once
    const __nv_bfloat16* w16(const TensorInfo& t);  // exact BF16 when lossless (half the bytes), else null
    const IkFp8Mat* fp8_mat(const TensorInfo& t);   // persistent E4M3 weight cache on sm_89+ (wide prefill)
    int stream_slot(cudaStream_t s) const {
        return s == side_streams[0].get() ? 1 : s == side_streams[1].get() ? 2 : s == side_streams[2].get() ? 3 : 0;
    }
    // Scratch vector of n floats under a name, allocated on first use
    float* sc(const char* name, size_t n);

    // Building blocks on the device
    void quantize(IkQuantX& q, const float* x, int k, int n_vecs);  // int8 (narrow passes) or F16 (wide)
    void quantize_q8(IkQuantX& q, const float* x, int k, int n_vecs);
    void to_half(IkQuantX& q, const float* x, size_t n);
    void bind_quant(IkQuantX& q, int n_vecs, int8_t*& xq, kern::Q8Meta*& meta, __half*& xh);
    void attach_mix_quant(IkMixArgs& a, IkQuantX& q);
    // y = w x for vector `vec` of the inputs quantized in q (x is the same vector in floats)
    void mv(const TensorInfo& w, IkQuantX& q, int vec, const float* x, float* y);
    // norms: when set, one weight tensor (or null) per query for an RMS norm fused into the mix
    IkMixArgs mix_args(const std::vector<const float*>& oldest_first, const float* last, const float* queries, int nq,
                       float* out, const TensorInfo* const* norms = nullptr);
    void flush_msg_mix();
    IkMixArgs msg_mix;  // the mix of the loop message, held back to share a launch with the attention mix
    bool has_msg_mix = false;
    void mix(const std::vector<const float*>& oldest_first, const float* last, const float* queries, int nq, float* out,
             const TensorInfo* const* norms = nullptr);
    IkCtlArgs ctl_args(const Inkling2Loop& L, int c, float* x, const float* message, int slot);
    void control(const Inkling2Loop& L, int c, float* x, const float* message);
    void rms(float* x, const TensorInfo* weight, int n_vec = 1, IkQuantX* qx = nullptr);  // in place, n_vec vectors
    IkConvArgs conv_args(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn, int channels);
    void run_conv(const IkConvArgs& a);
    void conv(DevBuf& hist, const float* x, const float* w, float* out, const float* dyn, int channels);
    void note(const char* name, uint32_t slot, const float* dev, size_t n);
    void copy(float* dst, const float* src, size_t n);

    std::vector<float> step(int32_t token, ref::Trace* tr);
    void run(const int32_t* tokens, int n, int n_log, float* out, ref::Trace* tr, bool force_wide = false);
    void warm_up();
    void warm_graphs();
    struct TokSpan {
        int first, n;  // tokens of the pass
    };
    void mv_chunk(const TensorInfo& w, IkQuantX& q, int vec, const float* x, float* y, TokSpan span);
    void gemm_dense(const TensorInfo& w, IkQuantX& q, int vec, float* y);
    void group_experts(const int* ids, int n_pairs);
    void launch_experts(uint32_t type, const kern::MatvecArgs& a, const __half* xh);
    void launch_pass(CudaGraphExec* exec);
    void fetch_logits(int n_log, float* out);
    void upload_inputs(const int32_t* tokens, int n);
    void upload_image_rows(const int32_t* tokens, int n);
    void run_inputs_and_pass(const int32_t* tokens, int n, int n_log);
    // State (ik_state.cu)
    std::vector<DevBuf*> state_bufs();  // histories of every slot, then the rings of the local ones, in slot order
    std::vector<DevBuf*> hist_bufs();
    std::vector<IkSlot*> global_slots();
    void
    carve_kv();  // the global caches of all visits from one block of kv_rows positions each (kv_state names its parts)
    // The experts that stay in host memory, through a device ring in the wide passes (ik_host_ring.cu)
    size_t host_expert_bytes(uint32_t layer) const;
    void ring_begin_pass();
    void ring_plan();
    double ring_link_rate();
    double ring_direct_rate();
    void ring_queue_copy(size_t unit);
    void ring_before_visit(size_t vi);
    void ring_end_pass();
    void launch_experts_ringed(uint32_t type, kern::MatvecArgs a, const __half* xh, const TensorInfo& t, bool down);
    bool ring_covers(const TensorInfo& t, bool down) const;
    const uint8_t* const* ring_table(const TensorInfo& t, const IkRingUnit& u, int slot);
    const uint8_t* const* ring_resident_table(const TensorInfo& t, const IkRingUnit& u);
    const uint8_t* const* ring_store_table(const std::tuple<const void*, int, int>& key,
                                           const std::vector<const uint8_t*>& tab);
    IkHostRing ring;
    void forward_body();  // the visits and the head up to the logits on the device
    void capture_graph(CudaGraphExec& exec);
    CudaGraphExec* graph_for(int n, int n_log);

    // One visit
    void run_visit(const Inkling2Visit& v);
    void begin_visit(const Inkling2Visit& v);
    void attention_mix(const Inkling2Visit& v, float* in[3]);
    void attention_inputs(const Inkling2Visit& v, float* in[3]);
    void attention(const Inkling2Visit& v, float* in[3], float* out);
    void attention_core(const Inkling2Visit& v, float* in[3]);
    void prepare_down_act(const float* gu, uint32_t down_type, kern::MatvecArgs& b, const __half*& xh_out);
    void moe(uint32_t layer, const Inkling2Layer& L, float* y, float* out);
    void head(int n_logits);
    int tap_slot(int64_t visit_idx) const;
    void capture_tap(int64_t visit_idx, const float* src);
    void capture_final_tap();
    std::vector<const float*> block_ptrs() const;

    const Inkling2LoopModel& m;
    const Inkling2Hparams& h;
    std::vector<Inkling2Visit> sched;
    int64_t max_ctx;
    // The rows [row0, row0 + region_rows) of the global caches that the conversation that runs owns
    // (IkForward::set_region)
    int64_t row0 = 0, region_rows = 0;
    // Values to skip in an F16 cache for the rows before the region (a ring is state, not rows)
    size_t f16_shift(bool local) const { return local ? 0 : (size_t)row0 * (size_t)h.n_head_kv * h.head_dim; }
    int64_t kv_rows = 0;  // positions the global caches hold now (fewer than max_ctx until IkForward::resize_kv)
    int64_t pos = 0;
    int nt = 1, n_logits = 1, tok_off = 0;  // tokens of the pass in flight, logits wanted, offset into the block states
    ref::Trace* trace = nullptr;
    int ring_len = 0;
    std::unordered_map<const TensorInfo*, DevBuf> raw_, f32_, bf16_;
    std::unordered_map<const TensorInfo*, IkFp8Mat> fp8_w_;
    std::unordered_map<const TensorInfo*, IkOffloadExp> off_exp_;
    DevBuf fp8_x8_, fp8_sx_;
    size_t fp8_max_k_ = 0;
    bool use_fp8_dense = false;
    int vram_experts = -1;
    std::vector<int> vram_experts_by_layer;
    size_t host_exp_bytes = 0;
    backend::PickOrder
        expert_order;  // which experts of a layer stay in VRAM: the most picked first (index order: none)
    std::unordered_map<std::string, DevBuf> scratch_;
    std::vector<IkSlot> slots;
    DevBuf kv_block;  // the global caches of all visits, one section each; what the page reader may borrow
    tona::backend::StateBlock kv_state{0};
    std::vector<DevBuf> blocks, bank;  // the residual block states and the bank of the loop messages
    int n_blocks = 0, n_bank = 0, prelude_blocks = 0;
    // One main stream plus three side streams for K/V/gate; once the first token has allocated every buffer, a token
    // is one replayed graph (the position is read from the device, TONA_IK_GRAPH_OFF=1 turns it off).
    CudaStream main_stream;
    std::array<CudaStream, 3> side_streams;
    CudaEvent ev_fork;
    std::array<CudaEvent, 3> ev_join;
    cudaStream_t st = nullptr;  // active non-owning stream (main_stream or a side stream during fork/join)
    void fork();                // the side streams start after the work queued on st so far
    void join(int k);           // st waits for the work queued on side stream k
    std::map<int64_t, CudaGraphExec> graph_narrow;  // narrow passes (n <= 8), keyed by row0, n * 16 + n_log
    std::map<int64_t, CudaGraphExec> graph_wide;    // a chunk of a size on the list (0 logits), by row0 and tokens
    int max_pass;                                   // the widest pass: sizes buffers and the ring of the local layers
    int wddm_flush_stride = 0;                      // >0 under WDDM watchdog: flush stream every N visits on wide pass
    int ring_parts_planned = 1;                     // parts per layer the plan reserved the ring for (lower limit)
    bool use_graph = true, warmed = false, capturing = false;
    std::vector<int64_t> graph_starts;  // the region starts that hold narrow graphs (at most two: two conversations)
    bool graph_start_ok();
    bool sealed = false;  // after the load: a pass shape without a graph runs eagerly, none is captured (no allocation)
    uint64_t sealed_allocs = 0;  // dev_alloc_count() at the seal
    bool kv_int8 = false;        // the caches of the global visits are quantized rows (models/inkling/kv_format.h)
    tona::kv8::StateFormat kv_fmt = tona::kv8::StateFormat::F16;  // which rows: int8, int4 (K4V4)
    bool wide_pass = false;  // the pass in flight has more than 8 tokens: GEMMs on F16 activations
    DevBuf pos_dev, saved, hist_mark;
    PinnedBuf host_rows, host_taus, host_pos, host_logits;
    DevBuf row_part_buf;  // 4 regions of kIkRowPartFloats floats (ik_forward.cu)
    float* row_part(cudaStream_t s);
    DevBuf gpairs, gtasks, gcount;  // the GEMM work lists (ik_prefill.cu)
    std::vector<int64_t> feat_taps;
    int feat_rows = 0;  // rows of the last narrow pass in feat_buf
    DevBuf feat_buf;    // [max_pass][feat_taps.size()][d] floats on device
    bool can_tail_only(const Inkling2Visit& v) const {
        return v.index == h.n_visits() - 1 && !trace && n_logits == 0 && feat_taps.empty() && nt > (int)h.conv;
    }
    IkProf prof;
    IkHostProbe probe;         // TONA_IK_HOSTPROBE=1
    IkProfWindow prof_window;  // TONA_IK_PROFWINDOW=<pos>:<passes>
    const backend::ImageRows* image_rows = nullptr;
    bool skip_tok_norm = false;
    IkQuantX qx_in, qx_o, qx_y, qx_act, qx_head, qx_head_wide;
};

}  // namespace tona::cuda
