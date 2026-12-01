// The experts of one decode visit through the int8 matvec with the expert chosen on the device: one launch for all
// picked experts of a tensor instead of one launch per expert after a read-back of the router's picks, so a visit
// needs no host synchronization and a graph can capture it.
#include <algorithm>
#include <format>
#include <stdexcept>

#include "gpu/inkling/kernels.h"
#include "gpu/matvec_dev.h"

namespace tona::gpu::inkling {

namespace {

// Block (row group, slot): the rows of expert idx[slot], as k_matvec_q8 does for a plain matrix
template <uint32_t T>
__global__ void __launch_bounds__(WAVE* ROWS_PER_BLOCK) k_expert_mv(ExpertMv a, int64_t row_bytes, int L) {
    if constexpr (T == 16) load_iq2xxs_lds();  // before the barrier in TABS_DECL
    TABS_DECL;
    const int slot = blockIdx.y;
    const uint8_t* w = a.base + (size_t)a.idx[slot] * a.expert_bytes;
    const int8_t* xq = a.xq + slot * a.x_stride;
    const Q8Meta* meta = a.meta + slot * a.x_stride / 32;
    const int lane = threadIdx.x % WAVE, per_wave = WAVE / L;
    const int64_t r = ((int64_t)blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WAVE) * per_wave + lane / L;
    if (r >= a.rows) return;  // whole row groups drop out together, the sum stays within the group
    float s[1];
    row_q8<T, 1>(Q8RowArgs{row_at<T>(w, r, row_bytes), xq, meta, (int)a.in, lane % L, L, 1, 0, 1u}, tabs, s);
    if (lane % L == 0) a.y[slot * a.y_stride + r] = s[0];
}

// The same with the f32 input of the plain matvec (a.xf; x_stride in floats): a wave per row, no activation rounding to
// int8. The reference for the rule-3 check of the int8 path (TONA_INKLING_Q8=0)
template <uint32_t T>
__global__ void __launch_bounds__(WAVE* ROWS_PER_BLOCK) k_expert_mv_f(ExpertMv a, int64_t row_bytes) {
    STAGE_DECL;
    const int slot = blockIdx.y;
    const uint8_t* w = a.base + (size_t)a.idx[slot] * a.expert_bytes;
    const int64_t r = (int64_t)blockIdx.x * ROWS_PER_BLOCK + threadIdx.x / WAVE;
    if (r >= a.rows) return;
    const float s =
        row_dot<T>(row_at<T>(w, r, row_bytes), a.xf + slot * a.x_stride, (int)a.in, threadIdx.x % WAVE, stage);
    if (threadIdx.x % WAVE == 0) a.y[slot * a.y_stride + r] = s;
}

template <uint32_t T>
void launch(const ExpertMv& a, hipStream_t st) {
    if (a.xf) {
        const dim3 grid((unsigned)((a.rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK), (unsigned)a.n_slots);
        hipLaunchKernelGGL(k_expert_mv_f<T>, grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in));
        return;
    }
    const int L = lanes_per_row(a.in);
    const int64_t per_block = (int64_t)ROWS_PER_BLOCK * (WAVE / L);
    const dim3 grid((unsigned)((a.rows + per_block - 1) / per_block), (unsigned)a.n_slots);
    hipLaunchKernelGGL(k_expert_mv<T>, grid, dim3(WAVE * ROWS_PER_BLOCK), 0, st, a, row_bytes_of(T, a.in), L);
}

}  // namespace

void expert_mv(const ExpertMv& a, hipStream_t st) {
    upload_tables();
    if (a.in % 32 != 0) throw std::runtime_error(std::format("inkling::expert_mv: row length {}", a.in));
    switch (a.type) {
        case 8:
            return launch<8>(a, st);
        case 12:
            return launch<12>(a, st);
        case 13:
            return launch<13>(a, st);
        case 14:
            return launch<14>(a, st);
        case 16:
            return launch<16>(a, st);
        case 17:
            return launch<17>(a, st);
        case 18:
            return launch<18>(a, st);
        case 19:
            return launch<19>(a, st);
        case 20:
            return launch<20>(a, st);
        case 21:
            return launch<21>(a, st);
        case 22:
            return launch<22>(a, st);
        case 23:
            return launch<23>(a, st);
        case 42:
            return launch<42>(a, st);
        default:
            break;
    }
    throw std::runtime_error(std::format("inkling::expert_mv: ggml type {} not supported", a.type));
}

}  // namespace tona::gpu::inkling
