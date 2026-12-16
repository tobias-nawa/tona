// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Pure host predicates describing which GGUF tensor types and input lengths each HIP matvec/Q8 path implements.
// Kept free of HIP headers so CPU unit tests verify exact dispatch alignment without a ROCm toolchain.
#pragma once

#include <cstdint>

namespace tona::gpu {

// Input length requirement for gpu::quantize_q8, gpu::matvec, gpu::matvec_q8, and inkling::matvec_q8_batch
// (each Q8 block quantizes 32 elements per wave).
inline constexpr bool quantize_q8_len_supported(int64_t n) { return n >= 32 && (n % 32) == 0; }

// Types handled by the megakernel Q8 matvec loops (matvec_q8_supported), including ExtraQuants {16, 17, 19, 29, 40}.
inline constexpr bool matvec_q8_mega_supported(uint32_t type) {
    constexpr uint32_t kTypes[] = {8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 40, 42, 1019};
    for (uint32_t t : kTypes)
        if (t == type) return true;
    return false;
}

// Exact switch cases implemented by standalone gpu::matvec_q8 (matvec.hip).
// Excludes megakernel-only ExtraQuants {16, 17, 19, 29, 40}.
inline constexpr bool matvec_q8_direct_supported(uint32_t type) {
    constexpr uint32_t kTypes[] = {8, 12, 13, 14, 18, 20, 21, 22, 23, 42, 1019};
    for (uint32_t t : kTypes)
        if (t == type) return true;
    return false;
}

// Exact switch cases implemented by inkling::matvec_q8_batch and expert_mv (expert_mv.hip dispatch_q8_type).
// Includes IQ2_XXS (16), IQ2_XS (17), IQ1_S (19); excludes IQ1_M (29), NVFP4 (40), and TONA_Q6_K_T (1019).
inline constexpr bool matvec_q8_batch_supported(uint32_t type) {
    constexpr uint32_t kTypes[] = {8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 42};
    for (uint32_t t : kTypes)
        if (t == type) return true;
    return false;
}

// Exact switch cases implemented by standalone float gpu::matvec (matvec.hip launch_float) and megakernel
// dispatch_float (matvec_phase.h).
inline constexpr bool matvec_float_supported(uint32_t type) {
    constexpr uint32_t kTypes[] = {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42};
    for (uint32_t t : kTypes)
        if (t == type) return true;
    return false;
}

// Whether a megakernel matvec task of `type` has an active loop on the chosen path (`q8` = int8 x enabled and bound).
// Types outside dispatch_float ({16, 17, 19, 29, 40, 1019} and any unknown type) require q8 to avoid silent no-ops.
inline constexpr bool mega_matvec_path_supported(uint32_t type, bool q8) {
    return q8 ? matvec_q8_mega_supported(type) : matvec_float_supported(type);
}

}  // namespace tona::gpu
