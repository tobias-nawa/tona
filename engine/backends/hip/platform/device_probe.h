// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Whether this machine has a GPU the HIP backend can run on, without starting the HIP runtime: the kernel driver's
// device node and topology in sysfs (the same source as gpu/cu_mask.h), compared with the targets this build has code
// for. Plain C++ so the check is unit-tested on any machine.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tona::gpu {

// "gfx1200" from the gfx_target_version of a KFD node's properties (major * 10000 + minor * 100 + stepping, minor and
// stepping in hex in the name); "" for a node without a GPU
std::string kfd_gfx_target(std::string_view properties);

// Backend info name from hipDeviceProp_t::gcnArchName: strips optional feature tags (e.g. ":xnack-", ":sramecc+")
// and prefixes "hip-" ("gfx1200:xnack-" -> "hip-gfx1200", "" -> "hip").
std::string format_hip_arch_name(std::string_view gcn_arch_name);

// Continuous multiProcessorCount-scaled decode split counts. On RDNA (gfx11/gfx12), HIP reports WGPs (1 WGP = 2 CUs,
// so RX 9060 XT has mp_count = 16 for 32 CUs): preserves RX 9060 XT splits identically (32 for Ministral 3, 16 for
// Inkling) while scaling smoothly on larger/smaller GPUs.
inline int hip_ministral3_attn_splits(int mp_count) { return std::clamp((mp_count > 0 ? mp_count : 16) * 2, 16, 128); }
inline int hip_inkling_attn_splits(int mp_count) { return std::clamp(mp_count > 0 ? mp_count : 16, 8, 64); }

// Largest prefill chunk in {2048, 1024, 512, 256} whose scratch fits inside spare_vram with 256 MiB headroom.
inline int hip_ministral3_prefill_chunk(int64_t spare_vram, size_t per_tok_bytes, size_t w8_bytes) {
    constexpr int64_t kHeadroom = 256LL << 20;
    for (int c : {2048, 1024, 512, 256}) {
        const int64_t need = (int64_t)((size_t)c * per_tok_bytes + w8_bytes) + kHeadroom;
        if (spare_vram >= need) return c;
    }
    return 256;
}

// True if a node below `nodes` (/sys/class/kfd/kfd/topology/nodes) is one of `targets`; otherwise false and `why` names
// the GPUs found
bool has_gfx_target(const std::string& nodes, const std::vector<std::string>& targets, std::string& why);

// /dev/kfd opens for reading and writing and a GPU of the build's targets (TONA_HIP_TARGETS, comma-separated) is in the
// topology
bool hip_device_present(std::string& why);

}  // namespace tona::gpu
