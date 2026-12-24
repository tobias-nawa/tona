// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the server tells a backend when it creates it: the backend-neutral part of the reference's MegaOptions. A
// backend maps it to its own options; fields it cannot serve (e.g. no DFlash drafter) make its constructor throw.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace tona {
class Gguf;
struct MtpHead;
}  // namespace tona

namespace tona::backend {

struct CreateOptions {
    int64_t max_ctx = 0;               // length of the KV cache
    std::vector<int64_t> feat_layers;  // inputs of these layers are kept per token, for the DFlash drafter
    const Gguf* drafter = nullptr;     // DFlash drafter, or null
    const MtpHead* mtp = nullptr;      // MTP head, or null
    std::string profile_path;          // optional expert profile path; falls back to TONA_EXPERT_PROFILE when empty
    int64_t vision_vram_bytes = 0;     // VRAM the image encoder of the server holds beside the model (0: no tower)
    int64_t vision_lend_bytes = 0;     // of it, what a backend may lend per image from memory it owns (lend_scratch)
};

}  // namespace tona::backend
