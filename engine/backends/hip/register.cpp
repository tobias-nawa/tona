// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "backends/hip/register.h"

#include <memory>
#include <string>

#include "backends/hip/platform/device_probe.h"
#include "backends/hip/reader_register.h"
#include "backends/hip/runtime/inkling/backend.h"
#include "backends/hip/runtime/mega.h"
#include "backends/hip/vision/encoder_hip.h"
#include "core/registry.h"
#include "media/image/image_encoder.h"
#include "models/granite_docling/granite_docling.h"
#include "models/ministral3/ministral3.h"

namespace tona::gpu {

namespace granite_docling {
std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, int64_t max_ctx);
}

namespace ministral3 {
std::unique_ptr<backend::Backend> create(const Mistral3Model& m, int64_t max_ctx);
}

namespace {

// Same constructor call and options as before the registry. Mega takes the model through ModelBase; the
// architecture's own program and kernels are chosen inside (runtime/arch_registry.h).
std::unique_ptr<backend::Backend> make(const ModelBase& m, const backend::CreateOptions& o) {
    // Inkling, Ministral 3, and Granite Docling V2 have their own forward passes, not the megakernel
    if (m.arch() == ArchId::Inkling2Loop)
        return std::make_unique<inkling::Backend>(model_as<Inkling2LoopModel>(m), o.max_ctx, o.drafter);
    if (m.arch() == ArchId::Mistral3) return ministral3::create(model_as<Mistral3Model>(m), o.max_ctx);
    if (m.arch() == ArchId::GraniteDocling) return granite_docling::create(model_as<GraniteDoclingModel>(m), o.max_ctx);
    return std::make_unique<Mega>(
        m, MegaOptions{-1, o.max_ctx, 0, true, o.feat_layers, o.drafter, o.mtp, true, o.profile_path,
                       o.vision_vram_bytes, o.vision_lend_bytes, o.reader_lend_bytes});
}

// ggml types with a kernel in the megakernel for the Coder: the cases of dispatch_float in
// kernels/matvec/matvec_phase.h (the int8 and wide paths serve subsets of it) and the host-repacked Q6_K tile layout
// (1019, gguf/quant_tile.cpp). A type outside this list is a task that no kernel case would run, so the registry
// refuses the file at load. Keep it equal to dispatch_float when a case is added there.
backend::registry::QuantSet coder_types() { return {0, 1, 8, 12, 13, 14, 18, 20, 21, 22, 23, 30, 42, 1019}; }

// Ornith (qwen35moe) as its Q4_K_M file has it: F32 norms, Q4_K and Q6_K weights
backend::registry::QuantSet ornith_types() { return {0, 12, 14}; }

// Bolt (nemotron_h_moe): F32 norms and small tensors, Q8_0 (embedding, LM head, attention, latent projections), IQ2_XXS
// (experts) and NVFP4 (Mamba-2 projections); the kernel of Bolt carries the loops of the last two (ExtraQuants)
backend::registry::QuantSet bolt_types() { return {0, 8, 16, 40}; }

// Inkling-2-Mini (inkling2_loop) in the IQ3_S file: F32 and BF16 small tensors, the K quants, Q8_0, IQ4_XS, IQ4_NL,
// Q2_0 and the IQ expert types; the matvec and gemm_q of runtime/inkling run them
backend::registry::QuantSet inkling_types() { return {0, 1, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 30, 42}; }

// Kolibri 1.1 (kolibri1): Q4_K_M uses F32, Q4_K, Q6_K; IQ2_XS-GSQ-RCO adds Q5_K, Q8_0 and the IQ1/IQ2/IQ3 expert types
backend::registry::QuantSet kolibri_types() { return {0, 8, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29}; }

// Ministral 3 14B (mistral3): Q4_K_M uses F32, Q4_K, Q6_K; Q5_K, Q8_0, F16, BF16 also supported by matvec and gemm_q
backend::registry::QuantSet ministral3_types() { return {0, 1, 8, 12, 13, 14, 30}; }

// Granite Docling V2 (granite_docling, 500M and 2B): F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16
backend::registry::QuantSet granite_docling_types() { return {0, 1, 8, 12, 13, 14, 30}; }

}  // namespace

void register_backend() {
    namespace reg = backend::registry;
    reg::add({"hip",
              hip_device_present,
              {{ArchId::Qwen4Exp, coder_types(), reg::Tier::One},
               {ArchId::Qwen35Moe, ornith_types(), reg::Tier::One},
               {ArchId::NemotronHMoe, bolt_types(), reg::Tier::One},
               {ArchId::Inkling2Loop, inkling_types(), reg::Tier::One},
               {ArchId::Kolibri1, kolibri_types(), reg::Tier::One},
               {ArchId::Mistral3, ministral3_types(), reg::Tier::One},
               {ArchId::GraniteDocling, granite_docling_types(), reg::Tier::One}},
              make,
              /*auto_pick=*/true,
              {"hip-gfx1200"}});
    add_mineru_reader();
    reg::add_vision({"hip",
                     hip_device_present,
                     [](const vision::Mmproj& tower, bool resident) {
                         return std::make_shared<vision::HipEncoder>(
                             tower, resident ? vision::TowerPlacement::Resident : vision::TowerPlacement::Streamed);
                     },
                     /*auto_pick=*/true,
                     {"hip-gfx1200"}});
}

}  // namespace tona::gpu
