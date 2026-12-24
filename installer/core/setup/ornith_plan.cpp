// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/setup/ornith_plan.h"

#include <algorithm>

#include "backends/cuda/ornith_cache.h"
#include "core/memory/start_terms.h"
#include "core/pcie_rate.h"
#include "core/setup/kv_plan.h"
#include "core/setup/ornith_geometry.h"
#include "models/inkling/vram_constants.h"

namespace tona::install {

namespace {
constexpr double GB = 1e9;
}

bool ornith_rule_applies(const std::string& backend, const std::string& model) {
    return backend == "cuda" && model == "ornith-1.5-35b-a3b";
}

int64_t ornith_rule_ctx(const Settings& s, int agents, int64_t asked, const tona::qwen35moe::MissCurve& curve) {
    if (!ornith_rule_applies(s.backend, s.model) || !s.ctx_auto) return asked;
    const tona::WeightPlan wp = ornith_weights();
    const tona::Qwen35Hparams hp = ornith_hparams();
    const tona::cuda::SeqLayout sl = tona::cuda::compute_seq_layout(hp, tona::cuda::kKvInt8Default);
    tona::cuda::OrnithCacheInput in;
    in.weights = &wp, in.hp = &hp, in.layout = &sl;
    const auto reserve = static_cast<size_t>(engine_reserve_gb(s) * GB);
    // the card as the engine has it: the setup's limit less the driver's context, then the engine's own reserve
    const auto card = static_cast<size_t>(std::max(0.0, s.vram_gb * GB - tona::backend::kCudaContextBytes));
    in.limits.max_ctx = asked, in.limits.seqs = agents;
    in.limits.free_vram = card, in.limits.reserve_vram = reserve;
    in.limits.free_ram_bytes = in.limits.total_ram_bytes = static_cast<size_t>(s.ram_gb * GB);
    // the card's own link is measured by the engine at its start; the setup takes the link the card reports (the
    // reference link when it does not) times the share of it that a kernel reads at
    const double link = s.host_link_gbs > 0
                            ? s.host_link_gbs * GB
                            : pcie_bytes_per_s(inkling::kCudaReferenceLinkGen, inkling::kCudaReferenceLinkWidth);
    const double device = (s.gpu_gbs > 0 ? s.gpu_gbs : inkling::kCudaReferenceDeviceGbs) * GB;
    in.step = tona::cuda::ornith_step_shape(wp, hp, sl.kv_row(), device, link * inkling::kCudaMappedReadLinkShare);
    in.curve = curve;
    return tona::cuda::ornith_choose(in).ctx;
}

}  // namespace tona::install
