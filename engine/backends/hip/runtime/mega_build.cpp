// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Mega::build(): the op programs and everything they point to.
#include "backends/hip/runtime/mega_build.h"

#include "backends/hip/kernels/mega_ops.h"
#include "backends/hip/runtime/arch_registry.h"
#include "backends/hip/runtime/mega_dump.h"
#include "backends/hip/runtime/mega_util.h"
#include "base/env.h"

namespace tona::gpu {

void Mega::build() {
    if (const char* f = env::text("TONA_MEGA_DUMP_PROGRAM")) dump_ = std::make_unique<ProgramDump>(*this, f);
    ProgramBuilder pb(*this);
    const std::unique_ptr<ArchProgram> arch = make_arch_program(pb);
    pb.run(*arch);
}

std::unique_ptr<ArchProgram> make_arch_program(ProgramBuilder& pb) { return arch_entry(pb.base().arch()).program(pb); }

const KernelSet& kernels_of(const ModelBase& m) { return arch_entry(m.arch()).kernels(m); }

void check_arch_shapes(const ModelBase& m, const backend::ExpertLayout& experts) {
    arch_entry(m.arch()).check_shapes(m, experts);
}

void ProgramBuilder::run(ArchProgram& arch) {
    prefill_ = arch.has_prefill();
    arch.alloc_buffers();
    alloc_io();
    init_cache_layout();
    setup_host_io();
    g_.init_kv_dynamic();
    arch.build_target();
    if (g_.gpu_hit_bypass_) {
        bool used = false;
        for (const MegaOp& op : g_.ops_)
            if (op.kind == OP_HOST_WAIT && op.p[4]) used = true;
        if (!used) g_.gpu_hit_bypass_ = false;
    }
    if (g_.mtp_on_) arch.build_mtp();
    setup_diagnostics();
    if (g_.drafter_) arch.build_drafter();
    alloc_slots(arch.max_agents());
    upload_programs();
}

void ProgramBuilder::select_program(const Target& t, bool wide_mark) {
    tg_ = t;
    wide_mark_ = wide_mark;
}

}  // namespace tona::gpu
