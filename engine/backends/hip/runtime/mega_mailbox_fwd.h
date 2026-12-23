// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The name of the mailbox type and the expert limit it is sized for, without the struct (gpu/mega_types.h), so that
// headers that only pass a pointer need nothing else.
#pragma once

#include "models/arch.h"

namespace tona::gpu {

// Experts per layer that the kernels, the mailbox and the host buffers of the Coder are sized for.
constexpr int MEGA_MAX_EXPERTS = 256;

// The size class of a model with more experts per layer (512-expert Flash-Next). It is a template parameter of the
// megakernel and of the route kernel of the prefill, so that the Coder's instantiations stay what they were (a
// larger constant in them cost 2 ms per pass in an earlier experiment); host buffers are sized per model.
constexpr int MEGA_MAX_EXPERTS_WIDE = 512;

// The size class a model with n experts per layer runs in
constexpr int expert_cap(unsigned n) {
    return n <= (unsigned)MEGA_MAX_EXPERTS ? MEGA_MAX_EXPERTS : MEGA_MAX_EXPERTS_WIDE;
}

// Whether the host sizes the mailbox for MEGA_MAX_EXPERTS_WIDE rows. The kernels of Nemotron and Kolibri 1.1 are
// compiled for the wide rows whatever the expert count, so their mailbox must be wide as well: a Kolibri file with at
// most 256 experts (a mini model) otherwise gets narrow rows that the wide kernel reads and writes past their end.
constexpr bool mailbox_wide(ArchId arch, unsigned n_expert) {
    return n_expert > (unsigned)MEGA_MAX_EXPERTS || arch == ArchId::NemotronHMoe || arch == ArchId::Kolibri1;
}

// A kernel profile reads router rows of its own width (Profile::max_experts). The host mailbox of the arch must have
// that width for every expert count the profile serves; each profile asserts it, so a new wide profile fails to compile
// until mailbox_wide() knows its arch (a Kolibri mini model once wrote past a narrow mailbox).
constexpr bool mailbox_matches_profile(int profile_max_experts, ArchId arch, unsigned n_expert_served) {
    return mailbox_wide(arch, n_expert_served) == (profile_max_experts > MEGA_MAX_EXPERTS);
}

template <int MaxE>
struct MegaMailboxT;
using MegaMailbox = MegaMailboxT<MEGA_MAX_EXPERTS>;

}  // namespace tona::gpu
