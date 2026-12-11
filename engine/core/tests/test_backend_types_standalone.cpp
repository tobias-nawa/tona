// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Standalone compile check: verifies core/backend_types.h and core/backend_stats.h compile cleanly without pulling in
// core/backend.h (the full Backend vtable, ImageRows, or KvPool headers).
#include "core/backend_stats.h"
#include "core/backend_types.h"

namespace tona::test {

bool verify_backend_types_and_stats_standalone() {
    tona::backend::HostSnap snap;
    snap.tokens = {1, 2, 3};
    snap.pos = 3;
    snap.state.resize(16);
    snap.kv.resize(32);

    tona::backend::SnapLayout layout;
    layout.kv_plane_bytes = {16, 16};
    layout.pool_planes = 2;
    layout.pool_row_bytes = 8;
    layout.pool_block = 4;

    tona::backend::Info info;
    info.name = "standalone";
    info.kv_host = true;

    tona::backend::PassCosts costs;
    costs.pass[1] = 1.0;
    costs.step = 0.5;

    tona::backend::PrefillYield yield;
    yield.budget_ms = 25.0;

    tona::backend::MtpPick pick;
    pick.token = 7;
    pick.q = 0.9;

    tona::backend::Stats st;
    st.launches = 4;
    st.expert_hits = 10;

    return tona::backend::BMAX == 8 && tona::backend::SMAX == 4 && snap.bytes() == 48 && layout.splittable() &&
           layout.kv_bytes_per_token() == 32 && info.name == "standalone" && costs.pass[1] == 1.0 &&
           yield.budget_ms == 25.0 && pick.token == 7 && st.launches == 4 &&
           tona::backend::Modality::Text != tona::backend::Modality::Embed;
}

}  // namespace tona::test
