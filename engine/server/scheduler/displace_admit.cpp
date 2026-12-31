// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Admission next to a displaced conversation (issue #1644): the job that needs the slot of a conversation that is
// written to the SSD first waits at the front of the queue while the other streams go on.
#include <algorithm>

#include "server/engine.h"

namespace tona::server {

// True: `j` stays in q_ for this round and admission stops, so the order of the jobs is kept. The file takes its pieces
// in pump_pieces, one per round. Only with other streams running (alone, keep_current() writes the file to the end);
// not for warm-ups, and not for requests with images: they set the rows of their images after the slot is chosen, so
// the choice here could differ. The checkpoint that begin_prefill may load from the SSD instead of the source found
// here also keeps the blocking path (load_disk_checkpoint must not run before the request is admitted).
bool Engine::displacement_waits(const Job& j) {
    if (j.warm || j.cancel || !j.spans.empty()) return false;
    const std::vector<int> busy = busy_slots();
    if (busy.empty()) return false;
    try {
        return gen_.wait_for_displacement(j.prompt, busy) == Generator::Displace::Wait;
    } catch (const std::exception& e) {
        fprintf(stderr, "Displacement check failed: %s\n", e.what());
        return false;  // the normal path decides, with its own error handling
    }
}

bool Engine::claim_queued(const std::shared_ptr<Job>& j) {
    if (displacement_waits(*j)) return false;
    std::lock_guard lk(mu_);
    const auto it = std::find(q_.begin(), q_.end(), j);
    if (it == q_.end()) return false;
    q_.erase(it);
    cur_.push_back(j);
    return true;
}

}  // namespace tona::server
