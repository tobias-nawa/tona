// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The two extra idle calls of a section summary (#1637): the search words after the summary, and the summary text alone
// when the summary answer was cut or did not parse.
#include <chrono>

#include "context/ledger/ledger.h"
#include "context/summary.h"
#include "server/context/context_hook.h"

namespace tona::server {

using context::json;

// The second call of a chunk (#1637): the same conversation goes on with the summary as the model's turn and a short
// instruction, so only the instruction is computed. A cut summary gets no words call, and a dropped, cancelled or
// broken call leaves the section without words, as before. The time of the call is counted for the status.
std::string ContextHook::words_of_chunk(ModelSlot& slot, const std::vector<Message>& request, const std::string& answer,
                                        const std::string& user_sample) {
    if (!json::accept(answer)) return {};
    const auto t0 = std::chrono::steady_clock::now();
    std::string out;
    const bool done =
        run_idle_request(slot,
                         make_idle_request(context::words_request(request, answer, user_sample),
                                           static_cast<int>(context::kWordsAnswerTokens), IdleAnswer::words),
                         nullptr, out);
    words_ms_ += std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
    words_calls_++;
    return done ? out : std::string{};
}

// A summary answer that is cut (a loop in an item text before the summary was written) or does not parse: one more call
// for the summary text alone, so that the section has its model summary and no ledger items, as after any cut. A retry
// that is cut again ends as before (the extractive digest). The answer of the retry is whole JSON or nothing.
std::string ContextHook::retry_summary(ModelSlot& slot, const std::vector<Message>& request) {
    summary_retries_++;
    std::string out;
    if (!run_idle_request(slot,
                          make_idle_request(context::summary_only_request(request),
                                            static_cast<int>(context::kSummaryOnlyTokens), IdleAnswer::summary_only),
                          nullptr, out) ||
        !json::accept(out)) {
        return {};
    }
    summary_retries_kept_++;
    return out;
}

}  // namespace tona::server
