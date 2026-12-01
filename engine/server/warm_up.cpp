#include "server/warm_up.h"

#include <chrono>
#include <cstdio>
#include <exception>

namespace tona::server {

double warm_up(Generator& gen, const Tokenizer& tok, const std::string& backend) {
    if (!warm_up_enabled(backend)) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    try {
        gen.prefill(tok.encode(warm_up_text(), /*parse_special=*/false));
        gen.generate(8, [](int32_t) { return true; });
        gen.discard_running();  // not stashed, not a prefix of anything: the first request starts as on an unused
                                // server
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Warning: warm-up failed (%s), the first request pays the start\n", e.what());
        gen.recover();
        return 0;
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace tona::server
