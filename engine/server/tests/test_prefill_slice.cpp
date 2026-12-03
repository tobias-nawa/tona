// SlicePlan (server/prefill_slice.h): slices sized by time from the measured rate, whole kernel chunks, one chunk
// before the first measurement, fixed tokens when asked for
#include "server/prefill_slice.h"
#include "testing/test_support.h"

using tona::server::SlicePlan;

namespace {

void test_by_time() {
    SlicePlan p(1000, 2048, 0);
    EXPECT(p.next(100000) == 2048);  // nothing measured: one chunk, which measures
    p.done(2048, 500);               // 4.096 tok/ms
    EXPECT(p.next(100000) == 4096);  // 4096 tokens in 1000 ms, a multiple of the chunk
    p.done(4096, 2000);              // the rate fell to 2.048 tok/ms
    EXPECT(p.next(100000) == 2048);
    p.done(2048, 4000);  // slower than one chunk per budget: never below one chunk
    EXPECT(p.next(100000) == 2048);
    EXPECT(p.next(100) == 100);  // the last slice is what is left
    p.done(3000, 1000);          // 3 tok/ms: 3000 tokens of budget, rounded down to one chunk
    EXPECT(p.next(100000) == 2048);
    p.done(7000, 1000);  // 7 tok/ms: 7000 rounded down to three chunks
    EXPECT(p.next(100000) == 6144);
}

void test_fixed_and_degenerate() {
    SlicePlan fixed(1000, 2048, 3000);
    fixed.done(3000, 1);
    EXPECT(fixed.next(10000) == 3000);  // TONA_PREFILL_SLICE wins over the rate
    EXPECT(fixed.next(10) == 10);
    SlicePlan p(1000, 0, 0);  // a chunk of 0 counts as 1
    EXPECT(p.next(50) == 1);
    p.done(0, 5);
    p.done(10, 0);  // no tokens or no time: the rate stays unmeasured
    EXPECT(p.rate_tok_per_ms() == 0);
    p.done(10, 2);
    EXPECT(p.next(100000) == 5000 && p.rate_tok_per_ms() == 5);
}

}  // namespace

int main() {
    return tona::test::run("prefill_slice", [] {
        test_by_time();
        test_fixed_and_degenerate();
    });
}
