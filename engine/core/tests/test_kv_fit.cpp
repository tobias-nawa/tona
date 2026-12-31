// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// kv_rows_that_fit: the rows the card holds above the reserve, never more than planned, and the log line.
#include <cstdint>
#include <string>

#include "core/memory/kv_fit.h"
#include "testing/test_support.h"

namespace {

using namespace tona::backend;
constexpr int64_t MiB = 1ll << 20;

void test_rows() {
    // 3,000 MiB free, 768 MiB reserve, 18 KiB a position: room for 126,000 rows, 100,000 planned: as planned
    const KvFit a = kv_rows_that_fit(100000, 3000 * MiB, 768 * MiB, 18 * int64_t{1024});
    EXPECT(a.rows == 100000 && !a.limited);
    // 1,500 MiB free: 732 MiB above the reserve hold 41,642 rows
    const KvFit b = kv_rows_that_fit(100000, 1500 * MiB, 768 * MiB, 18 * int64_t{1024});
    EXPECT(b.rows == (1500 - 768) * MiB / (18 * int64_t{1024}) && b.limited);
    // Below the reserve: nothing
    const KvFit c = kv_rows_that_fit(100000, 500 * MiB, 768 * MiB, 18 * int64_t{1024});
    EXPECT(c.rows == 0 && c.limited);
    // The result keeps the reserve free
    EXPECT(1500 * MiB - b.rows * 18 * int64_t{1024} >= 768 * MiB);
    // No row size or nothing planned: the plan stands
    EXPECT(kv_rows_that_fit(5, 0, 0, 0).rows == 5 && kv_rows_that_fit(0, MiB, 0, 1).rows == 0);
}

void test_log_line() {
    const KvFit lim = kv_rows_that_fit(262144, 1500 * MiB, 768 * MiB, 18 * int64_t{1024});
    const std::string s =
        kv_fit_log_line("cuda inkling", lim, 262144, 1500 * MiB, 768 * MiB, lim.rows * 18 * int64_t{1024});
    EXPECT(s.contains("KV cache 41642 positions (262144 planned)"));
    EXPECT(s.contains("1500 MiB free after the weights and buffers, 768 MiB reserve kept"));
    EXPECT(s.ends_with("fewer positions than planned"));
    const KvFit ok = kv_rows_that_fit(1000, 2000 * MiB, 768 * MiB, 1024);
    EXPECT(
        !kv_fit_log_line("cuda inkling", ok, 1000, 2000 * MiB, 768 * MiB, 1000 * int64_t{1024}).ends_with("planned"));
}

}  // namespace

int main() {
    return tona::test::run("test_kv_fit", [] {
        test_rows();
        test_log_line();
    });
}
