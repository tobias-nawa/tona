// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The hook of core/memory/start_outside.h: a backend gives the device memory in use now, the meter turns the free
// memory before and after a load and the bytes the engine allocated into the bytes the load took outside its buffers,
// and the next start reads them back from the store.
#include <filesystem>

#include "core/memory/start_outside.h"
#include "testing/test_support.h"

namespace {

using tona::backend::DeviceMemory;

size_t g_free = 0;
DeviceMemory fake_card() { return {g_free, size_t{16} << 30}; }

void test_a_load_that_takes_more_than_it_allocated() {
    g_free = size_t{10} << 30;
    const tona::backend::LoadMeter meter(fake_card);
    g_free -= (size_t{6} << 30) + (size_t{80} << 20);  // the engine allocates 6 GiB, the driver takes 80 MiB more
    EXPECT(meter.finish(size_t{6} << 30) == (size_t{80} << 20));
    g_free = size_t{12} << 30;  // another program freed memory meanwhile: nothing is taken outside
    EXPECT(meter.finish(size_t{6} << 30) == 0);
}

void test_the_next_start_reads_what_the_last_stored() {
    const tona::test::TempDir dir("load-meter");
    tona::backend::OutsideKey k;
    k.model_file = "m.gguf", k.card = "gfx1200", k.card_total_mib = 16384, k.driver = 7, k.engine = "dev";
    const uint64_t limit = uint64_t{512} << 20;
    EXPECT(tona::backend::outside_read(dir.path(), k, limit) == 0);
    EXPECT(tona::backend::outside_record(dir.path(), k, uint64_t{80} << 20, limit));
    EXPECT(tona::backend::outside_read(dir.path(), k, limit) == (uint64_t{80} << 20));
    EXPECT(!tona::backend::outside_record(dir.path(), k, uint64_t{600} << 20, limit));  // implausible: not stored
    k.model_file = "other.gguf";
    EXPECT(tona::backend::outside_read(dir.path(), k, limit) == 0);
}

// A deterministic run neither reads nor writes the store; a folder named on purpose (a test, a harness) still works
void test_a_deterministic_run_does_not_use_the_store() {
    tona::test::unset_env("TONA_START_CALIB_DIR");
    tona::test::set_env("TONA_DETERMINISTIC", "1");
    EXPECT(tona::backend::outside_store_dir().empty());
    tona::backend::OutsideKey k;
    EXPECT(tona::backend::outside_read(tona::backend::outside_store_dir(), k, 1 << 30) == 0);
    EXPECT(!tona::backend::outside_record(tona::backend::outside_store_dir(), k, 1 << 20, 1 << 30));
    const tona::test::TempDir dir("load-meter-det");
    tona::test::set_env("TONA_START_CALIB_DIR", dir.path().string().c_str());
    EXPECT(tona::backend::outside_store_dir() == dir.path());
    tona::test::unset_env("TONA_START_CALIB_DIR");
    tona::test::unset_env("TONA_DETERMINISTIC");
}

}  // namespace

int main() {
    return tona::test::run("test_load_meter", [] {
        test_a_load_that_takes_more_than_it_allocated();
        test_the_next_start_reads_what_the_last_stored();
        test_a_deterministic_run_does_not_use_the_store();
    });
}
