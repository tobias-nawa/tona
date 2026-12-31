// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// One name per setting: the documented name wins, an older name still counts with one line in the log, and an older
// switch that is the other way round turns the documented one off.
#include "base/env.h"
#include "testing/test_support.h"

namespace {

void test_the_documented_name_wins() {
    tona::test::unset_env("TONA_PREFILL_CHUNK");
    tona::test::unset_env("TONA_CUDA_PREFILL_CHUNK");
    EXPECT(tona::env::integer("TONA_PREFILL_CHUNK", 7) == 7);
    tona::test::set_env("TONA_CUDA_PREFILL_CHUNK", "512");
    EXPECT(tona::env::integer("TONA_PREFILL_CHUNK", 7) == 512);
    tona::test::set_env("TONA_PREFILL_CHUNK", "1024");
    EXPECT(tona::env::integer("TONA_PREFILL_CHUNK", 7) == 1024);
    tona::test::unset_env("TONA_PREFILL_CHUNK");
    tona::test::unset_env("TONA_CUDA_PREFILL_CHUNK");
}

// Every older name of the table is read through its documented one
void test_every_alias_is_read() {
    for (const tona::env::Alias& a : tona::env::kAliases) {
        tona::test::unset_env(a.name);
        tona::test::set_env(a.old_name, "3");
        EXPECT(tona::env::integer(a.name, 0) == 3);
        tona::test::unset_env(a.old_name);
    }
}

void test_the_switch_the_other_way_round() {
    tona::test::unset_env("TONA_CUDA_MTP");
    EXPECT(!tona::env::old_switch_off("TONA_CUDA_MTP", "TONA_NO_MTP"));
    tona::test::set_env("TONA_CUDA_MTP", "1");
    EXPECT(!tona::env::old_switch_off("TONA_CUDA_MTP", "TONA_NO_MTP"));
    tona::test::set_env("TONA_CUDA_MTP", "0");
    EXPECT(tona::env::old_switch_off("TONA_CUDA_MTP", "TONA_NO_MTP"));
    tona::test::unset_env("TONA_CUDA_MTP");
}

}  // namespace

int main() {
    return tona::test::run("test_env_alias", [] {
        test_the_documented_name_wins();
        test_every_alias_is_read();
        test_the_switch_the_other_way_round();
    });
}
