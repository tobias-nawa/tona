// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit and concurrency tests for ModelPool::spec_of() and ModelPool::fill_slot_spec() (#1205).
#include <atomic>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include "server/model_pool.h"
#include "testing/test_support.h"

namespace fs = std::filesystem;

namespace tona::server {

namespace {

void test_fill_slot_spec_preserves_primary_fields() {
    ModelPool pool;
    ModelSlot& slot = *pool.active();
    slot.spec.model_path = "/primary/model.gguf";
    slot.spec.drafter_flag = "--dflash";
    slot.spec.drafter_path = "/primary/dflash.gguf";
    slot.spec.n_ctx = 65536;

    ModelCatalogEntry entry;
    entry.id = "primary-id";
    entry.spec.model_path = "/catalog/model.gguf";
    entry.spec.drafter_flag = "--mtp";
    entry.spec.drafter_path = "/catalog/mtp.gguf";
    entry.spec.mmproj_path = "/catalog/mmproj.gguf";
    entry.spec.profile_path = "/catalog/profile.bin";
    entry.spec.n_ctx = 131072;

    pool.fill_slot_spec(slot, entry);
    const ModelSlotSpec got = pool.spec_of(slot);
    // Pre-populated primary fields stay intact; previously empty fields are filled from the catalog entry.
    EXPECT(got.model_path == "/primary/model.gguf");
    EXPECT(got.drafter_flag == "--dflash" && got.drafter_path == "/primary/dflash.gguf");
    EXPECT(got.mmproj_path == "/catalog/mmproj.gguf");
    EXPECT(got.profile_path == "/catalog/profile.bin");
    EXPECT(got.n_ctx == 65536);

    // An empty slot gets every field from the catalog entry.
    ModelSlot& empty_slot = pool.add("empty-slot");
    pool.fill_slot_spec(empty_slot, entry);
    const ModelSlotSpec filled = pool.spec_of(empty_slot);
    EXPECT(filled.model_path == "/catalog/model.gguf");
    EXPECT(filled.drafter_flag == "--mtp" && filled.drafter_path == "/catalog/mtp.gguf");
    EXPECT(filled.mmproj_path == "/catalog/mmproj.gguf");
    EXPECT(filled.profile_path == "/catalog/profile.bin");
    EXPECT(filled.n_ctx == 131072);
}

void run_concurrent_spec_round(const fs::path& primary_file, const ModelCatalogEntry& entry) {
    ModelPool pool;
    ModelSlot& primary = *pool.active();
    primary.spec.model_path = primary_file.string();

    std::atomic<bool> stop{false};
    std::atomic<bool> bad_read{false};
    auto reader_fn = [&] {
        while (!stop.load(std::memory_order_acquire)) {
            const ModelSlotSpec snap = pool.spec_of(primary);
            if (snap.model_path != primary_file.string()) bad_read.store(true, std::memory_order_release);
            if (!snap.drafter_flag.empty() && snap.drafter_flag != "--mtp")
                bad_read.store(true, std::memory_order_release);
            if (!snap.mmproj_path.empty() && snap.mmproj_path != entry.spec.mmproj_path)
                bad_read.store(true, std::memory_order_release);
            if (snap.n_ctx != 0 && snap.n_ctx != entry.spec.n_ctx) bad_read.store(true, std::memory_order_release);
        }
    };

    std::vector<std::thread> readers;
    readers.reserve(4);
    for (int t = 0; t < 4; ++t) readers.emplace_back(reader_fn);
    std::thread writer_reg(
        [&] { (void)register_catalog_entries(pool, {entry}, primary_file.string(), [](ModelSlot&) {}); });
    std::thread writer_fill([&] {
        for (int i = 0; i < 64; ++i) pool.fill_slot_spec(primary, entry);
    });
    writer_reg.join();
    writer_fill.join();
    stop.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();

    EXPECT(!bad_read.load());
    const ModelSlotSpec final_spec = pool.spec_of(primary);
    EXPECT(final_spec.model_path == primary_file.string());
    EXPECT(final_spec.drafter_flag == "--mtp" && final_spec.drafter_path == entry.spec.drafter_path);
    EXPECT(final_spec.mmproj_path == entry.spec.mmproj_path && final_spec.profile_path == entry.spec.profile_path);
    EXPECT(final_spec.n_ctx == entry.spec.n_ctx);
}

}  // namespace

void test_model_pool_spec_sync() {
    test_fill_slot_spec_preserves_primary_fields();

    tona::test::TempDir dir("model_pool_spec_sync");
    const fs::path primary_file = dir.path() / "primary.gguf";
    std::ofstream(primary_file) << "gguf";
    ModelCatalogEntry entry;
    entry.id = "primary-model";
    entry.display_name = "Primary Model";
    entry.task = "coding";
    entry.spec.model_path = primary_file.string();
    entry.spec.drafter_flag = "--mtp";
    entry.spec.drafter_path = (dir.path() / "mtp.gguf").string();
    entry.spec.mmproj_path = (dir.path() / "mmproj.gguf").string();
    entry.spec.profile_path = (dir.path() / "profile.bin").string();
    entry.spec.n_ctx = 131072;

    for (int round = 0; round < 16; ++round) run_concurrent_spec_round(primary_file, entry);
}

}  // namespace tona::server
