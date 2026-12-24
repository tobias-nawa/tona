// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <string>

#include "backends/hip/models/mineru/text.h"
#include "backends/hip/models/mineru/tower.h"
#include "backends/hip/platform/device_probe.h"
#include "backends/hip/platform/vram_sysfs.h"
#include "backends/hip/reader_register.h"
#include "base/env.h"
#include "core/memory/vram_reserve.h"
#include "core/registry.h"

namespace tona::gpu {

namespace {

// Free memory of the card minus the reserve of the desktop; the reader never takes the last of it (a full card kills
// the desktop session)
int64_t reader_available() {
    const int64_t free_bytes = vram_free_sysfs();
    const backend::VramReserveConfig cfg =
        backend::VramReserveConfig::from_env(backend::priority(), vram_info_sysfs().total);
    return free_bytes - cfg.floor_bytes;
}

// The card reads pages only when asked for (TONA_READER_GPU=1) until its memory comes from the engine (lent between
// passes); without it the reader stays on the CPU path
bool reader_probe(std::string& why) {
    if (!env::flag("TONA_READER_GPU")) {
        why = "TONA_READER_GPU is not set";
        return false;
    }
    return hip_device_present(why);
}

// The one range `build_reader` carves: the text model first, the tower in the rest
size_t reader_arena_bytes(const tona::mineru::ReaderBuild& b) {
    return static_cast<size_t>((mineru::text_bytes(b) + 255) / 256 * 256 + mineru::tower_bytes(b));
}

tona::mineru::GpuParts build_reader(const tona::mineru::ReaderBuild& b) {
    tona::mineru::GpuParts p;
    tona::mineru::GpuArena for_text = b.arena, for_tower = b.arena;
    if (b.arena.base) {  // one lent range: the text model first, the tower in the rest
        const size_t text_part = static_cast<size_t>((mineru::text_bytes(b) + 255) / 256 * 256);
        for_tower = {static_cast<uint8_t*>(b.arena.base) + text_part, b.arena.bytes - text_part};
        for_text.bytes = text_part;
    }
    p.text = mineru::make_text(b, for_text);
    p.tower = mineru::make_tower(b, for_tower);
    return p;
}

}  // namespace

void add_mineru_reader() {
    backend::registry::add_reader(
        {"hip", reader_probe, build_reader, reader_arena_bytes, reader_available, /*auto_pick=*/true, {"hip-gfx1200"}});
}

}  // namespace tona::gpu
