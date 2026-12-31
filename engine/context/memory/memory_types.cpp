// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/memory/memory_types.h"

namespace tona::context {

const char* memory_kind_name(MemoryKind k) {
    switch (k) {
        case MemoryKind::Rule:
            return "rule";
        case MemoryKind::Decision:
            return "decision";
        case MemoryKind::Fact:
            return "fact";
        case MemoryKind::DeadEnd:
            return "dead_end";
    }
    return "fact";
}

bool parse_memory_kind(std::string_view name, MemoryKind& out) {
    for (const MemoryKind k : {MemoryKind::Rule, MemoryKind::Decision, MemoryKind::Fact, MemoryKind::DeadEnd}) {
        if (name == memory_kind_name(k)) return out = k, true;
    }
    return false;
}

const char* memory_strength_name(MemoryStrength s) { return s == MemoryStrength::Sure ? "sure" : "noted"; }

bool parse_memory_strength(std::string_view name, MemoryStrength& out) {
    if (name == "sure") return out = MemoryStrength::Sure, true;
    if (name == "noted") return out = MemoryStrength::Noted, true;
    return false;
}

const char* memory_status_name(MemoryStatus s) {
    switch (s) {
        case MemoryStatus::Active:
            return "active";
        case MemoryStatus::Replaced:
            return "replaced";
    }
    return "active";
}

bool parse_memory_status(std::string_view name, MemoryStatus& out) {
    for (const MemoryStatus s : {MemoryStatus::Active, MemoryStatus::Replaced}) {
        if (name == memory_status_name(s)) return out = s, true;
    }
    return false;
}

}  // namespace tona::context
