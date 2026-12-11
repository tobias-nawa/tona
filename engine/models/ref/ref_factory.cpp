// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#include "models/ref/ref.h"

namespace tona::ref {

namespace {

struct OracleEntry {
    ArchId id;
    OracleFactory factory;
};

std::vector<OracleEntry>& entries() {
    static std::vector<OracleEntry> list;
    return list;
}

void ensure_oracles_registered() {
    static std::once_flag once;
    std::call_once(once, register_builtin_oracles);
}

}  // namespace

void register_oracle(ArchId id, OracleFactory factory) {
    auto& list = entries();
    for (const OracleEntry& e : list)
        if (e.id == id) throw std::logic_error("CPU oracle registered twice for " + std::string(arch_name(id)));
    list.push_back({id, std::move(factory)});
}

std::unique_ptr<Oracle> make_oracle(const ModelBase& m) {
    ensure_oracles_registered();
    for (const OracleEntry& e : entries())
        if (e.id == m.arch()) return e.factory(m);
    throw std::logic_error("unhandled ArchId: " + std::string(arch_name(m.arch())));
}

}  // namespace tona::ref
