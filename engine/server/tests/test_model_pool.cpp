// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for ModelPool multi-model routing, request "model" parsing, and the vision encoder registry hook.
#include <cstdio>
#include <memory>
#include <string>

#include "media/image/image_encoder.h"
#include "server/api.h"
#include "server/model_pool.h"
#include "testing/test_support.h"

using namespace tona::server;

namespace {

void test_single_slot_pool() {
    ModelPool pool;
    EXPECT(pool.size() == 1);
    EXPECT(&pool.active() == pool.resolve(""));
    EXPECT(&pool.active() == pool.resolve("default"));
    // Single-model server falls back to default for arbitrary client model names (e.g. Claude Code)
    EXPECT(&pool.active() == pool.resolve("claude-sonnet-4"));

    pool.set_default_identity("tona-coder", "Tona Coder");
    EXPECT(pool.active().id == "tona-coder");
    EXPECT(pool.active().display_name == "Tona Coder");
    EXPECT(&pool.active() == pool.resolve("tona-coder"));
}

void test_multi_slot_routing() {
    ModelPool pool;
    pool.set_default_identity("coder", "Coder");
    ModelSlot& second = pool.add("ornith");
    EXPECT(pool.size() == 2);
    EXPECT(pool.resolve("") == &pool.active());
    EXPECT(pool.resolve("default") == &pool.active());
    EXPECT(pool.resolve("coder") == &pool.active());
    EXPECT(pool.resolve("ornith") == &second);
    // Multi-model pool rejects unknown model IDs instead of silently misrouting
    EXPECT(pool.resolve("nonexistent") == nullptr);
    // Adding an existing ID returns the same slot and can promote it to default
    EXPECT(&pool.add("ornith", true) == &second);
    EXPECT(&pool.active() == &second);
    EXPECT(pool.all().size() == 2);

    const ModelPool& cpool = pool;
    EXPECT(&cpool.active() == &second);
    EXPECT(cpool.resolve("ornith") == &second);
    EXPECT(cpool.resolve("nonexistent") == nullptr);
    const SlotIdentity id = cpool.identity_of(second);
    EXPECT(id.id == "ornith");

    second.vision_encoder = true;
    second.reset_runtime();
    EXPECT(!second.vision_encoder && second.model == nullptr);
}

void test_request_model_field() {
    const json oai = {{"model", "ornith"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    EXPECT(from_openai(oai, false).model == "ornith");
    const json ant = {{"model", "coder"}, {"messages", {{{"role", "user"}, {"content", "hi"}}}}};
    EXPECT(from_anthropic(ant, false).model == "coder");
}

void test_encoder_registry_hook() {
    EXPECT(!tona::vision::has_registered_encoder());
    tona::vision::register_encoder_factory(
        [](const tona::vision::Mmproj&, bool) { return std::shared_ptr<tona::vision::ImageEncoder>{}; });
    EXPECT(tona::vision::has_registered_encoder());
    tona::vision::register_encoder_factory({});
    EXPECT(!tona::vision::has_registered_encoder());
}

}  // namespace

int main() {
    return tona::test::run("model_pool", [] {
        test_single_slot_pool();
        test_multi_slot_routing();
        test_request_model_field();
        test_encoder_registry_hook();
    });
}
