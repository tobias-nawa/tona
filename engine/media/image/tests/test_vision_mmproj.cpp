// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The mmproj loader: a tower written by hand, shape and projector checks, refusals that name the problem.
#include <string>

#include "media/image/mmproj.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using tona::test::throws;
using tona::test::TinyTower;
namespace fs = std::filesystem;

namespace {

std::string error_of(const std::function<void()>& f) {
    try {
        f();
    } catch (const std::exception& e) {
        return e.what();
    }
    return "";
}

void test_loads(const fs::path& dir) {
    tona::test::write_tiny_mmproj(dir / "ok.gguf");
    const tona::vision::Mmproj m((dir / "ok.gguf").string());
    const auto& d = m.dims();
    EXPECT(d.n_layer == 1 && d.n_embd == 8 && d.n_head == 2 && d.n_ff == 16 && d.patch == 2 && d.proj_dim == 6);
    EXPECT(d.pos_grid == 3 && d.head_dim() == 4 && d.mean[1] == 0.5f && d.stdev[2] == 0.5f);
    EXPECT(m.layers().size() == 1 && m.layers()[0].qkv_w->dims[1] == 24 && m.mm2_w->dims[1] == 6);
    EXPECT(m.projector() == "qwen3vl_merger" && m.weight_bytes() > 0);
}

void test_refusals(const fs::path& dir) {
    TinyTower t;
    t.projector = "pixtral";
    tona::test::write_tiny_mmproj(dir / "proj.gguf", t);
    EXPECT(error_of([&] { tona::vision::Mmproj((dir / "proj.gguf").string()); }).contains("pixtral"));
    t = {};
    t.drop_tensor = true;
    tona::test::write_tiny_mmproj(dir / "missing.gguf", t);
    EXPECT(error_of([&] { tona::vision::Mmproj((dir / "missing.gguf").string()); }).contains("v.post_ln.bias"));
    t = {};
    t.heads = 3;  // head size 8/3: not a whole number
    tona::test::write_tiny_mmproj(dir / "heads.gguf", t);
    EXPECT(throws([&] { tona::vision::Mmproj((dir / "heads.gguf").string()); }));
    t = {};
    t.grid = 0;  // empty position table
    tona::test::write_tiny_mmproj(dir / "grid.gguf", t);
    EXPECT(throws([&] { tona::vision::Mmproj((dir / "grid.gguf").string()); }));
    EXPECT(throws([&] { tona::vision::Mmproj((dir / "none.gguf").string()); }));
}

}  // namespace

int main() {
    return tona::test::run("vision_mmproj", [] {
        tona::test::TempDir tmp("mmproj");
        test_loads(tmp.path());
        test_refusals(tmp.path());
    });
}
