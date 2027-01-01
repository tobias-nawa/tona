// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The mmproj loader: all four projector families, shape and metadata checks, and refusals that name the problem.
#include <string>

#include "media/image/mmproj.h"
#include "media/image/tests/vision_fixture.h"
#include "testing/test_support.h"

using tona::test::throws;
using tona::test::TinyTower;
using tona::vision::Mmproj;
using tona::vision::ProjectorKind;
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

void test_loads_qwen(const fs::path& dir) {
    tona::test::write_tiny_mmproj(dir / "ok.gguf");
    const Mmproj m((dir / "ok.gguf").string());
    const auto& d = m.dims();
    EXPECT(m.kind() == ProjectorKind::Qwen3VlMerger);
    EXPECT(d.n_layer == 1 && d.n_embd == 8 && d.n_head == 2 && d.n_ff == 16 && d.patch == 2 && d.proj_dim == 6);
    EXPECT(d.pos_grid == 3 && d.head_dim() == 4 && d.mean[1] == 0.5f && d.stdev[2] == 0.5f);
    EXPECT(m.layers().size() == 1 && m.layers()[0].qkv_w->dims[1] == 24 && m.mm2_w->dims[1] == 6);
    EXPECT(m.projector() == "qwen3vl_merger" && m.weight_bytes() > 0);
}

void test_loads_inkling_pixtral(const fs::path& dir) {
    TinyTower ik;
    ik.use_vision_proj_key = true;
    ik.with_opt_bias = false;
    tona::test::write_tiny_inkling2v(dir / "ik.gguf", ik);
    const Mmproj mik((dir / "ik.gguf").string());
    EXPECT(mik.kind() == ProjectorKind::Inkling2v);
    EXPECT(mik.dims().n_registers == 1);
    EXPECT(mik.dims().proj_dim == 6);
    EXPECT(mik.class_embd != nullptr);
    EXPECT(mik.class_pos_embd != nullptr);
    EXPECT(mik.pre_ln_w != nullptr);
    EXPECT(mik.pre_ln_b != nullptr);
    EXPECT(mik.layers()[0].q_w != nullptr);
    EXPECT(mik.layers()[0].ls1_w != nullptr);
    EXPECT(mik.layers()[0].ls2_w != nullptr);
    EXPECT(mik.mm1_b == nullptr);
    EXPECT(mik.mm2_b == nullptr);

    TinyTower px;
    px.proj = 10;
    tona::test::write_tiny_pixtral(dir / "px.gguf", px);
    const Mmproj mpx((dir / "px.gguf").string());
    EXPECT(mpx.kind() == ProjectorKind::Pixtral);
    EXPECT(mpx.dims().proj_dim == 10);  // from mm.2.weight, not 16384 KV
    EXPECT(mpx.dims().preproc_image_size == 1540);
    EXPECT(mpx.img_break != nullptr);
    EXPECT(mpx.mm_input_norm != nullptr);
    EXPECT(mpx.mm_patch_merger != nullptr);
    EXPECT(mpx.pos == nullptr);
    EXPECT(mpx.pre_ln_b == nullptr);
    EXPECT(mpx.layers()[0].gate_w != nullptr);
    EXPECT(mpx.layers()[0].ln1_b == nullptr);
}

void test_loads_nemotron(const fs::path& dir) {
    TinyTower nm;
    nm.n_registers = 4;
    tona::test::write_tiny_nemotron_omni(dir / "nm.gguf", nm);
    const Mmproj mnm((dir / "nm.gguf").string());
    EXPECT(mnm.kind() == ProjectorKind::NemotronOmni);
    EXPECT(mnm.dims().n_registers == 4);
    EXPECT(mnm.dims().merge == 2);
    EXPECT(mnm.dims().image_min_pixels == 64);
    EXPECT(mnm.dims().image_max_pixels == 4096);
    EXPECT(mnm.patch1 == nullptr);
    EXPECT(mnm.mm_mlp0_w != nullptr);
    EXPECT(mnm.mm_mlp1_w != nullptr);
    EXPECT(mnm.mm_mlp3_w != nullptr);

    nm.n_registers = 1;  // 1D v.class_embd [E]
    tona::test::write_tiny_nemotron_omni(dir / "nm1.gguf", nm);
    const Mmproj mnm1((dir / "nm1.gguf").string());
    EXPECT(mnm1.dims().n_registers == 1);
}

void test_refusals(const fs::path& dir) {
    TinyTower t;
    t.projector = "unknown_proj";
    tona::test::write_tiny_mmproj(dir / "proj.gguf", t);
    EXPECT(error_of([&] { Mmproj((dir / "proj.gguf").string()); }).contains("unknown_proj"));
    t = {};
    t.drop_tensor = true;
    tona::test::write_tiny_mmproj(dir / "missing.gguf", t);
    EXPECT(error_of([&] { Mmproj((dir / "missing.gguf").string()); }).contains("v.post_ln.bias"));
    tona::test::write_tiny_inkling2v(dir / "missing_ik.gguf", t);
    EXPECT(error_of([&] { Mmproj((dir / "missing_ik.gguf").string()); }).contains("v.class_position_embd.weight"));
    tona::test::write_tiny_pixtral(dir / "missing_px.gguf", t);
    EXPECT(error_of([&] { Mmproj((dir / "missing_px.gguf").string()); }).contains("v.token_embd.img_break"));
    tona::test::write_tiny_nemotron_omni(dir / "missing_nm.gguf", t);
    EXPECT(error_of([&] { Mmproj((dir / "missing_nm.gguf").string()); }).contains("mm.model.mlp.0.weight"));
    t = {};
    t.heads = 3;  // head size 8/3: not a whole number
    tona::test::write_tiny_mmproj(dir / "heads.gguf", t);
    EXPECT(throws([&] { Mmproj((dir / "heads.gguf").string()); }));
    t = {};
    t.grid = 0;  // empty position table
    tona::test::write_tiny_mmproj(dir / "grid.gguf", t);
    EXPECT(throws([&] { Mmproj((dir / "grid.gguf").string()); }));
    EXPECT(throws([&] { Mmproj((dir / "none.gguf").string()); }));
}

}  // namespace

int main() {
    return tona::test::run("vision_mmproj", [] {
        tona::test::TempDir tmp("mmproj");
        test_loads_qwen(tmp.path());
        test_loads_inkling_pixtral(tmp.path());
        test_loads_nemotron(tmp.path());
        test_refusals(tmp.path());
    });
}
