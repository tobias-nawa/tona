// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The one translation unit of the Metal kernels. Order matters: tables, decoders, then the ops that use them. The
// build compiles this file with xcrun metal; TONA_METAL_SOURCES expands the includes at run time (device.mm).
// Both compile without fast math: with it, the compiler contracts and reorders the sums of the batched mat-vecs
// differently for each token count B, and passes of different width lose bit-identity (126 of 129 rows on the
// full-size shapes; research/measurements/2026-11-11-mac-synth.md).
#include <metal_stdlib>
using namespace metal;
// clang-format off
#include "params.h"
#include "quant_tables.metal"
#include "quant_tables_iq2xs.metal"
#include "quant_tables_iq1s.metal"
#include "decode.metal"
#include "decode_dot.metal"
#include "decode_dot_k.metal"
#include "decode_dot_bolt.metal"
#include "decode_dot_iq.metal"
#include "matvec.metal"
#include "matvec_mma.metal"
#include "gemm.metal"
#include "dequant_f16.metal"
#include "moe_table.metal"
#include "ops.metal"
#include "models/deltanet.metal"
#include "models/qsa.metal"
#include "models/qsa_prefill.metal"
#include "models/qsa_gather.metal"
#include "moe.metal"
#include "models/ple.metal"
#include "mtp_pick.metal"
#include "dense.metal"
#include "attend_group.metal"
#include "kv_tile.metal"
#include "attend_group_q8.metal"

#include "attend_prefill.metal"
#include "attend_prefill_f16.metal"
#include "attend_prefill_g4_k64.metal"
#include "models/mamba2.metal"
#include "models/mamba2_ssd.metal"
#include "models/dflash.metal"
#include "models/lilicorr.metal"
#include "models/kolibri.metal"
#include "models/kolibri_attn.metal"
#include "models/kolibri_prefill.metal"
#include "models/inkling.metal"
#include "models/inkling_attend_q.metal"
#include "models/inkling_prefill.metal"
#include "models/dspark.metal"
#include "models/ministral3.metal"
#include "models/ministral3_kv8.metal"
#include "kv_q8.metal"
#include "models/granite_docling.metal"
#include "models/granite_docling_vision.metal"
#include "models/mineru_text.metal"
#include "models/mineru_tower.metal"
// clang-format on
