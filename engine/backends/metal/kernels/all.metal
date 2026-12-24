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
#include "deltanet.metal"
#include "qsa.metal"
#include "qsa_prefill.metal"
#include "qsa_gather.metal"
#include "moe.metal"
#include "ple.metal"
#include "mtp_pick.metal"
#include "dense.metal"
#include "attend_group.metal"
#include "kv_tile.metal"
#include "attend_group_q8.metal"

#include "attend_prefill.metal"
#include "attend_prefill_f16.metal"
#include "attend_prefill_g4_k64.metal"
#include "mamba2.metal"
#include "mamba2_ssd.metal"
#include "dflash.metal"
#include "lilicorr.metal"
#include "kolibri.metal"
#include "kolibri_attn.metal"
#include "kolibri_prefill.metal"
#include "inkling.metal"
#include "inkling_attend_q.metal"
#include "inkling_prefill.metal"
#include "dspark.metal"
#include "ministral3.metal"
#include "ministral3_kv8.metal"
#include "kv_q8.metal"
#include "granite_docling.metal"
#include "granite_docling_vision.metal"
#include "mineru_text.metal"
#include "mineru_tower.metal"
// clang-format on
