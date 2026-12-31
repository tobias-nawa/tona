// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// CUDA backend entry point for engine/backend/builtin.h (NVIDIA Ampere sm_80, Ada sm_89, Blackwell sm_120).
#pragma once
#include <cstdint>
#include <memory>
#include <set>
#include <string>

#include "core/registry.h"
#include "models/granite_docling/granite_docling.h"
#include "models/inkling/inkling2_loop.h"
#include "models/kolibri1/kolibri1.h"
#include "models/mineru/gpu_reader.h"
#include "models/ministral3/ministral3.h"
#include "models/nemotron_h/nemotron_h_moe.h"
#include "models/qwen35moe/qwen35moe.h"
#include "models/qwen3_embed/embedder.h"
#include "models/qwen4exp/qwen4exp.h"

namespace tona::cuda {

bool probe(std::string& why);
std::set<uint32_t> weight_types();
std::unique_ptr<backend::Backend> create(const Qwen35MoeModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Qwen4ExpModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const NemotronHMoeModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Inkling2LoopModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Kolibri1Model& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const Mistral3Model& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, const backend::CreateOptions& o);
std::unique_ptr<backend::Backend> create_any(const ModelBase& m, const backend::CreateOptions& o);
std::unique_ptr<qwen3_embed::Embedder> create_qwen3_embed(const qwen3_embed::Model& m, int device);
// The page reader's parts on the card (models/mineru/gpu_reader.h): the vision tower and the text model
mineru::GpuParts build_reader(const mineru::ReaderBuild& b);
size_t reader_arena_bytes(const mineru::ReaderBuild& b);
bool reader_probe(std::string& why);
int64_t reader_available();

}  // namespace tona::cuda
