// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// HIP Backend wrapper for Granite Docling V2 (500M and 2B document OCR models).
#pragma once

#include <cstdint>
#include <memory>

#include "core/backend.h"
#include "models/granite_docling/granite_docling.h"

namespace tona::gpu::granite_docling {

std::unique_ptr<backend::Backend> create(const GraniteDoclingModel& m, int64_t max_ctx);

}  // namespace tona::gpu::granite_docling
