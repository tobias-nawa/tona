// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The block reader of POST /v1/ocr over tona::mineru::Model (issue #1552).
#pragma once

#include "models/mineru/hparams.h"
#include "server/ocr/ocr_service.h"

namespace tona::server {

// Loads the text and projector files into a tona::mineru::Model on the CPU. Throws std::runtime_error with a plain
// message when a file is missing or does not fit the architecture.
OcrReaderFactory default_ocr_reader_factory();

// Bytes of the attention cache of a language model with these hyperparameters when it holds a full context:
// layers x KV heads x head dimension x 2 (keys and values) x 4 (the engine keeps the cache as float) x context.
uint64_t kv_cache_bytes(const mineru::TextHparams& hp);

// Loads the model from `files` and answers through it; the factory above builds one of these.
std::unique_ptr<mineru::BlockReader> load_mineru_reader(const OcrFiles& files);

}  // namespace tona::server
