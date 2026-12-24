// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The block reader of POST /v1/ocr over tona::mineru::Model (issue #1552).
#pragma once

#include <functional>
#include <memory>

#include "models/mineru/gpu_host.h"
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
// `host` lends the card (ocr/card_host.h); null: a backend that has the reader builds it once with the memory it
// finds free.
std::unique_ptr<mineru::BlockReader> load_mineru_reader(const OcrFiles& files,
                                                        std::shared_ptr<mineru::GpuHost> host = nullptr);
// What a backend must let the reader borrow in one range between passes, in bytes: the streamed placement of the
// installed model (a chat's engine is asked for the resident one first and refuses it). 0: the reader does not use the
// card (no backend with a reader, TONA_READER_GPU off, no model). Cheap: reads the headers of the two files.
int64_t reader_lend_bytes(const std::string& models_dir);
// What the card of the usable backend has free for the reader now (empty: no backend has one)
std::function<int64_t()> reader_room();

}  // namespace tona::server
