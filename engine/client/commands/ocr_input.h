// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Image encoding helpers for `tona ocr`.
#pragma once

#include <string>
#include <string_view>

namespace tona::client {

// RFC 4648 standard base64 encoding.
std::string base64_encode(std::string_view bytes);

// MIME type for supported OCR input extensions (.png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff, .pdf); empty if
// unsupported.
std::string ocr_mime_for_path(const std::string& path);

}  // namespace tona::client
