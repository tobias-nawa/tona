// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Lightweight DocLang/OTSL -> Markdown/plain-text converter and image encoding helpers for `tona ocr`.
// Keeps engine/client/ independent of engine/models/ (engine/layers.toml).
#pragma once

#include <string>
#include <string_view>

namespace tona::client {

struct OcrPageText {
    std::string markdown;
    std::string text;
};

// RFC 4648 standard base64 encoding.
std::string base64_encode(std::string_view bytes);

// MIME type for supported OCR input extensions (.png, .jpg, .jpeg, .webp, .bmp, .tif, .tiff, .pdf); empty if
// unsupported.
std::string ocr_mime_for_path(const std::string& path);

// Convert Granite Docling V2 DocLang/OTSL XML (or plain text fallback) to Markdown and plain text.
OcrPageText convert_doclang(std::string_view raw);

}  // namespace tona::client
