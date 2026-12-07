// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The licence of a model, shown before its download and kept next to its files. Models are not part of Tona: they come
// from their publisher under the publisher's licence (docs/contribute/licence-policy.md, section 4). The name and the
// link come from the offer data (data/modeldb/offer.json) and for a model outside it from the catalog and the hub page.
#pragma once

#include <filesystem>
#include <string>
#include <utility>
#include <vector>

#include "core/catalog.h"
#include "core/plan.h"
#include "core/steps.h"

namespace tona::install {

struct ModelSource;

struct LicenceInfo {
    std::string name;        // SPDX id or official name; "not stated" when the publisher states none
    std::string url;         // the text of the licence (or the model page for a model outside the offer data)
    std::string note{};      // one plain line with the main condition; empty: none worth a line
    std::string text_url{};  // the text as a raw file from the recorded source; empty: none recorded
};

// File next to the model files: licence name, link and the text of the hub's LICENSE file when the repository has one
inline constexpr const char* kLicenceFile = "TONA-LICENCE.txt";

LicenceInfo licence_of(const CatalogEntry& e);

// The rows a screen shows next to the size of a download: "Licence", "Text" and, with a condition, "Condition". No
// extra acceptance step follows: the confirmation of the download covers it (see licence.cpp).
std::vector<std::pair<std::string, std::string>> licence_rows(const LicenceInfo& l);

// The same as lines of plain text: "Licence: MIT", "Text: https://...", "Condition: ..."
std::vector<std::string> licence_lines(const LicenceInfo& l);

// What a download of `s` brings, with the licence of each: the chosen models and the drafter, only those with files
// still to fetch. Entries with the same licence name and link share a row.
struct DownloadLicence {
    std::string models;  // "Coder", "Coder, Ornith"
    LicenceInfo info;
};
std::vector<DownloadLicence> licences_to_download(const Settings& s, const std::string& models_dir);

// The model page on the hub: where a user accepts the terms of a gated repository
std::string hub_page(const std::string& base, const CatalogEntry& e);

// 401 (no or unknown token) and 403 (token without access) are the answers of a gated repository
bool is_gate_status(int status);

// What the user does when the hub refuses the download. Tona never accepts terms for the user.
std::string gated_message(const std::string& page, int status, bool token_given);

// Control characters other than newline and tab removed: the text comes from a server and is drawn in a terminal
std::string printable(const std::string& text);

// Fetches the LICENSE file of the pinned revision (LICENSE, LICENSE.md, LICENSE.txt) and writes kLicenceFile into
// `dir`; without a file there, the text from the recorded source (info.text_url: a licence such as MIT requires the
// notice to travel with copies), and without that the name and the link only. Never fails the download: a missing text
// is no error.
void store_licence(const CatalogEntry& e, const std::filesystem::path& dir, const ModelSource& src,
                   const LicenceInfo& info, const LineFn& out);

// What `tona licence <id>` prints: the stored file, else name and link with a hint that nothing is stored yet
std::string licence_text(const std::string& models_dir, const CatalogEntry& e);

}  // namespace tona::install
