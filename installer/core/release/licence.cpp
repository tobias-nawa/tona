// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "core/release/licence.h"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <sstream>
#include <string_view>

#include "core/release/model_fetch.h"
#include "core/space.h"
#include "offer/offer.h"
#include "update/fetch.h"

namespace fs = std::filesystem;

namespace tona::install {

namespace {

constexpr uint64_t kMaxLicenceBytes = uint64_t{256} * 1024;  // a licence is a few pages; more is not a licence text
constexpr int kLicenceSeconds = 30;

// "MIT (research/...)" -> "MIT": the catalog line carries its evidence in brackets
std::string name_of_catalog_line(const std::string& line) {
    const size_t paren = line.find(" (");
    const std::string name = paren == std::string::npos ? line : line.substr(0, paren);
    return name.empty() ? "not stated" : name;
}

std::string header_of(const LicenceInfo& l) {
    std::string t;
    for (const std::string& line : licence_lines(l)) t += line + "\n";
    return t;
}

std::string read_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// What the hub said to the requests for a licence text
struct Reply {
    bool answered = false;  // the server said something (also "no such file"); a network failure is tried again later
    bool gated = false;     // 401 or 403: the repository is gated, the download reports it
};

bool starts_with_icase(std::string_view text, std::string_view prefix) {
    if (text.size() < prefix.size()) return false;
    for (size_t i = 0; i < prefix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(text[i])) != std::tolower(static_cast<unsigned char>(prefix[i])))
            return false;
    }
    return true;
}

bool looks_like_html(std::string_view text) {
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    const std::string_view trimmed = text.substr(i);
    return starts_with_icase(trimmed, "<!doctype") || starts_with_icase(trimmed, "<html");
}

// One request for a licence text
std::string fetch_licence(const ModelSource& src, const std::string& url, const std::string& token, Reply& reply) {
    update::FetchRequest req{url, kMaxLicenceBytes, 0, kLicenceSeconds, 0, token};
    std::string body;
    const update::FetchResult r = update::fetch_text(src.fetch, req, body);
    reply.answered = reply.answered || r.ok || r.status != 0;
    reply.gated = reply.gated || is_gate_status(r.status);
    if (!r.ok || looks_like_html(body)) return "";
    return printable(body);
}

}  // namespace

LicenceInfo licence_of(const CatalogEntry& e) {
    if (const offer::ModelCard* c = offer::model_card(e.id); c && !c->license.name.empty())
        return {c->license.name, c->license.url, c->license.licence_note, c->license.text_url};
    LicenceInfo l{name_of_catalog_line(e.license), "https://huggingface.co/" + e.repo, "", ""};
    if (l.name == "not stated") l.note = "The publisher states no licence.";
    return l;
}

// No acceptance click of our own: the confirmation of the download is the user's decision, and the licences Tona
// offers (Apache-2.0, MIT, OpenMDW, Qwen Community, Gemma, Llama, NVIDIA Open Model, CC-BY-NC) need no separate click
// from the user; only a gated repository does, and that one is accepted by the user on the hub (gated_message).
std::vector<std::pair<std::string, std::string>> licence_rows(const LicenceInfo& l) {
    std::vector<std::pair<std::string, std::string>> rows = {{"License", l.name}, {"Text", l.url}};
    if (!l.note.empty()) rows.emplace_back("Condition", l.note);
    return rows;
}

std::vector<std::string> licence_lines(const LicenceInfo& l) {
    std::vector<std::string> lines;
    for (const auto& [k, v] : licence_rows(l)) {
        std::string line = k;
        line += ": ";
        line += v;
        lines.push_back(std::move(line));
    }
    return lines;
}

std::vector<DownloadLicence> licences_to_download(const Settings& s, const std::string& models_dir) {
    std::vector<std::string> ids = models_of(s);
    if (s.drafter != "none") ids.push_back(drafter_entry_id(s.drafter, s.model));
    std::vector<DownloadLicence> out;
    for (const std::string& id : ids) {
        const CatalogEntry* e = id.empty() ? nullptr : find_entry(id);
        if (!e || entry_split(id, models_dir).download == 0) continue;
        const offer::ModelCard* c = offer::model_card(id);
        const std::string name = c ? c->name : e->title;
        const LicenceInfo info = licence_of(*e);
        const auto same = std::ranges::find_if(
            out, [&](const DownloadLicence& d) { return d.info.name == info.name && d.info.url == info.url; });
        if (same != out.end())
            same->models += ", " + name;
        else
            out.push_back({name, info});
    }
    return out;
}

std::string hub_page(const std::string& base, const CatalogEntry& e) { return base + "/" + e.repo; }

bool is_gate_status(int status) { return status == 401 || status == 403; }

std::string gated_message(const std::string& page, int status, bool token_given) {
    std::string t = "Hugging Face refused the download (HTTP " + std::to_string(status) +
                    "): the repository is gated or private. Tona never accepts a licence for you. Open " + page +
                    ", read the terms and accept them there, signed in to your account. Then create an access token "
                    "at https://huggingface.co/settings/tokens, set it as HF_TOKEN and start the download again.";
    if (token_given)
        t += " The token you set was refused or has no access: check that it is valid and belongs to the account "
             "that accepted the terms.";
    return t;
}

std::string printable(const std::string& text) {
    std::string out;
    out.reserve(text.size());
    for (const char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (u >= 0x20 || c == '\n' || c == '\t') out += c;
    }
    return out;
}

void store_licence(const CatalogEntry& e, const fs::path& dir, const ModelSource& src, const LicenceInfo& info,
                   const LineFn& out) {
    const fs::path file = dir / kLicenceFile;
    std::error_code ec;
    if (fs::exists(file, ec)) return;
    std::string text;
    Reply reply;
    for (const char* name : {"LICENSE", "LICENSE.md", "LICENSE.txt"}) {
        text = fetch_licence(src, src.base + "/" + e.repo + "/resolve/" + e.revision + "/" + name, src.token, reply);
        if (!text.empty() || reply.gated) break;
    }
    // the recorded source of the rights holder, another origin than the hub: no token goes there
    if (text.empty() && !reply.gated && !info.text_url.empty()) text = fetch_licence(src, info.text_url, "", reply);
    if (text.empty() && (!reply.answered || reply.gated)) return;  // a gated repository: the download says so
    std::string content = header_of(info);
    content += text.empty()
                   ? "\nThe repository has no licence file at this revision. Read the licence at the link above.\n"
                   : "\n" + text + (text.ends_with('\n') ? "" : "\n");
    std::ofstream(file, std::ios::binary) << content;
    out(text.empty() ? "licence: link stored in " + file.string() : "licence: text stored in " + file.string());
}

std::string licence_text(const std::string& models_dir, const CatalogEntry& e) {
    const fs::path file = model_dir(models_dir, e) / kLicenceFile;
    std::error_code ec;
    if (fs::exists(file, ec)) return printable(read_file(file));
    return header_of(licence_of(e)) + "\nNo licence text is stored yet: the model is not downloaded.\n";
}

}  // namespace tona::install
