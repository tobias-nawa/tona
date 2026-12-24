// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "context/tool_digest.h"

#include <algorithm>
#include <string>
#include <unordered_set>
#include <vector>

#include "base/json_safe.h"
#include "context/text.h"

namespace tona::context {

namespace {

constexpr size_t kMaxDiffFiles = 10;
constexpr size_t kMaxFailureLines = 6;
constexpr size_t kMaxFailureLineChars = 140;
constexpr size_t kMaxJsonKeys = 8;
constexpr size_t kMaxPreviewChars = 100;

std::string omit_header(std::string_view label, size_t orig_chars) {
    return "[output omitted: " + std::string(label) + ", " + std::to_string(orig_chars) + " chars]";
}

std::string strip_diff_prefix(std::string_view path) {
    std::string t = trim(path);
    const size_t tab = t.find('\t');
    if (tab != std::string::npos) t.resize(tab);
    if (t.starts_with("a/") || t.starts_with("b/")) return t.substr(2);
    return t;
}

bool is_unified_diff(std::string_view content) {
    if (content.contains("diff --git ")) return true;
    return content.contains("\n--- ") && content.contains("\n+++ ") && content.contains("\n@@ ");
}

std::string extract_git_diff_path(std::string_view line) {
    const size_t pos = line.find(" b/");
    if (pos == std::string_view::npos) return "";
    return strip_diff_prefix(line.substr(pos + 1));
}

struct DiffStats {
    std::vector<std::string> files;
    size_t hunks = 0;
    size_t added = 0;
    size_t removed = 0;
};

void record_diff_file(DiffStats& st, std::unordered_set<std::string>& seen, std::string path) {
    if (path.empty() || path == "/dev/null" || !seen.insert(path).second) return;
    st.files.push_back(std::move(path));
}

DiffStats scan_diff_stats(std::string_view content) {
    DiffStats st;
    std::unordered_set<std::string> seen;
    for (const auto& line : split_lines(content)) {
        if (line.starts_with("diff --git ")) {
            record_diff_file(st, seen, extract_git_diff_path(line));
        } else if (line.starts_with("+++ ")) {
            record_diff_file(st, seen, strip_diff_prefix(std::string_view(line).substr(4)));
        } else if (line.starts_with("@@ ")) {
            st.hunks++;
        } else if (line.starts_with('+') && !line.starts_with("+++")) {
            st.added++;
        } else if (line.starts_with('-') && !line.starts_with("---")) {
            st.removed++;
        }
    }
    return st;
}

std::string summarize_diff(std::string_view header, std::string_view content) {
    const DiffStats st = scan_diff_stats(content);
    std::string out(header);
    out += "\nDiff: " + std::to_string(st.files.size()) + (st.files.size() == 1 ? " file" : " files");
    out += " (+" + std::to_string(st.added) + "/-" + std::to_string(st.removed);
    out += ", " + std::to_string(st.hunks) + (st.hunks == 1 ? " hunk)" : " hunks)");
    if (!st.files.empty()) {
        out += ": ";
        const size_t shown = std::min(st.files.size(), kMaxDiffFiles);
        for (size_t i = 0; i < shown; i++) {
            if (i > 0) out += ", ";
            out += st.files[i];
        }
        if (st.files.size() > shown) out += ", +" + std::to_string(st.files.size() - shown) + " more";
    }
    return out;
}

bool is_passing_line(std::string_view low) {
    return low.starts_with("ok ") || low.starts_with("pass ") || low.starts_with("passed ") ||
           (low.contains(" passed") && !low.contains("failed") && !low.contains("error"));
}

bool is_failure_line(std::string_view line) {
    const std::string low = to_lower(line);
    if (is_passing_line(low)) return false;
    static constexpr const char* kCues[] = {
        "failed ",
        "failed:",
        "fail:",
        "fail ",
        "assertionerror",
        "error:",
        "fatal error:",
        "panic:",
        "check failed",
        "undefined reference",
        "traceback (most recent",
        "segmentation fault",
        "--- fail:",
    };
    for (const char* cue : kCues) {
        if (low.contains(cue)) return true;
    }
    return false;
}

std::string summarize_failures(std::string_view header, std::string_view content) {
    const auto lines = split_lines(content);
    std::vector<std::string> kept;
    std::unordered_set<std::string> seen;
    size_t total_fail = 0;
    for (const auto& raw : lines) {
        const std::string t = trim(raw);
        if (t.size() < 4 || !is_failure_line(t)) continue;
        total_fail++;
        std::string clipped = clip(t, kMaxFailureLineChars);
        if (kept.size() < kMaxFailureLines && seen.insert(clipped).second) kept.push_back(std::move(clipped));
    }
    if (total_fail == 0) return "";
    std::string out(header);
    out += "\nFailures (" + std::to_string(total_fail) + " of " + std::to_string(lines.size()) + " lines):";
    for (const auto& line : kept) out += "\n- " + line;
    if (total_fail > kept.size()) out += "\n- (+" + std::to_string(total_fail - kept.size()) + " more)";
    return out;
}

std::string format_key_list(const json& obj, size_t limit) {
    std::string out;
    size_t count = 0;
    for (const auto& [k, _] : obj.items()) {
        if (count >= limit) break;
        if (count > 0) out += ", ";
        out += clip(k, 32);
        count++;
    }
    if (obj.size() > count) out += ", +" + std::to_string(obj.size() - count) + " more";
    return out;
}

std::string summarize_json(std::string_view header, std::string_view content) {
    const std::string trimmed = trim(content);
    if (trimmed.empty() || (trimmed.front() != '{' && trimmed.front() != '[')) return "";
    const json parsed = tona::safe_json_parse<json>(trimmed);
    if (parsed.is_discarded()) return "";

    std::string out(header);
    if (parsed.is_object()) {
        out += "\nJSON object (" + std::to_string(parsed.size()) + (parsed.size() == 1 ? " key)" : " keys)");
        if (!parsed.empty()) out += ": " + format_key_list(parsed, kMaxJsonKeys);
        return out;
    }
    if (parsed.is_array()) {
        out += "\nJSON array (" + std::to_string(parsed.size()) + (parsed.size() == 1 ? " item" : " items");
        if (!parsed.empty() && parsed.front().is_object() && !parsed.front().empty()) {
            out += ", keys: " + format_key_list(parsed.front(), kMaxJsonKeys);
        }
        out += ')';
        return out;
    }
    return "";
}

std::string summarize_generic(std::string_view header, std::string_view content) {
    const size_t newlines = static_cast<size_t>(std::count(content.begin(), content.end(), '\n'));
    if (newlines == 0) return std::string(header);

    std::string first_line;
    size_t pos = 0;
    while (pos < content.size()) {
        size_t end = content.find('\n', pos);
        if (end == std::string_view::npos) end = content.size();
        first_line = trim(content.substr(pos, end - pos));
        if (!first_line.empty()) break;
        pos = end + 1;
    }
    std::string out(header);
    out += "\nPreview (" + std::to_string(newlines + 1) + " lines)";
    if (!first_line.empty()) out += ": " + clip(first_line, kMaxPreviewChars);
    return out;
}

}  // namespace

bool looks_like_error(std::string_view content) {
    const std::string head = to_lower(content.substr(0, 64));
    if (head.starts_with("error") || head.starts_with("exit code ") || head.starts_with("traceback")) {
        return !head.starts_with("exit code 0");
    }
    for (const auto& line : split_lines(content)) {
        if (is_failure_line(line)) return true;
    }
    return false;
}

std::string compress_tool_output(std::string_view label, std::string_view content) {
    const std::string header = omit_header(label, content.size());
    if (is_unified_diff(content)) return summarize_diff(header, content);
    if (std::string fail = summarize_failures(header, content); !fail.empty()) return fail;
    if (std::string js = summarize_json(header, content); !js.empty()) return js;
    return summarize_generic(header, content);
}

}  // namespace tona::context
