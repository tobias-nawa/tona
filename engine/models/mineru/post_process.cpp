// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Port of post_process/__init__.py, equation_block.py and json2markdown.py of mineru-vl-utils (OpenDataLab,
// Apache-2.0).
#include "models/mineru/post_process.h"

#include <algorithm>
#include <cctype>
#include <set>

#include "models/mineru/latex_fix.h"
#include "models/mineru/layout.h"
#include "models/mineru/otsl.h"

namespace tona::mineru {

namespace {

constexpr const char* kNonText = "[Non-Text]";

std::string strip(const std::string& s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

bool has_text(const Block& b) { return b.has_content && !b.content.empty(); }

// _cleanup_non_text_placeholder_blocks: a block the model answered "[Non-Text]" is dropped, except page headers and
// footers (their box stays, empty) and the types that keep their box
std::vector<Block> drop_placeholders(std::vector<Block> blocks) {
    static const std::set<std::string> kProtected = {"image", "chart",       "table",         "equation",
                                                     "list",  "image_block", "equation_block"};
    std::vector<Block> out;
    for (Block& b : blocks) {
        if (b.has_content && strip(b.content) == kNonText) {
            if (b.type == "header" || b.type == "footer") {
                b.content.clear();
            } else if (!kProtected.contains(b.type)) {
                continue;
            }
        }
        out.push_back(std::move(b));
    }
    return out;
}

// A "\tag{..}" at position i: where the braces open and close, or npos
struct TagSpan {
    size_t open = std::string::npos, close = std::string::npos;
};

TagSpan tag_at(const std::string& c, size_t i) {
    if (c.compare(i, 4, "\\tag") != 0) return {};
    size_t q = i + 4;
    while (q < c.size() && std::isspace(static_cast<unsigned char>(c[q]))) ++q;
    if (q >= c.size() || c[q] != '{') return {};
    return {q, c.find('}', q)};
}

size_t count_tags(const std::vector<std::string>& contents) {
    size_t tags = 0;
    for (const std::string& c : contents) {
        for (size_t p = c.find("\\tag"); p != std::string::npos; p = c.find("\\tag", p + 4)) {
            tags += tag_at(c, p).close != std::string::npos;
        }
    }
    return tags;
}

// \tag{x} to (x)
std::string tags_to_parentheses(const std::string& c) {
    std::string r;
    for (size_t i = 0; i < c.size();) {
        const TagSpan t = tag_at(c, i);
        if (t.close == std::string::npos) {
            r += c[i++];
            continue;
        }
        r += '(' + c.substr(t.open + 1, t.close - t.open - 1) + ')';
        i = t.close + 1;
    }
    return r;
}

// Only one \tag fits into a LaTeX array: with more, every tag becomes (..)
std::string combine_equations(const std::vector<std::string>& contents) {
    const bool several_tags = count_tags(contents) > 1;
    std::string out = "\\begin{array}{l} ";
    for (const std::string& c : contents) {
        out += several_tags ? tags_to_parentheses(c) : c;
        out += " \\\\ ";
    }
    return out + "\\end{array}";
}

// do_handle_equation_block: an equation_block that covers several equations replaces them by one equation
std::vector<Block> merge_equation_blocks(std::vector<Block> blocks) {
    std::vector<std::vector<size_t>> spans(blocks.size());
    std::set<size_t> absorbed;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (blocks[i].type != "equation_block") continue;
        for (size_t j = 0; j < blocks.size(); ++j) {
            if (blocks[j].type == "equation" && cover_ratio(blocks[j].bbox, blocks[i].bbox) > 0.9)
                spans[i].push_back(j);
        }
        if (spans[i].size() > 1) absorbed.insert(spans[i].begin(), spans[i].end());
    }
    std::vector<Block> out;
    for (size_t i = 0; i < blocks.size(); ++i) {
        if (absorbed.contains(i)) continue;
        if (blocks[i].type == "equation_block") {
            if (spans[i].size() <= 1) continue;
            std::vector<std::string> contents;
            for (const size_t j : spans[i]) contents.push_back(blocks[j].content);
            Block eq = blocks[i];
            eq.type = "equation";
            eq.has_content = true;
            eq.content = combine_equations(contents);
            out.push_back(std::move(eq));
            continue;
        }
        out.push_back(std::move(blocks[i]));
    }
    return out;
}

bool has_cjk(const std::string& s) {
    for (size_t i = 0; i + 2 < s.size();) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c >= 0xE0 && c < 0xF0) {
            const unsigned cp = (c & 0x0Fu) << 12 | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6 |
                                (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
            if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) return true;
            i += 3;
        } else {
            ++i;
        }
    }
    return false;
}

// \[ ... \] around the LaTeX of an equation
void add_equation_brackets(Block& b) {
    std::string c = strip(b.content);
    if (!c.starts_with("\\[")) c.insert(0, "\\[\n");
    if (!c.ends_with("\\]")) c += "\n\\]";
    b.content = std::move(c);
}

}  // namespace

std::vector<Block> post_process(std::vector<Block> blocks) {
    for (Block& b : blocks) {
        if (b.type == "table" && has_text(b)) b.content = otsl_to_html(b.content);
        if (b.type == "list_item") {
            b.type = "text";
            b.merge_prev = false;
        }
    }
    blocks = drop_placeholders(std::move(blocks));
    for (Block& b : blocks) {
        if (b.type == "equation" && has_text(b)) b.content = fix_equation(b.content);
        if (b.type == "text" && has_text(b)) b.content = fix_text_formulas(b.content);
    }
    blocks = merge_equation_blocks(std::move(blocks));
    std::vector<Block> out;
    for (Block& b : blocks) {
        if (b.type == "equation_block") continue;
        if (b.type == "equation" && has_text(b)) add_equation_brackets(b);
        out.push_back(std::move(b));
    }
    return out;
}

std::string render_markdown(const std::vector<Block>& blocks) {
    std::vector<std::string> parts;
    long last_text = -1;
    for (const Block& b : blocks) {
        if (!has_text(b)) continue;
        std::string content = b.type == "table" ? html_table_to_markdown(b.content) : b.content;
        if (content.empty()) continue;
        if (b.merge_prev && last_text >= 0) {
            parts[static_cast<size_t>(last_text)] += (has_cjk(content) ? "" : " ") + content;
            continue;
        }
        parts.push_back(std::move(content));
        if (b.type == "text") last_text = static_cast<long>(parts.size()) - 1;
    }
    std::string out;
    for (size_t i = 0; i < parts.size(); ++i) out += (i ? "\n\n" : "") + parts[i];
    return out;
}

}  // namespace tona::mineru
