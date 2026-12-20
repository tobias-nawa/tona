// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The join of a table that continues on the next page, against data/contracts/vectors/ocr_table_join.json (the same
// cases app/internal/documents/ocr_table_join_test.go reads), and the joined Markdown of two pages.
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "client/commands/ocr_table_join.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using namespace tona::client;
using nlohmann::json;

namespace {

std::string g_vectors;

std::string type_of(const json& b) { return b.value("type", std::string()); }

std::vector<std::string> types_left(const json& blocks) {
    std::vector<std::string> out;
    for (const json& b : blocks)
        if (type_of(b) != "page_number") out.push_back(type_of(b));
    return out;
}

// The rows of the last table of a page: the texts of its cells
std::vector<std::vector<std::string>> last_table_rows(const json& blocks) {
    for (size_t i = blocks.size(); i-- > 0;)
        if (type_of(blocks[i]) == "table") return parse_html_table(blocks[i]["content"].get<std::string>()).rows;
    return {};
}

void check_case(const json& c) {
    json prev = c["pages"][0];
    json cur = c["pages"][1];
    const json& want = c["expected"];
    const TableJoin join = join_continued_table(prev, cur);
    const std::string name = c["name"].get<std::string>();
    if (join.joined != want["joined"].get<bool>()) std::fprintf(stderr, "case %s: joined mismatch\n", name.c_str());
    EXPECT(join.joined == want["joined"].get<bool>());
    const auto rows = last_table_rows(prev);
    const auto want_rows = want["first_page_table_rows"].get<std::vector<std::vector<std::string>>>();
    if (rows != want_rows) std::fprintf(stderr, "case %s: rows mismatch\n", name.c_str());
    EXPECT(rows == want_rows);
    const auto types = types_left(cur);
    if (types != want["second_page_types"].get<std::vector<std::string>>())
        std::fprintf(stderr, "case %s: types mismatch\n", name.c_str());
    EXPECT(types == want["second_page_types"].get<std::vector<std::string>>());
}

void test_vectors() {
    std::ifstream in(g_vectors + "/ocr_table_join.json");
    std::stringstream buf;
    buf << in.rdbuf();
    const json file = json::parse(buf.str(), nullptr, false);
    EXPECT(file.is_object() && file["cases"].is_array() && file["cases"].size() >= 9);
    for (const json& c : file["cases"]) check_case(c);
}

void test_joined_markdown() {
    std::string first = "# Parts list\n\n| Item | Qty |\n| --- | --- |\n| Bolt | 10 |\n\nCompany";
    std::string second = "Company\n\n| Item | Qty |\n| --- | --- |\n| Screw | 5 |\n\nTotal on the next page.";
    const std::string joined = "| Item | Qty |\n| --- | --- |\n| Bolt | 10 |\n| Screw | 5 |";
    join_markdown_tables(first, second, joined);
    EXPECT(first == "# Parts list\n\n" + joined + "\n\nCompany");
    EXPECT(second == "Company\n\nTotal on the next page.");
    std::string plain = "Only text";
    std::string other = "| a |\n";
    join_markdown_tables(plain, other, joined);
    EXPECT(plain == "Only text" && other == "| a |\n");
}

void test_pipe_table_of_join() {
    json prev =
        json::array({{{"type", "table"},
                      {"bbox", {0.1, 0.2, 0.9, 0.9}},
                      {"content", "<table><tr><th>A | B</th><th>C</th></tr><tr><td>1</td><td>2</td></tr></table>"}}});
    json cur = json::array(
        {{{"type", "table"},
          {"bbox", {0.1, 0.05, 0.9, 0.3}},
          {"content", "<table><tr><th>a | b</th><th>c</th></tr><tr><td>3</td><td>4 &amp; 5</td></tr></table>"}}});
    const TableJoin join = join_continued_table(prev, cur);
    EXPECT(join.joined && cur.empty());
    EXPECT(join.joined_pipe_table == "| A \\| B | C |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 & 5 |");
}

}  // namespace

int main(int argc, char** argv) {
    g_vectors = argc > 1 ? argv[1] : ".";
    return tona::test::run("client_ocr_join", [] {
        test_vectors();
        test_joined_markdown();
        test_pipe_table_of_join();
    });
}
