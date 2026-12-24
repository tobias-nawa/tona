// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unit tests for the deterministic DocLang XML + OTSL parser: German invoices, tax notices, handwriting, merged table
// cells (<fcel>/<ched>/<rhed>/<srow>/<ecel>/<lcel>/<ucel>/<xcel>/<nl>), [0, 1] bbox normalization, JSON serialization,
// and malformed/truncated XML recovery.
#include <cmath>
#include <string>

#include "models/granite_docling/doclang.h"
#include "testing/test_support.h"
#include "third_party/nlohmann/json.hpp"

using tona::doclang::DocPage;
using tona::doclang::docpage_to_json;
using tona::doclang::parse_doclang;

namespace {

bool close_to(float a, float b) { return std::fabs(a - b) < 1e-4f; }

void test_german_invoice_v2_tags() {
    const std::string xml =
        R"(<doclang version="1.0.0">)"
        R"(<page_header><location value="32"/><location value="16"/><location value="480"/><location value="40"/>)"
        R"(Müller &amp; Söhne GmbH · Musterstraße 12 · 80331 München</page_header>)"
        R"(<heading level="1"><location value="32"/><location value="64"/><location value="384"/><location value="96"/>)"
        R"(Rechnung Nr. 2026-0412</heading>)"
        R"(<text><location value="32"/><location value="112"/><location value="480"/><location value="144"/>)"
        R"(Rechnungsdatum: 07.12.2026<br/>IBAN: DE89 3704 0044 0532 0130 00</text>)"
        R"(<floating_group class="table"><table>)"
        R"(<location value="32"/><location value="160"/><location value="480"/><location value="320"/>)"
        R"(<otsl>)"
        R"(<ched/>Position<ched/>Menge<ched/>Einzelpreis<ched/>Gesamt<nl/>)"
        R"(<fcel/>Steuerberatung Q4<fcel/>2<fcel/>120,00 €<fcel/>240,00 €<nl/>)"
        R"(<fcel/>Auslagen &lt;pauschal&gt;<fcel/>1<fcel/>19,50 €<fcel/>19,50 €<nl/>)"
        R"(</otsl>)"
        R"(<caption><location value="32"/><location value="324"/><location value="300"/><location value="340"/>)"
        R"(Tabelle 1: Leistungsübersicht</caption>)"
        R"(</table></floating_group>)"
        R"(<page_footer><location value="32"/><location value="480"/><location value="480"/><location value="504"/>)"
        R"(Seite 1 von 1</page_footer>)"
        R"(</doclang>)";

    const DocPage page = parse_doclang(xml);
    EXPECT(!page.truncated);
    EXPECT(page.blocks.size() == 6);
    EXPECT(page.blocks[0].type == "page_header");
    EXPECT(page.blocks[0].text.contains("Müller & Söhne GmbH"));
    EXPECT(page.blocks[1].type == "heading");
    EXPECT(page.blocks[1].level == 1);
    EXPECT(page.blocks[1].text == "Rechnung Nr. 2026-0412");
    EXPECT(close_to(page.blocks[1].bbox.x0, 32.0f / 512.0f));
    EXPECT(close_to(page.blocks[1].bbox.y0, 64.0f / 512.0f));
    EXPECT(close_to(page.blocks[1].bbox.x1, 384.0f / 512.0f));
    EXPECT(close_to(page.blocks[1].bbox.y1, 96.0f / 512.0f));
    EXPECT(page.blocks[2].type == "paragraph");
    EXPECT(page.blocks[2].text.contains("07.12.2026\nIBAN:"));

    // Nested caption closes before </table>, so caption is emitted right before the parent table block.
    const auto& caption = page.blocks[3];
    const auto& table = page.blocks[4];
    EXPECT(caption.type == "caption");
    EXPECT(caption.text == "Tabelle 1: Leistungsübersicht");
    EXPECT(table.type == "table");
    EXPECT(table.rows.size() == 3);
    EXPECT(table.rows[0].size() == 4);
    EXPECT(table.rows[0][0] == "Position");
    EXPECT(table.rows[1][3] == "240,00 €");
    EXPECT(table.rows[2][0] == "Auslagen <pauschal>");
    EXPECT(table.cells[0].is_header);
    EXPECT(!table.cells[4].is_header);
    EXPECT(page.blocks[5].type == "page_footer");
    EXPECT(page.blocks[5].text == "Seite 1 von 1");

    const std::string js = docpage_to_json(page);
    const auto parsed = nlohmann::json::parse(js);
    EXPECT(parsed["truncated"] == false);
    EXPECT(parsed["blocks"].size() == 6);
    EXPECT(parsed["blocks"][1]["type"] == "heading");
    EXPECT(parsed["blocks"][1]["level"] == 1);
    EXPECT(parsed["blocks"][4]["rows"].size() == 3);
    EXPECT(parsed["blocks"][4]["cells"].size() == 12);
}

void test_tax_notice_handwriting_and_lists() {
    const std::string xml =
        R"(<doclang>)"
        R"(<section_header_level_2><loc_40><loc_50><loc_440><loc_80>Einkommensteuerbescheid 2025</section_header_level_2>)"
        R"(<list ordered="false">)"
        R"(<list_text><loc_40><loc_100><loc_460><loc_120><checkbox selected="true"/>Festsetzung geprüft</list_text>)"
        R"(<list_text><loc_40><loc_124><loc_460><loc_144><checkbox selected="false"/>Einspruch eingelegt</list_text>)"
        R"(</list>)"
        R"(<text><loc_40><loc_160><loc_460><loc_190>Vermerk: <handwriting>Bezahlt am 05.12.</handwriting></text>)"
        R"(<handwriting><loc_300><loc_400><loc_470><loc_450>gez. K. Weber</handwriting>)"
        R"(<footnote><loc_40><loc_460><loc_460><loc_490>Steuer-ID: 12 345 678 901</footnote>)"
        R"(</doclang>)";

    const DocPage page = parse_doclang(xml);
    EXPECT(!page.truncated && page.blocks.size() == 6);
    EXPECT(page.blocks[0].type == "heading" && page.blocks[0].level == 2);
    EXPECT(page.blocks[1].type == "list_item" && page.blocks[1].text == "[x] Festsetzung geprüft");
    EXPECT(page.blocks[2].type == "list_item" && page.blocks[2].text == "[ ] Einspruch eingelegt");
    EXPECT(page.blocks[3].type == "paragraph" && page.blocks[3].has_handwriting &&
           page.blocks[3].text == "Vermerk: Bezahlt am 05.12.");
    EXPECT(page.blocks[4].type == "handwriting" && page.blocks[4].has_handwriting &&
           page.blocks[4].text == "gez. K. Weber");
    EXPECT(page.blocks[5].type == "footnote");

    const auto parsed = nlohmann::json::parse(docpage_to_json(page));
    EXPECT(parsed["blocks"][3]["handwriting"] == true && parsed["blocks"][4]["handwriting"] == true);
}

void test_otsl_merged_cells() {
    // Table with horizontal span (<lcel>), vertical span (<ucel>), 2D span (<xcel>), row header (<rhed>), empty
    // (<ecel>)
    const std::string xml = R"(<doclang><otsl><loc_0><loc_0><loc_512><loc_256>)"
                            R"(<ched>Kategorie<ched>Summen<lcel><nl>)"
                            R"(<rhed>Steuer<fcel>100 EUR<fcel>150 EUR<nl>)"
                            R"(<ucel><fcel>200 EUR<ecel><nl>)"
                            R"(<srow>Abschnitt B<lcel><lcel><nl>)"
                            R"(<fcel>Block<lcel><fcel>A<nl>)"
                            R"(<ucel><xcel><fcel>B<nl>)"
                            R"(</otsl></doclang>)";

    const DocPage page = parse_doclang(xml);
    EXPECT(!page.truncated && page.blocks.size() == 1);
    const auto& tbl = page.blocks[0];
    EXPECT(tbl.type == "table" && tbl.rows.size() == 6 && tbl.rows[0].size() == 3);
    EXPECT(close_to(tbl.bbox.x0, 0.0f) && close_to(tbl.bbox.x1, 1.0f) && close_to(tbl.bbox.y1, 0.5f));

    // Row 0: "Summen" spans cols 1..2 (col_span == 2, row_span == 1)
    EXPECT(tbl.cells[1].text == "Summen" && tbl.cells[1].col_span == 2 && tbl.cells[1].row_span == 1);
    // Row 1: "Steuer" is row header spanning rows 1..2 (row_span == 2)
    EXPECT(tbl.cells[2].text == "Steuer" && tbl.cells[2].is_row_header && tbl.cells[2].row_span == 2);
    // Row 3: "Abschnitt B" is section row spanning 3 cols
    EXPECT(tbl.cells[7].text == "Abschnitt B" && tbl.cells[7].is_section_row && tbl.cells[7].col_span == 3);
    // Row 4..5: "Block" at (4,0) merged via <lcel> at (4,1), <ucel> at (5,0), <xcel> at (5,1) -> 2x2 span!
    EXPECT(tbl.cells[8].text == "Block" && tbl.cells[8].row_span == 2 && tbl.cells[8].col_span == 2);
    EXPECT(tbl.rows[5][2] == "B");
}

void test_bbox_normalization_and_clamping() {
    // Reversed coordinates (x1 < x0) and out-of-range values (-20, 700) must clamp to [0, 1] and normalize order.
    const std::string xml = R"(<doclang><text><loc_600><loc_-10><loc_256><loc_512>Randfall</text></doclang>)";
    const DocPage page = parse_doclang(xml, 512.0f);
    EXPECT(!page.truncated && page.blocks.size() == 1 && page.blocks[0].bbox.valid);
    EXPECT(close_to(page.blocks[0].bbox.x0, 0.5f) && close_to(page.blocks[0].bbox.x1, 1.0f));
    EXPECT(close_to(page.blocks[0].bbox.y0, 0.0f) && close_to(page.blocks[0].bbox.y1, 1.0f));
}

void test_malformed_and_truncated_recovery() {
    // 1. Cut off mid-text and mid-tag without closing tags
    const DocPage p1 = parse_doclang(R"(<doclang><text><loc_10><loc_20><loc_200><loc_40>Unvollständiger Satz <loc_12)");
    EXPECT(p1.truncated);
    EXPECT(p1.blocks.size() == 1);
    EXPECT(p1.blocks[0].text == "Unvollständiger Satz");
    EXPECT(p1.blocks[0].bbox.valid);

    // 2. Truncated OTSL table mid-row with stray <lcel>/<ucel>/<xcel> at origin
    const DocPage p2 = parse_doclang(R"(<doclang><otsl><lcel><ucel><xcel><nl><fcel>A<fcel>B<nl><fcel>Teilwert)");
    EXPECT(p2.truncated);
    EXPECT(p2.blocks.size() == 1);
    EXPECT(p2.blocks[0].type == "table");
    EXPECT(p2.blocks[0].rows.size() == 3);
    EXPECT(p2.blocks[0].rows[2][0] == "Teilwert");

    // 3. Missing close tag between sibling blocks + stray close tags + JSON control chars
    const DocPage p3 =
        parse_doclang("<doclang><text>Erster \"Absatz\"\\pfad\t\x01<text>Zweiter Absatz</bogus></doclang>");
    EXPECT(p3.truncated);
    EXPECT(p3.blocks.size() == 2);
    EXPECT(p3.blocks[0].text.contains("Erster \"Absatz\"\\pfad"));
    EXPECT(p3.blocks[1].text == "Zweiter Absatz");
    const auto j3 = nlohmann::json::parse(docpage_to_json(p3));
    EXPECT(j3["truncated"] == true);
    EXPECT(j3["blocks"].size() == 2);

    // 4. Empty document, bare OTSL, entities, single/unquoted attrs, and unclosed inner caption
    const DocPage p4 = parse_doclang("<doclang></doclang>");
    EXPECT(!p4.truncated);
    EXPECT(p4.blocks.empty());
    const DocPage p5 = parse_doclang("");
    EXPECT(!p5.truncated);
    EXPECT(p5.blocks.empty());
    const DocPage p6 = parse_doclang("<fcel/>Solo");
    EXPECT(p6.truncated);
    EXPECT(p6.blocks.size() == 1);
    EXPECT(p6.blocks[0].rows[0][0] == "Solo");
    const DocPage p7 = parse_doclang(
        "<doclang><heading level=3><location value='64'/><location value='0'/>"
        "<location value='256'/><location value='128'/>&quot;A&apos;s&quot; &foo; &</heading>"
        "<table><otsl><fcel/>X<nl/></otsl><caption>Unclosed</table></doclang>");
    EXPECT(p7.truncated);
    EXPECT(p7.blocks.size() == 3);
    EXPECT(p7.blocks[0].level == 3);
    EXPECT(p7.blocks[0].text == "\"A's\" &foo; &");
    EXPECT(p7.blocks[1].type == "caption");
    EXPECT(p7.blocks[2].type == "table");
}

void test_otsl_quadratic_oom_bounds() {
    // Adversarial payload: 16,000 <fcel> + 16,000 <nl> + <fcel> previously allocated ~256M strings (~8 GB).
    std::string xml = "<doclang><otsl>";
    xml.reserve(16000 * 10 + 64);
    for (int i = 0; i < 16000; ++i) xml += "<fcel>";
    for (int i = 0; i < 16000; ++i) xml += "<nl>";
    xml += "<fcel>end</otsl></doclang>";

    const DocPage page = parse_doclang(xml);
    EXPECT(page.truncated);
    EXPECT(page.blocks.size() == 1);
    const auto& tbl = page.blocks[0];
    EXPECT(tbl.type == "table");
    EXPECT(tbl.rows.size() == 2);
    EXPECT(tbl.rows[0].size() == 256);
    EXPECT(tbl.rows[1][0] == "end");
    EXPECT(tbl.rows.size() * tbl.rows[0].size() <= 65536);

    // Row cap: > 4096 single-column rows are bounded to 4096 rows and mark truncated.
    std::string tall = "<doclang><otsl>";
    for (int i = 0; i < 4200; ++i) tall += "<fcel>x<nl>";
    tall += "</otsl></doclang>";
    const DocPage tall_page = parse_doclang(tall);
    EXPECT(tall_page.truncated && tall_page.blocks.size() == 1);
    EXPECT(tall_page.blocks[0].rows.size() == 4096 && tall_page.blocks[0].rows[0].size() == 1);

    // Total rectangular cell budget: 300 rows x 256 cols caps at 256 rows x 256 cols = 65536 cells.
    std::string wide_tall = "<doclang><otsl>";
    std::string one_row;
    for (int c = 0; c < 256; ++c) one_row += "<fcel>";
    one_row += "<nl>";
    for (int r = 0; r < 300; ++r) wide_tall += one_row;
    wide_tall += "</otsl></doclang>";
    const DocPage grid_page = parse_doclang(wide_tall);
    EXPECT(grid_page.truncated && grid_page.blocks.size() == 1);
    EXPECT(grid_page.blocks[0].rows.size() == 256 && grid_page.blocks[0].rows[0].size() == 256);
}

}  // namespace

int main() {
    return tona::test::run("test_doclang", [] {
        test_german_invoice_v2_tags();
        test_tax_notice_handwriting_and_lists();
        test_otsl_merged_cells();
        test_bbox_normalization_and_clamping();
        test_malformed_and_truncated_recovery();
        test_otsl_quadratic_oom_bounds();
    });
}
