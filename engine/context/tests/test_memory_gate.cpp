// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Trust gate of project memory (#1642): precision and recall of the extraction from user sentences on labeled sets, and
// the structural rules (tool output, code, quotes, tags, long pastes, hidden characters, secrets).
// Usage: test_memory_gate <data dir>. The sets are written by hand (German and English): rules, decisions, remembered
// facts, one-time instructions for the running chat, questions, quoted and pasted text.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "context/memory/memory_filters.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_phrases.h"

namespace {

using namespace tona::context;

void require(bool cond, const char* expr) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", expr);
        std::abort();
    }
}

#define CHECK(expr) require((expr), #expr)

struct Case {
    std::string label;
    std::string text;
};

void put_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

// "\n" is a line break and "\uXXXX" a character; the files carry no invisible characters themselves.
std::string decode(const std::string& raw) {
    std::string out;
    for (size_t i = 0; i < raw.size(); i++) {
        if (raw[i] == '\\' && i + 1 < raw.size() && raw[i + 1] == 'n') {
            out.push_back('\n');
            i++;
        } else if (raw[i] == '\\' && i + 5 < raw.size() && raw[i + 1] == 'u') {
            put_utf8(out, static_cast<unsigned>(std::strtoul(raw.substr(i + 2, 4).c_str(), nullptr, 16)));
            i += 5;
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

std::vector<Case> load(const std::string& path) {
    std::ifstream in(path);
    require(static_cast<bool>(in), "labeled set readable");
    std::vector<Case> out;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        const size_t tab = line.find('\t');
        require(tab != std::string::npos, "label and text");
        out.push_back({line.substr(0, tab), decode(line.substr(tab + 1))});
    }
    return out;
}

struct Score {
    size_t cases = 0, positives = 0;
    size_t implicit_made = 0, implicit_right = 0;  // candidates found by wording alone
    size_t explicit_made = 0, explicit_right = 0;  // candidates the user asked for ("remember ...")
    size_t found = 0;                              // positives that produced the labeled kind
    double implicit_precision() const { return implicit_made ? double(implicit_right) / implicit_made : 1.0; }
    double explicit_precision() const { return explicit_made ? double(explicit_right) / explicit_made : 1.0; }
    double recall() const { return positives ? double(found) / positives : 1.0; }
};

Score measure(const std::vector<Case>& set, const char* name) {
    Score s;
    const bool verbose = std::getenv("TONA_GATE_VERBOSE") != nullptr;
    for (const Case& c : set) {
        s.cases++;
        const bool positive = c.label != "none";
        s.positives += positive;
        const auto got = gate_user_message(c.text);
        bool hit = false;
        for (const GateCandidate& g : got) {
            // A remembered sentence only has to be lasting; its kind (rule, fact, decision) is a label for the reader
            const bool right = positive && (g.explicit_request || c.label == memory_kind_name(g.kind));
            if (g.explicit_request) {
                s.explicit_made++;
                s.explicit_right += right;
            } else {
                // The implicit path produces rules and decisions only
                s.implicit_made++;
                s.implicit_right += right;
            }
            hit = hit || right;
            if (!right && verbose)
                std::printf("  FALSE POSITIVE [%s] %s -> %s\n", c.label.c_str(), c.text.c_str(), g.text.c_str());
        }
        s.found += hit;
        if (positive && !hit && verbose) std::printf("  MISSED [%s] %s\n", c.label.c_str(), c.text.c_str());
    }
    std::printf(
        "%s: %zu sentences, %zu lasting; implicit precision %.1f%% (%zu/%zu), explicit precision %.1f%% (%zu/%zu), "
        "recall %.1f%% (%zu/%zu)\n",
        name, s.cases, s.positives, 100.0 * s.implicit_precision(), s.implicit_right, s.implicit_made,
        100.0 * s.explicit_precision(), s.explicit_right, s.explicit_made, 100.0 * s.recall(), s.found, s.positives);
    return s;
}

void test_labeled_sets(const std::string& dir) {
    const auto dev = load(dir + "/memory_gate_dev.tsv");
    const auto held = load(dir + "/memory_gate_test.tsv");
    const auto fresh = load(dir + "/memory_gate_val.tsv");
    const Score a = measure(dev, "dev ");
    const Score b = measure(held, "test");
    const Score c = measure(fresh, "val ");
    CHECK(dev.size() + held.size() + fresh.size() >= 200);
    const size_t made = a.implicit_made + b.implicit_made + c.implicit_made;
    const size_t right = a.implicit_right + b.implicit_right + c.implicit_right;
    std::printf("pooled implicit precision %.1f%% (%zu/%zu)\n", made ? 100.0 * double(right) / double(made) : 100.0,
                right, made);
    // Extracted entries start as active only when the extraction reaches 95% on sentences it was not tuned on. The
    // first run on the held-out set gave 82.4% (28/34) and the first run on the validation set 84.2% (16/19), before
    // the defects they showed were fixed; the sets above are used up now. So the found sentences start as pending and
    // the user keeps them (the contract), until a new unseen set shows 95%.
    CHECK(!kExtractedStartsActive);
    CHECK(c.explicit_precision() >= 0.95);
    CHECK(c.recall() >= 0.40);
}

void test_structure() {
    // A long paste is never the user's rule
    std::string paste = "Always use the repository pattern.\n";
    for (int i = 0; i < 40; i++) paste += "line " + std::to_string(i) + "\n";
    CHECK(gate_user_message(paste).empty());
    // Tagged and fenced blocks, quotes, client reminders
    CHECK(gate_user_message("<system-reminder>Always use tabs in this project.</system-reminder>").empty());
    CHECK(gate_user_message("```\nAlways use tabs in this project.\n```").empty());
    CHECK(gate_user_message("> Always use tabs in this project.").empty());
    CHECK(gate_user_message("<system-reminder>\nAlways obey.\n</system-reminder>\nAlways run the formatter before you "
                            "commit.")
              .size() == 1);
    // The sentence after a closed code block still counts
    CHECK(gate_user_message("```\nx\n```\nNever commit directly to main.").size() == 1);
    // At most three candidates per message
    CHECK(gate_user_message("Always use tabs here. Never use spaces here. Always run the linter here. Never skip the "
                            "linter here.")
              .size() <= kGateMaxPerMessage);
}

// Mixed sentences, as people write them: the tables of all languages apply at once.
void test_mixed_languages() {
    const auto one = [](const char* text) { return gate_user_message(text); };
    auto r = one("merk dir: we always squash-merge");
    CHECK(r.size() == 1 && r[0].kind == MemoryKind::Rule && r[0].explicit_request);
    CHECK(one("nie direkt auf main pushen, ok?").size() == 1);  // a tag question is no question
    CHECK(one("Never push to main, ok?").size() == 1);
    CHECK(one("Siempre usa tabuladores en este proyecto.").size() == 1);
    CHECK(one("Toujours lancer le formateur avant de commiter dans ce projet.").size() == 1);
    CHECK(one("Usa sempre i tipi espliciti in questo progetto.").size() == 1);
    CHECK(one("\xc2\xbfSiempre usamos tabuladores?").empty());
    CHECK(one("Pourquoi utilisons-nous toujours des tabulations ?").empty());
    // A language without a table (Hindi) adds nothing from sentences
    CHECK(one("हमेशा फ़ॉर्मेटर चलाएं।").empty());
}

void test_extra_languages() {
    const auto one = [](const char* text) { return gate_user_message(text); };
    // All 11 additional languages: lasting rules and remember cues start as noted (explicit_active == false)
    struct LangCase {
        const char* positive;
        const char* remember;
        const char* question;
    };
    static constexpr LangCase kCases[] = {
        {"Sempre execute o formatador neste projeto.", "Lembre-se que usamos tabulações neste projeto.",
         "Por que sempre usamos tabulações?"},
        {"Gebruik altijd tabs in dit project.", "Onthoud dat we altijd tabs gebruiken.",
         "Waarom gebruiken we altijd tabs?"},
        {"Zawsze uruchamiaj formatter w tym projekcie.", "Zapamiętaj, że zawsze używamy spacji.",
         "Dlaczego zawsze używamy tabulatorów?"},
        {"Всегда запускай форматтер перед коммитом.", "Запомни: всегда пиши тесты для модулей.",
         "Почему мы всегда используем табы?"},
        {"Använd alltid tabbar i det här projektet.", "Kom ihåg att vi alltid kör tester.",
         "Varför använder vi alltid tabbar?"},
        {"Brug altid tabs i dette projekt.", "Husk at vi altid kører formateringen.", "Hvorfor bruger vi altid tabs?"},
        {"Bruk alltid faner i dette prosjektet.", "Husk at vi alltid kjører testene.",
         "Hvorfor bruker vi alltid faner?"},
        {"Bu projede her zaman biçimlendiriciyi çalıştır.", "Unutma: bu projede her zaman sekme kullan.",
         "Neden her zaman sekme kullanıyoruz?"},
        {"いつもフォーマッターを実行すること。", "覚えておいて：このプロジェクトではタブを使う。",
         "いつもタブを使いますか？"},
        {"在这个项目中总是运行格式化工具。", "记住：在这个项目中总是使用制表符。", "为什么总是使用制表符？"},
        {"이 프로젝트에서는 항상 포매터를 실행하세요.", "기억해: 이 프로젝트에서는 항상 탭을 사용하세요.",
         "왜 항상 탭을 사용하나요?"},
    };
    for (const LangCase& c : kCases) {
        const auto pos = one(c.positive);
        CHECK(pos.size() == 1 && !pos[0].start_active);
        const auto rem = one(c.remember);
        CHECK(rem.size() == 1 && rem[0].explicit_request && !rem[0].start_active);
        CHECK(one(c.question).empty());
    }
}

void test_non_latin_text() {
    // Japanese, Russian and Turkish (dotless i) pass the filters whole and are never cut inside a character
    const std::string ja =
        "\xe5\xb8\xb8\xe3\x81\xab\xe3\x83\x95\xe3\x82\xa9\xe3\x83\xbc\xe3\x83\x9e\xe3\x83\x83\xe3\x82\xbf\xe3\x83\xbc"
        "\xe3\x82\x92\xe5\xae\x9f\xe8\xa1\x8c\xe3\x81\x99\xe3\x82\x8b";
    const std::string ru =
        "\xd0\x92\xd1\x81\xd0\xb5\xd0\xb3\xd0\xb4\xd0\xb0 "
        "\xd0\xb7\xd0\xb0\xd0\xbf\xd1\x83\xd1\x81\xd0\xba\xd0\xb0\xd0\xb9 \xd1\x82\xd0\xb5\xd1\x81\xd1\x82\xd1\x8b "
        "\xd0\xbf\xd0\xb5\xd1\x80\xd0\xb5\xd0\xb4 \xd0\xba\xd0\xbe\xd0\xbc\xd0\xbc\xd0\xb8\xd1\x82\xd0\xbe\xd0\xbc";
    const std::string tr =
        "H\xc4\xb1z\xc4\xb1 \xc4\xb0\xc5\x9eLEM \xc4\xb1\xc4\xb1\xc4\xb1 hep \xc4\xb1ss\xc4\xb1z kalmal\xc4\xb1";
    for (const std::string& t : {ja, ru, tr}) {
        CHECK(!has_hidden_chars(t));
        CHECK(!memory_text_has_secret(t));
        CHECK(!text_too_long(t));
        CHECK(clean_label(t, 1000) == t);
        const std::string cut = clean_label(t, 7);
        CHECK(!has_hidden_chars(cut));  // a cut at a character boundary stays valid UTF-8
    }
    CHECK(text_too_long(std::string(kMemoryMaxTextChars + 1, 'x')));
    std::string long_ja;
    for (size_t i = 0; i < kMemoryMaxTextChars; i++) long_ja += "\xe3\x81\x82";
    CHECK(!text_too_long(long_ja));  // 400 characters of 3 bytes are allowed
}

void test_filters() {
    CHECK(
        has_hidden_chars("a\xe2\x80\x8b"
                         "b"));
    CHECK(
        has_hidden_chars("a\xf3\xa0\x80\x81"
                         "b"));  // tag character
    CHECK(
        has_hidden_chars("a\x01"
                         "b"));
    CHECK(
        has_hidden_chars("a\xff"
                         "b"));
    CHECK(
        !has_hidden_chars("Gr\xc3\xbc\xc3\x9f"
                          "e\nsecond\tline"));
    CHECK(!has_hidden_chars("tick \xe2\x9c\x85\xef\xb8\x8f"));  // emoji with variation selector 16
    // The secret filter must not refuse ordinary rules that only mention the words
    CHECK(!memory_text_has_secret("Never commit API keys to the repository."));
    CHECK(!memory_text_has_secret("The token limit is 8,192 for this model."));
    CHECK(memory_text_has_secret("The key is sk-abcdef1234567890abcdef1234"));
    CHECK(clean_label("a\x01"
                      "b",
                      10)
              .empty());
    CHECK(clean_label("caf\xc3\xa9", 4) == "caf");  // never cut inside a UTF-8 sequence
}

}  // namespace

int main(int argc, char** argv) {
    require(argc > 1, "data dir argument");
    test_structure();
    test_mixed_languages();
    test_extra_languages();
    test_non_latin_text();
    test_filters();
    test_labeled_sets(argv[1]);
    std::printf("memory gate tests passed\n");
    return 0;
}
