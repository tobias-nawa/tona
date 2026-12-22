// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a request finds in the notes of a project (#1642): the words are Lookback's own, so another word form, a
// request in Russian or Japanese, and identifiers find an entry, while an unrelated request finds none of the notes
// that are not always used.
#include <string>
#include <vector>

#include "context/memory/memory_select.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

MemoryProject project_with(const std::vector<std::string>& texts, MemoryStrength strength = MemoryStrength::Noted) {
    MemoryProject p;
    p.key = "00000000000000a1";
    p.enabled = true;
    int n = 1;
    for (const auto& t : texts) {
        MemoryEntry e;
        e.id = "M" + std::to_string(n++);
        e.kind = MemoryKind::Fact;
        e.text = t;
        e.date = "2026-12-22";
        e.strength = strength;
        p.entries.push_back(e);
    }
    return p;
}

size_t tokens_of(const std::string& t) { return t.size() / 4 + 1; }

bool finds(const MemoryProject& p, const std::string& request, const char* id) {
    const MemoryBlock b = select_memory(p, request, 2000, tokens_of);
    return b.text.find(std::string("- ") + id + " ") != std::string::npos;
}

void test_other_word_forms() {
    const MemoryProject p =
        project_with({"We store the invoices in the billing database.", "The staging server runs in Frankfurt."});
    CHECK(finds(p, "Where are the invoice records kept in billing databases?", "M1"));
    CHECK(!finds(p, "Where are the invoice records kept in billing databases?", "M2"));
    CHECK(finds(p, "Which server is the staging environment on, in Frankfurt?", "M2"));
    // An unrelated request finds no note
    CHECK(!finds(p, "Please rename the variable in the parser module.", "M1"));
    CHECK(!finds(p, "Please rename the variable in the parser module.", "M2"));
}

void test_identifiers() {
    const MemoryProject p = project_with({"The retry_limit setting is five for every client call."});
    CHECK(finds(p, "Why does the retry limit of the client stay at five?", "M1"));
    CHECK(finds(p, "Change retryLimit for the client call.", "M1"));
}

void test_russian_and_japanese() {
    const MemoryProject ru = project_with({"Для платёжного сервиса мы используем PostgreSQL."});
    CHECK(finds(ru, "Какая база данных у платёжного сервиса?", "M1"));
    CHECK(!finds(ru, "Переименуй переменную в модуле разбора.", "M1"));
    const MemoryProject ja = project_with({"請求サービスのデータベースにはPostgreSQLを使う。"});
    CHECK(finds(ja, "請求サービスのデータベースは何ですか?", "M1"));
    CHECK(!finds(ja, "パーサーモジュールの変数名を変更してください。", "M1"));
}

void test_sure_rules_always() {
    MemoryProject p = project_with({"Always run the formatter before you commit."}, MemoryStrength::Sure);
    p.entries[0].kind = MemoryKind::Rule;
    CHECK(finds(p, "Anything at all.", "M1"));
}

}  // namespace

int main() {
    test_other_word_forms();
    test_identifiers();
    test_russian_and_japanese();
    test_sure_rules_always();
    std::printf("memory select tests passed\n");
    return 0;
}
