// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The numbers of the project memory against statement pairs (#1637): when are two statements one, which entry does a
// "forget that" mean, which entries does a request show. The pairs are own sentences in five languages
// (engine/context/tests/data/memory_statement_pairs.tsv): the same meaning in other words (P), the same subject with
// another value (C), a similar subject about another thing (R), and statements of other topics (U). The test prints the
// curve of each value and holds the chosen values to the measured limits (research/2026-12-24-memory-thresholds.md).
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "context/memory/memory_filters.h"
#include "context/memory/memory_gate.h"
#include "context/memory/memory_overlap.h"
#include "context/memory/memory_select.h"
#include "context/memory/memory_thresholds.h"
#include "context/tests/memory_testkit.h"

namespace {

using namespace tona::context;
using namespace tona::context::memory_test;

// base -> language -> form (A, P, C, R) -> text
using Pairs = std::map<std::string, std::map<std::string, std::map<char, std::string>>>;

Pairs read_pairs(const std::string& dir) {
    std::ifstream in(dir + "/memory_statement_pairs.tsv");
    CHECK(in.good());
    Pairs out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> f;
        std::istringstream ss(line);
        for (std::string part; std::getline(ss, part, '\t');) f.push_back(part);
        CHECK(f.size() == 4 && f[2].size() == 1);
        out[f[0]][f[1]][f[2][0]] = f[3];
    }
    return out;
}

std::set<std::string> languages(const Pairs& p) {
    std::set<std::string> out;
    for (const auto& [base, langs] : p)
        for (const auto& [lang, forms] : langs) out.insert(lang);
    return out;
}

struct Rate {
    size_t yes = 0, n = 0;
    void add(bool b) { yes += b ? 1 : 0, n++; }
    double pct() const { return n ? 100.0 * static_cast<double>(yes) / static_cast<double>(n) : 0.0; }
};

// Same statement: the overlap that supersede() compares with kSameStatement
struct Overlaps {
    std::vector<double> same, changed, similar, unrelated;
};

Overlaps same_statement_overlaps(const Pairs& p) {
    Overlaps o;
    for (const auto& lang : languages(p)) {
        for (const auto& [base, langs] : p) {
            const auto& forms = langs.at(lang);
            const auto a = word_bag(forms.at('A'));
            o.same.push_back(bag_overlap(a, word_bag(forms.at('P'))));
            o.changed.push_back(bag_overlap(a, word_bag(forms.at('C'))));
            o.similar.push_back(bag_overlap(a, word_bag(forms.at('R'))));
            for (const auto& [other, other_langs] : p) {
                if (other != base) o.unrelated.push_back(bag_overlap(a, word_bag(other_langs.at(lang).at('A'))));
            }
        }
    }
    return o;
}

double share_at_least(const std::vector<double>& v, double t) {
    Rate r;
    for (const double x : v) r.add(x >= t);
    return r.pct();
}

void print_same_statement(const Overlaps& o) {
    std::printf("same statement: share of pairs at or above the value (%zu / %zu / %zu / %zu pairs)\n", o.same.size(),
                o.changed.size(), o.similar.size(), o.unrelated.size());
    std::printf("  value  same-meaning  other-value  similar-subject  other-topic\n");
    for (int step = 20; step <= 90; step += 5) {
        const double t = static_cast<double>(step) / 100.0;
        std::printf("  %.2f   %9.1f%%  %9.1f%%  %12.1f%%  %10.1f%%\n", t, share_at_least(o.same, t),
                    share_at_least(o.changed, t), share_at_least(o.similar, t), share_at_least(o.unrelated, t));
    }
}

// Forget: one entry per statement of the first ten bases; the request is the paraphrase (an entry is meant), the
// similar statement of another thing (nothing is meant) or a statement of the two bases that are not in the store.
struct ForgetCase {
    double best = 0.0, second = 0.0;
    size_t pick = 0, want = 0;  // index of the best entry; the entry meant, or npos for none
};

constexpr size_t kNone = static_cast<size_t>(-1);

std::vector<ForgetCase> forget_cases(const Pairs& p, char form, bool in_store_request) {
    std::vector<ForgetCase> out;
    std::vector<std::string> bases;
    for (const auto& [base, langs] : p) bases.push_back(base);
    const size_t in_store = bases.size() - 2;
    for (const auto& lang : languages(p)) {
        std::vector<std::string> entries;
        entries.reserve(in_store);
        for (size_t i = 0; i < in_store; i++) entries.push_back(p.at(bases[i]).at(lang).at('A'));
        for (size_t i = 0; i < bases.size(); i++) {
            const bool stored = i < in_store;
            if (stored != in_store_request) continue;
            ForgetCase c;
            c.want = (form == 'P' || form == 'K') && stored ? i : kNone;
            const std::string& request = p.at(bases[i]).at(lang).at(form);
            for (size_t j = 0; j < entries.size(); j++) {
                const double s = word_overlap(entries[j], request);
                if (s > c.best)
                    c.second = c.best, c.best = s, c.pick = j;
                else if (s > c.second)
                    c.second = s;
            }
            out.push_back(c);
        }
    }
    return out;
}

bool forgets(const ForgetCase& c, double match, double margin) {
    return c.best > 0.0 && c.best >= match && c.best >= c.second * margin;
}

// `meant_form` and `similar_form`: P and R are whole statements in other words, K and L the short phrase a user says
// after "forget that"
struct ForgetAtValue {
    double right = 0.0, wrong = 0.0, similar = 0.0, other = 0.0;
};

ForgetAtValue print_forget(const Pairs& p, char meant_form, char similar_form) {
    ForgetAtValue at;
    const auto meant = forget_cases(p, meant_form, true);
    const auto similar = forget_cases(p, similar_form, true);
    auto other = forget_cases(p, similar_form, false);
    for (const auto& c : forget_cases(p, meant_form, false)) other.push_back(c);
    std::printf("forget with %c/%c: request = same meaning (%zu), similar subject (%zu), topic not stored (%zu)\n",
                meant_form, similar_form, meant.size(), similar.size(), other.size());
    std::printf("  match margin  right-entry  wrong-entry  nothing | erased for similar  erased for other topic\n");
    for (const double match : {0.1, 0.2, 0.3, 0.4, 0.5}) {
        for (const double margin : {1.0, 1.25, 1.5, 2.0}) {
            Rate right, wrong, none, sim, oth;
            for (const auto& c : meant) {
                const bool f = forgets(c, match, margin);
                right.add(f && c.pick == c.want), wrong.add(f && c.pick != c.want), none.add(!f);
            }
            for (const auto& c : similar) sim.add(forgets(c, match, margin));
            for (const auto& c : other) oth.add(forgets(c, match, margin));
            std::printf("  %.1f   %.2f   %8.1f%%  %9.1f%%  %6.1f%% | %12.1f%%  %16.1f%%\n", match, margin, right.pct(),
                        wrong.pct(), none.pct(), sim.pct(), oth.pct());
            if (match == 0.4 && margin == 1.5) at = {right.pct(), wrong.pct(), sim.pct(), oth.pct()};
        }
    }
    return at;
}

// Select: entries of ten bases, requests are the paraphrase and the changed value (the entry is wanted), the similar
// statement and the statements of the other two bases (it is not).
struct SelectAtValue {
    double wanted = 0.0, other = 0.0;
};

struct SelectObs {
    double cover;
    size_t matched, words;
};

struct SelectSets {
    std::vector<SelectObs> wanted, similar_own, others;
};

SelectSets collect_select_obs(const Pairs& p) {
    std::vector<std::string> bases;
    for (const auto& [base, langs] : p) bases.push_back(base);
    const size_t in_store = bases.size() - 2;
    SelectSets sets;
    for (const auto& lang : languages(p)) {
        for (size_t i = 0; i < in_store; i++) {
            const std::string& entry = p.at(bases[i]).at(lang).at('A');
            for (const char f : {'P', 'C', 'Q'}) {
                const EntryMatch m = entry_match(entry, p.at(bases[i]).at(lang).at(f));
                sets.wanted.push_back({m.cover, m.matched, m.words});
            }
            const EntryMatch r = entry_match(entry, p.at(bases[i]).at(lang).at('R'));
            sets.similar_own.push_back({r.cover, r.matched, r.words});
            for (size_t j = 0; j < bases.size(); j++) {
                if (j == i) continue;
                for (const char f : {'A', 'P'}) {
                    const EntryMatch m = entry_match(entry, p.at(bases[j]).at(lang).at(f));
                    sets.others.push_back({m.cover, m.matched, m.words});
                }
            }
        }
    }
    return sets;
}

SelectAtValue print_select(const Pairs& p) {
    SelectAtValue at;
    const SelectSets sets = collect_select_obs(p);
    const auto shown = [](const SelectObs& o, double cover) {
        return o.cover >= cover && o.matched >= std::min(kEntryMinWords, o.words);
    };
    std::printf("select: request shows an entry (cover of the entry's words), %zu wanted, %zu similar, %zu other\n",
                sets.wanted.size(), sets.similar_own.size(), sets.others.size());
    std::printf("  cover  wanted shown  similar subject shown  other topic shown\n");
    for (int step = 10; step <= 80; step += 5) {
        const double c = static_cast<double>(step) / 100.0;
        Rate w, s, o;
        for (const auto& x : sets.wanted) w.add(shown(x, c));
        for (const auto& x : sets.similar_own) s.add(shown(x, c));
        for (const auto& x : sets.others) o.add(shown(x, c));
        std::printf("  %.2f  %10.1f%%  %18.1f%%  %16.1f%%\n", c, w.pct(), s.pct(), o.pct());
        if (std::abs(c - kEntryCover) < 0.001) at = {w.pct(), o.pct()};
    }
    return at;
}

}  // namespace

// The limits that are not thresholds keep their values and leave room above the longest labeled message
void check_limits(const std::string& dir) {
    static_assert(kMemoryMaxTextBytes == 1600 && kMaxOwnLine == 600);
    std::ifstream in(dir + "/memory_judge_sets.tsv");
    CHECK(in.good());
    size_t longest = 0;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        longest = std::max(longest, utf8_length(line.substr(line.rfind('\t') + 1)));
    }
    CHECK(longest > 0 && longest * 3 < kMemoryMaxTextChars && longest < kJudgeContextChars && longest < kMaxOwnLine);
    CHECK(kMemoryMaxNoted == 100 && kMemoryMaxErased == 1000);
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const Pairs pairs = read_pairs(argv[1]);
    CHECK(languages(pairs).size() >= 5 && pairs.size() >= 12);
    const Overlaps o = same_statement_overlaps(pairs);
    check_limits(argv[1]);
    print_same_statement(o);
    print_forget(pairs, 'P', 'R');
    const ForgetAtValue forget = print_forget(pairs, 'K', 'L');
    const SelectAtValue select = print_select(pairs);
    std::fflush(stdout);
    // What each value was set from: replace the other value of a statement (the same subject) but not a similar one
    CHECK(share_at_least(o.changed, kSameStatement) >= 70.0 && share_at_least(o.similar, kSameStatement) <= 2.0);
    CHECK(share_at_least(o.unrelated, kSameStatement) == 0.0);
    // "forget that" with a short phrase: the right entry nearly always, no wrong entry, a similar statement not erased
    CHECK(kForgetMatch == 0.4 && kForgetMargin == 1.5);  // the point of the curve above (research/2026-12-24)
    CHECK(forget.right >= 85.0 && forget.wrong == 0.0 && forget.similar <= 2.0 && forget.other == 0.0);
    // the entries shown: nearly every wanted one, almost no entry of another topic
    std::fflush(stdout);
    CHECK(select.wanted >= 95.0 && select.other <= 2.1);
    std::printf("memory thresholds test passed\n");
    return 0;
}
