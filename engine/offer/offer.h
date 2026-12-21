// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What the installer (tona setup) and the client (tona) offer: tasks, the recommendation per task and hardware class,
// and the card of every model (language verdicts, rates, strengths, license). One source: data/modeldb/offer.json,
// turned into C++ by tools/gen_offer_data.py at build time, so both programs show the same numbers, each with its
// basis word and its source. Sizes on disk come from the pinned catalog (toolchain/models.toml).
//
// Every lookup returns a pointer into static data (nullptr when the id is unknown); nothing here allocates after the
// first call and nothing is written, so any thread may read.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tona::offer {

// English text of the screens, from data/modeldb/offer.json
using Text = std::string;

// Where a number or verdict comes from. The word is shown, never only a color.
enum class Basis {
    Measured,     // in Tona, a file under research/measurements/
    Provisional,  // measurement incomplete or only a user report
    Vendor,       // model card
    Independent,  // a third-party test
    None,         // nothing known (only with Level::Open)
};
// "measured", "provisional", "vendor", "independent", "open"
std::string basis_word(Basis b);

enum class Level { Strong, Weak, Open };  // Open: unknown, never a guess

struct HwClass {
    std::string id;  // e.g. "pc-16gb-vram-64gb-ram"
    Text label;
    std::string doc;        // docs/hardware/... page of the class
    bool measured = false;  // the numbers of the cards were measured on this class
};

struct Language {
    std::string id;     // "rust"
    std::string label;  // "Rust"
};

struct Task {
    std::string id;  // "coding", "knowledge", "documents", "transcription"
    Text label, help;
    bool available = false;  // false: "coming", coming_note says why
    Text coming_note;
};

struct Offer {
    std::string task, hw_class;
    std::string recommended;  // model id of the catalog (installer/core/catalog.h)
    std::string alternative;  // at most one; empty: none
    std::string source;
};

struct LanguageVerdict {
    std::string language;  // Language::id
    Level level = Level::Open;
    Basis basis = Basis::None;
    Text detail;  // the count behind the verdict, e.g. "8 of 22 exercises within 4 attempts"
    std::string source;
};

struct Remark {  // one line of "strong in" or "weak in"
    Text text;
    Basis basis = Basis::None;
    std::string source;
    Text brief;  // keywords for the one-line list; empty: the list shows `text`
};

struct Rate {
    uint32_t context_tokens = 0;        // prompt tokens before the measured pass
    std::optional<double> decode_tps;   // generated tokens per second (per agent)
    std::optional<double> prefill_tps;  // prompt tokens per second
    Basis basis = Basis::None;
    Text note;  // what was measured (code, drafter)
    std::string source;
    int agents = 1;  // concurrent agents for this measurement
};

struct PageRate {  // a document reader: pages read per minute, one page at a time
    double pages_per_minute = 0;
    Basis basis = Basis::None;
    Text note;
    std::string source;
};

struct License {
    Text text;              // one line for the UI
    bool verified = false;  // the license text itself was read
    std::string source;
    Text name;             // SPDX id or official name, shown before the download
    std::string url;       // link to the licence text
    Text licence_note;     // one plain line with the main condition; empty: the licence has none worth a line
    std::string text_url;  // the licence text as a raw file (the recorded source); stored when the repo has none
    std::string policy_name, policy_url;     // a use policy beside the licence that binds on download; empty: none
    std::string policy_sha256, policy_read;  // hash of the normalized text a reviewer read, and the day (YYYY-MM-DD)
};

struct ModelCard {
    std::string id;                          // catalog id (toolchain/models.toml)
    std::string name;                        // display name with family and version: "Qwen3.8 Flash Next Coder"
    std::string modeldb;                     // record in data/modeldb/models/
    uint64_t size_bytes = 0;                 // sum of the pinned files
    std::vector<LanguageVerdict> languages;  // one per entry of languages(), in that order
    std::vector<Remark> strengths, weaknesses;
    std::vector<Rate> rates;  // by context, ascending
    License license;
    bool listed =
        true;  // false: not shown in the lists and not picked by name; the card still names licence and policy
    std::vector<std::string> tasks;    // available tasks this model serves for continuous hardware-fit selection
    std::vector<std::string> aliases;  // older short names ("Coder") that still select the model when typed
    std::string maker;                 // who made it (vendor of the modeldb record): "Qwen", "NVIDIA"
    std::vector<std::string> spoken;   // languages the maker lists (ISO 639-1); empty: no list recorded
    // Speech-to-text models: share of words wrong per spoken language (ISO 639-1, percent). The ranking reads it; the
    // remarks only display it (tools/gates/offer.py keeps the two equal).
    std::vector<std::pair<std::string, double>> word_error_pct;
    std::optional<PageRate> page_rate;     // document readers: unset until measured in Tona
    std::optional<double> char_error_pct;  // document readers: share of characters wrong on the test pages

    const LanguageVerdict* verdict(const std::string& language) const;
    // The rate measured at the largest context not above `context_tokens`; the smallest one if all are above.
    const Rate* rate_at(uint32_t context_tokens) const;
    // True when `typed_lower` (already lower case) is the display name or an alias of this card, ignoring case.
    bool answers_to(const std::string& typed_lower) const;
    double size_gb() const { return static_cast<double>(size_bytes) / 1e9; }
};

// Defined in the generated offer_data.cpp
const std::vector<HwClass>& hw_classes();
const std::vector<Language>& languages();
const std::vector<Task>& tasks();
const std::vector<Offer>& offers();
const std::vector<ModelCard>& model_cards();

// Tests only: while alive, find_task() answers from these tasks instead of the offer data, so a test can have a task
// that is "coming" even when the data has none. Not nestable, not thread safe.
class ScopedTaskFixture {
public:
    explicit ScopedTaskFixture(std::vector<Task> tasks);
    ~ScopedTaskFixture();
    ScopedTaskFixture(const ScopedTaskFixture&) = delete;
    ScopedTaskFixture& operator=(const ScopedTaskFixture&) = delete;

private:
    std::vector<Task> tasks_;
};

// The tasks of the offer data, or the tasks of a ScopedTaskFixture while one is alive.
const std::vector<Task>& active_tasks();
const Task* find_task(const std::string& id);
const HwClass* find_hw_class(const std::string& id);
// The recommendation and the alternative for a task on a hardware class; nullptr when there is none (a task that is
// "coming", or a class without measurements for it).
const Offer* offer_for(const std::string& task, const std::string& hw_class);
const ModelCard* model_card(const std::string& id);

}  // namespace tona::offer
