#include "core/flow.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <utility>

#include "core/exit_codes.h"

namespace tona::install {

const std::vector<KnowledgeLanguage>& knowledge_languages() {
    static const std::vector<KnowledgeLanguage> langs = {
        {"en", "English"}, {"de", "German"}, {"fr", "French"}, {"es", "Spanish"}};
    return langs;
}

namespace {

constexpr double GIB = 1073741824.0;
// How far above a reference class a machine may be and still match it: 24 GB VRAM is no 16 GB card, 128 GB RAM is a 64
// GB PC.
constexpr double kClassSlackVram = 1.3, kClassSlackRam = 2.25;

std::string lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_mac(const Hardware& h) {
    return h.os == "macos" ||
           std::any_of(h.gpus.begin(), h.gpus.end(), [](const Gpu& g) { return g.vendor == "Apple"; });
}

double discrete_vram_gib(const Hardware& h) {
    double vram = 0;
    for (const Gpu& g : h.gpus)
        if (!g.integrated && g.vendor != "Apple") vram = std::max(vram, g.vram_total / GIB);
    return vram;
}

double apple_vram_gib(const Hardware& h) {
    double vram = 0;
    for (const Gpu& g : h.gpus)
        if (g.vendor == "Apple") vram = std::max(vram, g.vram_total / GIB);
    return vram > 0 ? vram : (h.ram_total / GIB) * 0.75;
}

// "pc-<n>gb-vram-<m>gb-ram" of the offer data
bool parse_class(const std::string& id, int& vram_gb, int& ram_gb) {
    const std::string head = "pc-", mid = "gb-vram-", tail = "gb-ram";
    char* end = nullptr;
    if (!id.starts_with(head)) return false;
    vram_gb = static_cast<int>(std::strtol(id.c_str() + head.size(), &end, 10));
    if (!std::string(end).starts_with(mid)) return false;
    ram_gb = static_cast<int>(std::strtol(end + mid.size(), &end, 10));
    return std::string(end) == tail;
}

// "mac-<n>gb" of the offer data: unified memory, so the class is the memory size
bool parse_mac_class(const std::string& id, int& ram_gb) {
    const std::string head = "mac-", tail = "gb";
    char* end = nullptr;
    if (!id.starts_with(head)) return false;
    ram_gb = static_cast<int>(std::strtol(id.c_str() + head.size(), &end, 10));
    return std::string(end) == tail;
}

int strong_count(const offer::ModelCard& c) {
    int n = 0;
    for (const offer::LanguageVerdict& v : c.languages)
        if (v.level == offer::Level::Strong) ++n;
    return n;
}

bool is_primary_offer_for(const std::string& task, const std::string& model_id) {
    for (const offer::Offer& o : offer::offers())
        if (o.task == task && o.recommended == model_id) return true;
    return false;
}

// Order of the offer data: tasks as listed, fitting models in ranked order, then other listed chosen models
void normalize(Selection& sel, const HwBudget& budget) {
    std::vector<std::string> tasks, models;
    for (const offer::Task& t : offer::tasks()) {
        if (!contains(sel.tasks, t.id)) continue;
        tasks.push_back(t.id);
        for (const std::string& m : fitting_models(t.id, budget))
            if (contains(sel.models, m) && !contains(models, m)) models.push_back(m);
    }
    for (const offer::ModelCard& c : offer::model_cards())
        if (c.listed && contains(sel.models, c.id) && !contains(models, c.id)) models.push_back(c.id);
    std::vector<std::string> langs, klangs;
    for (const offer::Language& l : offer::languages())
        if (contains(sel.languages, l.id)) langs.push_back(l.id);
    for (const KnowledgeLanguage& l : knowledge_languages())
        if (contains(sel.knowledge_languages, l.id)) klangs.emplace_back(l.id);
    sel.tasks = std::move(tasks), sel.models = std::move(models);
    sel.languages = std::move(langs), sel.knowledge_languages = std::move(klangs);
}

void flip(std::vector<std::string>& v, const std::string& id) {
    const auto it = std::find(v.begin(), v.end(), id);
    if (it == v.end())
        v.push_back(id);
    else
        v.erase(it);
}

bool offered_by_chosen_task(const Selection& sel, const std::string& model, const HwBudget& budget) {
    return std::any_of(sel.tasks.begin(), sel.tasks.end(),
                       [&](const std::string& t) { return contains(fitting_models(t, budget), model); });
}

offer::Level level_of(const std::string& model, const std::string& language) {
    const offer::ModelCard* c = offer::model_card(model);
    const offer::LanguageVerdict* v = c ? c->verdict(language) : nullptr;
    return v ? v->level : offer::Level::Open;
}

HwMatch match_mac_class(const Hardware& h, const HwBudget& budget) {
    const double ram = h.ram_total / GIB;
    HwMatch best;
    best.budget = budget;
    int best_ram = 0;
    for (const offer::HwClass& c : offer::hw_classes()) {
        int r = 0;
        if (!parse_mac_class(c.id, r)) continue;
        if (r <= ram * 1.1 && r >= best_ram) best = {c.id, true, false, budget}, best_ram = r;
    }
    return best;
}

HwMatch match_pc_class(const HwBudget& budget) {
    if (!budget.has_gpu) return {"", false, true, budget};  // #132: no discrete GPU of known VRAM -> no class
    const double vram = budget.vram_gb, ram = budget.ram_gb;
    HwMatch best;
    best.budget = budget;
    int best_vram = 0, best_ram = 0;
    for (const offer::HwClass& c : offer::hw_classes()) {
        int v = 0, r = 0;
        if (!parse_class(c.id, v, r)) continue;
        // the system reports a bit less than the installed memory (reserved ranges): 10 % slack
        if (v > vram * 1.1 || r > ram * 1.1 || v < best_vram || (v == best_vram && r < best_ram)) continue;
        best = {c.id, true, false, budget}, best_vram = v, best_ram = r;
    }
    if (best.exact) {
        best.exact = vram <= best_vram * kClassSlackVram && ram <= best_ram * kClassSlackRam;
        return best;
    }
    // Below all reference classes: never fall back to a larger class (would recommend OOM models, #350).
    return {"", false, false, budget};
}

}  // namespace

bool contains(const std::vector<std::string>& v, const std::string& id) {
    return std::find(v.begin(), v.end(), id) != v.end();
}

HwBudget budget_of(const Hardware& h) {
    if (is_mac(h)) {
        const double ram = h.ram_total / GIB;
        return {apple_vram_gib(h), ram, true, ram > 0};
    }
    const double vram = discrete_vram_gib(h);
    return {vram, h.ram_total / GIB, false, vram > 0};
}

HwBudget budget_for_class(const std::string& cls) {
    int v = 0, r = 0;
    if (parse_class(cls, v, r)) return {static_cast<double>(v), static_cast<double>(r), false, true};
    if (parse_mac_class(cls, r)) return {static_cast<double>(r) * 0.78, static_cast<double>(r), true, true};
    return {};
}

HwMatch match_hw_class(const Hardware& h) {
    const HwBudget budget = budget_of(h);
    return is_mac(h) ? match_mac_class(h, budget) : match_pc_class(budget);
}

list::Fit model_fit(const offer::ModelCard& card, const HwBudget& budget) {
    if (!budget.has_gpu) return list::Fit::TooLarge;
    return list::fit_for(card.size_gb(), budget.ram_gb, budget.vram_gb, budget.one_memory, false);
}

std::vector<std::string> fitting_models(const std::string& task, const HwBudget& budget) {
    const offer::Task* t = offer::find_task(task);
    if (!t || !t->available || !budget.has_gpu) return {};
    std::vector<const offer::ModelCard*> fit;
    for (const offer::ModelCard& c : offer::model_cards()) {
        if (!c.listed || !contains(c.tasks, task)) continue;
        if (model_fit(c, budget) != list::Fit::TooLarge) fit.push_back(&c);
    }
    std::stable_sort(fit.begin(), fit.end(), [&](const offer::ModelCard* a, const offer::ModelCard* b) {
        if (task == "coding") {
            const int sa = strong_count(*a), sb = strong_count(*b);
            if (sa != sb) return sa > sb;
        }
        const bool pa = is_primary_offer_for(task, a->id), pb = is_primary_offer_for(task, b->id);
        if (pa != pb) return pa;
        if (task != "coding") {
            const bool da = !contains(a->tasks, "coding"), db = !contains(b->tasks, "coding");
            if (da != db) return da;
        }
        return a->size_bytes > b->size_bytes;
    });
    std::vector<std::string> out;
    out.reserve(fit.size());
    for (const offer::ModelCard* c : fit) out.push_back(c->id);
    return out;
}

Selection default_selection(const HwBudget& budget) {
    Selection sel;
    for (const char* t : {"coding", "knowledge"})
        if (!fitting_models(t, budget).empty()) toggle_task(sel, t, budget);
    if (contains(sel.tasks, "knowledge")) sel.knowledge_languages = {"en"};
    return sel;
}

Selection default_selection(const std::string& cls) { return default_selection(budget_for_class(cls)); }

bool toggle_task(Selection& sel, const std::string& task, const HwBudget& budget) {
    const offer::Task* t = offer::find_task(task);
    if (!t || !t->available) return false;
    const bool on = contains(sel.tasks, task);
    flip(sel.tasks, task);
    if (!on) {
        if (const std::vector<std::string> models = fitting_models(task, budget);
            !models.empty() && !contains(sel.models, models.front()))
            sel.models.push_back(models.front());
    } else {
        std::vector<std::string> keep;
        for (const std::string& m : sel.models)
            if (offered_by_chosen_task(sel, m, budget)) keep.push_back(m);
        sel.models = std::move(keep);
    }
    normalize(sel, budget);
    return true;
}

bool toggle_task(Selection& sel, const std::string& task, const std::string& cls) {
    return toggle_task(sel, task, budget_for_class(cls));
}
void toggle_language(Selection& sel, const std::string& language) {
    flip(sel.languages, language);
    std::vector<std::string> langs;
    for (const offer::Language& l : offer::languages())
        if (contains(sel.languages, l.id)) langs.push_back(l.id);
    sel.languages = std::move(langs);
}
void toggle_knowledge_language(Selection& sel, const std::string& language) {
    flip(sel.knowledge_languages, language);
    std::vector<std::string> klangs;
    for (const KnowledgeLanguage& l : knowledge_languages())
        if (contains(sel.knowledge_languages, l.id)) klangs.emplace_back(l.id);
    sel.knowledge_languages = std::move(klangs);
}
bool toggle_model(Selection& sel, const std::string& model, const HwBudget& budget) {
    const offer::ModelCard* card = offer::model_card(model);
    if (!offered_by_chosen_task(sel, model, budget) && (!card || !card->listed)) return false;
    flip(sel.models, model);
    normalize(sel, budget);
    return true;
}
bool toggle_model(Selection& sel, const std::string& model, const std::string& cls) {
    return toggle_model(sel, model, budget_for_class(cls));
}
std::vector<TaskModels> task_models(const Selection& sel, const HwBudget& budget) {
    std::vector<TaskModels> out;
    for (const std::string& id : sel.tasks) {
        const std::vector<std::string> models = fitting_models(id, budget);
        if (models.empty()) continue;
        out.push_back({offer::find_task(id), nullptr, offer::model_card(models[0]),
                       models.size() > 1 ? offer::model_card(models[1]) : nullptr});
    }
    return out;
}
std::vector<TaskModels> task_models(const Selection& sel, const std::string& cls) {
    return task_models(sel, budget_for_class(cls));
}
bool needs_languages(const Selection& sel) { return contains(sel.tasks, "coding"); }
std::vector<Page> page_order(const Selection&, bool show_machine) {
    std::vector<Page> p;
    if (show_machine) p.push_back(Page::Machine);
    for (Page x : {Page::Tasks, Page::Models, Page::Options, Page::Review}) p.push_back(x);
    return p;
}
Page next_page(Page from, const Selection& sel, bool show_machine) {
    const std::vector<Page> p = page_order(sel, show_machine);
    const auto it = std::find(p.begin(), p.end(), from);
    return it == p.end() || it + 1 == p.end() ? from : *(it + 1);
}
Page prev_page(Page from, const Selection& sel, bool show_machine) {
    const std::vector<Page> p = page_order(sel, show_machine);
    const auto it = std::find(p.begin(), p.end(), from);
    return it == p.end() || it == p.begin() ? from : *(it - 1);
}
std::string primary_model(const Selection& sel) { return sel.models.empty() ? "" : sel.models.front(); }
std::string default_drafter(const std::string& model) {
    return model == "coder-iq1_m" ? "mtp" : model == "inkling-2-mini-iq3_s" ? "dflash" : "none";
}

std::vector<LanguageProposal> language_proposals(const Selection& sel, const HwBudget& budget) {
    std::vector<LanguageProposal> out;
    const std::vector<std::string> coding = fitting_models("coding", budget);
    if (coding.empty()) return out;
    for (const std::string& lang : sel.languages) {
        LanguageProposal p{lang, coding.front(), level_of(coding.front(), lang), offer::Basis::None};
        if (p.level != offer::Level::Strong) {
            for (size_t i = 1; i < coding.size(); ++i) {
                if (level_of(coding[i], lang) == offer::Level::Strong) {
                    p.model = coding[i], p.level = offer::Level::Strong;
                    break;
                }
            }
        }
        if (const offer::ModelCard* c = offer::model_card(p.model))
            if (const offer::LanguageVerdict* v = c->verdict(lang)) p.basis = v->basis;
        out.push_back(p);
    }
    return out;
}

std::vector<LanguageProposal> language_proposals(const Selection& sel, const std::string& cls) {
    return language_proposals(sel, budget_for_class(cls));
}
std::vector<std::string> proposed_models(const Selection& sel, const HwBudget& budget) {
    std::vector<std::string> out;
    for (const LanguageProposal& p : language_proposals(sel, budget))
        if (!contains(out, p.model) && offered_by_chosen_task(sel, p.model, budget)) out.push_back(p.model);
    if (contains(sel.tasks, "knowledge")) {
        const std::vector<std::string> know = fitting_models("knowledge", budget);
        auto add_if_fits = [&](const std::string& id) {
            if (!contains(out, id) && contains(know, id)) out.push_back(id);
        };
        if (contains(sel.knowledge_languages, "en")) add_if_fits("nemotron-bolt-74b-a9b-24gb");
        if (contains(sel.knowledge_languages, "de")) add_if_fits("kolibri-1.1-q4_k_m");
        if (contains(sel.knowledge_languages, "fr") || contains(sel.knowledge_languages, "es"))
            add_if_fits("ministral-3-14b");
    }
    return out;
}

std::vector<std::string> proposed_models(const Selection& sel, const std::string& cls) {
    return proposed_models(sel, budget_for_class(cls));
}
std::vector<std::string> models_to_consider(const Selection& sel, const HwBudget& budget) {
    std::vector<std::string> out;
    if (!needs_languages(sel)) return out;
    const std::vector<std::string> coding = fitting_models("coding", budget);
    for (const std::string& lang : sel.languages) {
        const bool covered = std::any_of(sel.models.begin(), sel.models.end(), [&](const std::string& m) {
            return level_of(m, lang) == offer::Level::Strong;
        });
        if (covered) continue;
        for (const std::string& m : coding)
            if (!contains(sel.models, m) && !contains(out, m) && level_of(m, lang) == offer::Level::Strong)
                out.push_back(m);
    }
    return out;
}

std::vector<std::string> models_to_consider(const Selection& sel, const std::string& cls) {
    return models_to_consider(sel, budget_for_class(cls));
}
std::string resolve_model(const std::string& name) {
    const std::string n = lower(name);
    if (n.empty()) return "";
    for (const offer::ModelCard& c : offer::model_cards())
        if (c.listed && (lower(c.id) == n || lower(c.name) == n)) return c.id;
    for (const offer::ModelCard& c : offer::model_cards())
        if (c.listed && lower(c.id).starts_with(n)) return c.id;
    return "";
}

Settings apply_selection(Settings s, const Selection& sel) {
    s.languages = sel.languages;
    s.knowledge_languages = sel.knowledge_languages;
    if (sel.models.empty()) return s;  // a platform without offer data keeps what its module recommends
    s.models = sel.models, s.model = primary_model(sel);
    s.drafter = default_drafter(s.model);
    return s;
}

std::vector<std::string> split_list(const std::string& csv) {
    std::vector<std::string> out;
    size_t from = 0;
    while (from <= csv.size()) {
        const size_t to = csv.find(',', from);
        const std::string part = csv.substr(from, to == std::string::npos ? std::string::npos : to - from);
        if (!part.empty()) out.push_back(part);
        if (to == std::string::npos) break;
        from = to + 1;
    }
    return out;
}

std::string join_list(const std::vector<std::string>& v) {
    std::string o;
    for (const std::string& x : v) o += (o.empty() ? "" : ",") + x;
    return o;
}

namespace {

bool fail(FlowError& err, int code, std::string text) {
    err = {code, std::move(text)};
    return false;
}

bool add_languages(const NamedChoice& in, Selection& out, FlowError& err) {
    for (const std::string& name : in.languages) {
        const auto it = std::find_if(offer::languages().begin(), offer::languages().end(), [&](const auto& l) {
            return lower(l.id) == lower(name) || lower(l.label) == lower(name);
        });
        if (it == offer::languages().end()) return fail(err, kExitUsage, "unknown language: " + name);
        if (!contains(out.languages, it->id)) out.languages.push_back(it->id);
    }
    return true;
}

bool add_tasks(const NamedChoice& in, const HwBudget& budget, Selection& out, FlowError& err) {
    for (const std::string& name : in.tasks) {
        const offer::Task* t = offer::find_task(lower(name));
        if (!t) return fail(err, kExitUsage, "unknown task: " + name);
        if (!t->available)
            return fail(err, kExitTaskComing, "task " + t->id + " is not available yet: " + t->coming_note);
        toggle_task(out, t->id, budget);
    }
    return true;
}

// The models decide; each task that offers one of them is chosen with it
bool add_models(const NamedChoice& in, const HwBudget& budget, Selection& out, FlowError& err) {
    for (const std::string& name : in.models) {
        const std::string id = resolve_model(name);
        if (id.empty()) return fail(err, kExitUsage, "unknown model: " + name);
        bool known = false;
        for (const offer::Task& t : offer::tasks())
            if (t.available && contains(fitting_models(t.id, budget), id)) {
                known = true;
                if (!contains(out.tasks, t.id)) out.tasks.push_back(t.id);
                if (!contains(out.models, id)) out.models.push_back(id);
            }
        if (!known) return fail(err, kExitUsage, "model " + id + " does not fit this hardware");
    }
    return true;
}

}  // namespace

bool selection_from_names(const NamedChoice& in, const HwBudget& budget, Selection& out, FlowError& err) {
    out = {};
    if (in.tasks.empty() && in.models.empty() && in.languages.empty()) {
        out = default_selection(budget);
        return true;
    }
    if (!in.models.empty()) {
        if (!add_models(in, budget, out, err)) return false;
    } else if (!in.tasks.empty()) {
        if (!add_tasks(in, budget, out, err)) return false;
    } else {
        out = default_selection(budget);
    }
    if (!in.models.empty() && !in.tasks.empty()) {  // tasks named next to models are checked, not added alone
        Selection probe;
        if (!add_tasks(in, budget, probe, err)) return false;
    }
    if (!add_languages(in, out, err)) return false;
    normalize(out, budget);
    return true;
}

bool selection_from_names(const NamedChoice& in, const std::string& cls, Selection& out, FlowError& err) {
    return selection_from_names(in, budget_for_class(cls), out, err);
}
Selection selection_from_settings(const Settings& s, const HwBudget& budget) {
    Selection sel;
    FlowError err;
    NamedChoice named;
    named.models = models_of(s);
    named.languages = s.languages;
    if (selection_from_names(named, budget, sel, err) && !sel.models.empty()) {
        sel.knowledge_languages = s.knowledge_languages;
        if (sel.knowledge_languages.empty() && contains(sel.tasks, "knowledge")) sel.knowledge_languages = {"en"};
        return sel;
    }
    return default_selection(budget);
}

Selection selection_from_settings(const Settings& s, const std::string& cls) {
    return selection_from_settings(s, budget_for_class(cls));
}
}  // namespace tona::install
