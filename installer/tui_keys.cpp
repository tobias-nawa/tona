// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The key line under every page and state, and the help page: both name the keys of the state they belong to.
#include <mutex>
#include <string_view>
#include <utility>

#include "core/preflight.h"
#include "tui.h"
#include "tui_widgets.h"

using namespace ftxui;

namespace tona::install {

namespace {

// The key hints of every page and state: bold key plus dimmed description
enum KeyLine {
    kHelp,
    kDetails,
    kAdvanced,
    kNoGpu,
    kNoSpace,
    kPolicy,
    kFailed,
    kMachine,
    kMachineStopped,  // the GPU cannot be reached: Enter explains and does not go on
    kTasks,
    kOptions,
    kReviewReady,
    kReviewRunning,
    kReviewDone,
    kReviewStopped,
    kReviewLog,
    kDetailsLong,
    kFinish,
    kPolicyFailed,
    kPolicyLoading,
    kReviewDoneNoKey,  // no API key row on the page, so no [k]
    kPlan,
    kNoSpaceNone,    // nothing fits: no choice to move to or take
    kOptionsFolder,  // Options, cursor on the models folder
    kFolderEdit      // Options, the folder is being typed
};

const std::vector<ui::KeyHint>& hints_for(int k) {
    static const std::vector<ui::KeyHint> kTable[] = {
        {{"Esc/?", "back"}},
        {{"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "row"}, {"←→", "choice"}, {"", "type a number"}, {"Esc", "back"}, {"?", "help"}},
        {{"b", "report"}, {"?", "help"}, {"Enter/q", "quit"}},
        {{"↑↓", "choose"}, {"Enter", "take"}, {"p", "check again"}, {"Esc", "back"}, {"?", "help"}},
        {{"Enter/y", "accept and install"}, {"Esc/n", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Enter", "run"}, {"l", "log"}, {"?", "help"}},
        {{"Enter", "continue"}, {"?", "help"}, {"q", "quit"}},
        {{"Enter", "what to do"}, {"?", "help"}, {"q", "quit"}},
        {{"Enter", "continue"}, {"Space", "toggle"}, {"↑↓←→/Tab", "move"}, {"?", "help"}, {"q", "quit"}},
        {{"↑↓", "row"}, {"←→/Space", "change"}, {"e", "more"}, {"Enter/Esc", "back"}, {"?", "help"}},
        {{"Enter", "install"},
         {"Space", "tick"},
         {"o", "options"},
         {"w", "steps"},
         {"i", "details"},
         {"?", "help"},
         {"q", "quit"}},
        {{"l", "log"}, {"Ctrl+C", "stops now; finished downloads stay, the next run goes on"}},
        {{"Enter", "finish"}, {"k", "key"}, {"l", "log"}},
        {{"Enter/q", "quit"}, {"l", "log"}, {"?", "help"}},
        {{"Enter", "finish"}, {"l", "back"}},
        {{"↑↓", "scroll"}, {"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "choose"}, {"Space", "on/off"}, {"Enter/q/Esc", "apply"}},
        {{"r", "retry"}, {"Esc/n", "back"}, {"?", "help"}},
        {{"Esc/n", "back"}, {"?", "help"}},
        {{"Enter", "finish"}, {"l", "log"}},
        {{"Esc/w", "back"}},
        {{"p", "check again"}, {"Esc", "back"}, {"?", "help"}},
        {{"↑↓", "row"}, {"Enter/Space/←→", "change folder"}, {"e", "more"}, {"Esc", "back"}, {"?", "help"}},
        {{"", "type the folder"}, {"Enter", "check and set"}, {"Esc", "cancel"}},
    };
    return kTable[k];
}

}  // namespace

int Wizard::page_keys() const {
    switch (page_) {
        case Page::Machine:
            return gpu_access_fix(st_.h, st_.module).empty() ? kMachine : kMachineStopped;
        case Page::Tasks:
            return kTasks;
        case Page::Review:
            break;
    }
    if (!installing_) return kReviewReady;
    if (finishing_now()) return kFinish;
    if (!finished_) return kReviewRunning;
    if (result_ != 0) return kReviewStopped;
    if (show_log_) return kReviewLog;
    return s().api_key || s().network ? kReviewDone : kReviewDoneNoKey;
}

// The licence page offers what acts in its state: accept when the terms are in, retry when they could not be fetched
int Wizard::policy_keys() const {
    std::lock_guard lk(log_mu_);
    return policy_.state == PolicyLoad::Failed    ? kPolicyFailed
           : policy_.state == PolicyLoad::Loading ? kPolicyLoading
                                                  : kPolicy;
}

// The footer line of a view: the page under a view of its own is page_
int Wizard::key_line(View v) const {
    int k = kMachine;
    switch (v) {
        case View::Options:
            k = editing_ ? kFolderEdit : options_on_folder() ? kOptionsFolder : kOptions;
            break;
        case View::Help:
            k = kHelp;
            break;
        case View::Details:
            k = details_overflow() > 0 ? kDetailsLong : kDetails;
            break;
        case View::Plan:
            k = kPlan;
            break;
        case View::Advanced:
            k = kAdvanced;
            break;
        case View::NoGpu:
            k = kNoGpu;
            break;
        case View::NoSpace:
            k = space_opts_.empty() ? kNoSpaceNone : kNoSpace;
            break;
        case View::Policy:
            k = policy_keys();
            break;
        case View::Failed:
            k = kFailed;
            break;
        case View::Pages:
            k = page_keys();
            break;
    }
    return k;
}

Element Wizard::keys_element() { return ui::key_hints(hints_for(key_line(view_))); }

namespace {

struct HelpRow {
    const char* key;
    const char* what;
};

// The keys that act in a state, with what they do: the same keys as the line under the page (hints_for), longer
const std::vector<HelpRow>& help_rows(int k) {
    static const std::vector<HelpRow> kMove = {{"↑↓←→ / Tab", "move between choices"}};
    static const std::vector<std::vector<HelpRow>> kTable = {
        /* kHelp */ {{"Esc ? ⌫", "back to the page"}},
        /* kDetails */ {{"Esc ⌫ i", "back to the list"}, {"?", "this help"}},
        /* kAdvanced */
        {{"↑↓", "move between rows"},
         {"←→ Space", "change the choice of the row"},
         {"digits", "type a number"},
         {"Enter Esc ⌫", "keep it / back"},
         {"?", "this help"}},
        /* kNoGpu */ {{"b", "report for developers"}, {"Enter q", "quit, nothing is installed"}, {"?", "this help"}},
        /* kNoSpace */
        {{"↑↓", "choose"},
         {"Enter", "take the choice"},
         {"p", "read the free space again"},
         {"Esc ⌫", "back to the models"},
         {"?", "this help"}},
        /* kPolicy */
        {{"Enter y", "accept the terms and install"}, {"Esc n", "back to the models"}, {"?", "this help"}},
        /* kFailed */
        {{"↑↓", "choose"}, {"Enter", "run the choice"}, {"l", "show the log"}, {"?", "this help"}},
        /* kMachine */ {{"Enter", "go on to the languages"}, {"?", "this help"}, {"q", "quit, nothing is installed"}},
        /* kMachineStopped */
        {{"Enter", "what to do before the setup can go on"}, {"?", "this help"}, {"q", "quit, nothing is installed"}},
        /* kTasks */
        {{"↑↓←→ / Tab", "move between choices"},
         {"Space", "tick or untick a choice"},
         {"Enter", "go on to the models"},
         {"?", "this help"},
         {"q", "quit, nothing is installed"}},
        /* kOptions */
        {{"↑↓", "move between rows"},
         {"←→ Space", "change the row"},
         {"e", "advanced engine tuning"},
         {"Enter Esc", "back to the models"},
         {"?", "this help"}},
        /* kReviewReady */
        {{"↑↓", "move between models"},
         {"Space", "tick or untick a model"},
         {"Enter", "install what is ticked"},
         {"o  e", "options / advanced engine tuning"},
         {"i", "details of the model"},
         {"w", "the steps the install will run"},
         {"Esc ⌫", "back to the languages"},
         {"?  q", "this help / quit"}},
        /* kReviewRunning */ {{"l", "show or hide the log"}, {"Ctrl+C", "stop now; finished downloads stay"}},
        /* kReviewDone */
        {{"Enter", "finish"}, {"k", "show the API key"}, {"l", "show the log"}, {"?", "this help"}},
        /* kReviewStopped */ {{"Enter q", "quit"}, {"l", "show the log"}, {"?", "this help"}},
        /* kReviewLog */ {{"Enter", "finish"}, {"l", "back to the steps"}},
        /* kDetailsLong */ {{"↑↓", "scroll"}, {"Esc ⌫ i", "back to the list"}, {"?", "this help"}},
        /* kFinish */ {{"Enter", "finish"}, {"l", "show the log"}},
        /* kPolicyFailed */ {{"r", "fetch the terms again"}, {"Esc n", "back to the models"}, {"?", "this help"}},
        /* kPolicyLoading */ {{"Esc n", "back to the models"}, {"?", "this help"}},
        /* kReviewDoneNoKey */ {{"Enter", "finish"}, {"l", "show the log"}},
        /* kPlan */ {{"Esc ⌫ w", "back to the models"}},
        /* kNoSpaceNone */
        {{"p", "read the free space again"}, {"Esc ⌫", "back to the models"}, {"?", "this help"}},
        /* kOptionsFolder */
        {{"↑↓", "move between rows"},
         {"Enter Space ←→", "type another models folder"},
         {"e", "advanced engine tuning"},
         {"Esc", "back to the models"},
         {"?", "this help"}},
        /* kFolderEdit */
        {{"Enter", "check the folder and use it"}, {"Esc", "keep the old folder"}, {"⌫", "delete a character"}},
    };
    return kTable[static_cast<size_t>(k)];
}

// Words the speed column and the details use: shown where they appear
bool has_words(int k) { return k == kReviewReady || k == kDetails || k == kDetailsLong; }

}  // namespace

// The keys of the state the help was opened from, not one list for every page
Element Wizard::help_body() {
    const int k = key_line(before_help_);
    Elements l = {ui::title("Help"), ui::blank()};
    bool says_quit = false;
    for (const HelpRow& r : help_rows(k)) {
        l.push_back(ui::plain(ui::pad(r.key, 14) + r.what));
        says_quit |= std::string_view(r.key).contains('q');
    }
    // q acts in every state: it quits, or says that a step still runs
    if (!says_quit) l.push_back(ui::plain(ui::pad("q", 14) + "quit (not while a step runs)"));
    if (has_words(k)) {
        l.push_back(ui::blank());
        l.push_back(ui::title("Words"));
        l.push_back(ui::plain("token          word piece, about ¾ of a word"));
        l.push_back(ui::plain("write (decode) how fast the answer appears"));
        l.push_back(ui::plain("read (prefill) how fast tona reads your prompt"));
        l.push_back(ui::plain("speed          estimate for this machine, explained in:"));
        l.push_back(ui::plain("               " + ui::docs_link("docs/use/installer.md#speed-estimate")));
    }
    return vbox(l);
}

}  // namespace tona::install
