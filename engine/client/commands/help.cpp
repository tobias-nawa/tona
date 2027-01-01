// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "client/commands/help.h"

#include <algorithm>
#include <ostream>

#include "client/agents/agent.h"
#include "client/commands/commands.h"
#include "client/commands/service_cmd.h"

namespace tona::client {

namespace {

struct Row {
    const char* name;
    const char* usage;  // empty: built by a function (the service commands and the agents)
};

// Every option below is what the parser of the command takes (commands.cpp, commands_more.cpp, models_get.cpp,
// transcribe_cmd.cpp, ocr_cmd.cpp, detect_cmd.cpp, update_cmd.cpp, manage_cmd.cpp, service_cmd.cpp, app_cmd.cpp,
// log_cmd.cpp, app/cmd/tona-app/backup.go)
constexpr Row kRows[] = {
    {"top", R"(usage: tona [top] [--url URL] [--tab start|models|settings] [--start]
The control center: server, models and settings on three pages. It starts the server when none answers.
Without a terminal it prints tona status instead.
  --url URL    the server to watch (default: this machine's port)
  --tab PAGE   the page to open first
  --start      start the server when none answers (tona and tona top do this without the option)
Example: tona --tab models
)"},
    {"app", R"(usage: tona app [--browser] [--no-open] [--server-only] [--lan] [--host IP] [url]
Opens the local chat and notes app in a native window and starts the server it needs.
  --browser      open the app in the web browser
  --no-open, --server-only   start without opening anything
  --lan          allow phones and tablets on your network (binds on 0.0.0.0)
  --host IP      bind on one address (default 127.0.0.1)
  url            print the sign-in link
Example: tona app --browser
)"},
    {"backup", R"(usage: tona backup create|verify|restore [options]
Creates, checks or restores a backup of the app data (an encrypted archive when a passphrase file is given).
  create   [--data-dir DIR] [--out FILE|DIR] [--passphrase-file FILE]
  verify   <archive> [--passphrase-file FILE]
  restore  <archive> [--data-dir DIR] [--passphrase-file FILE]
Example: tona backup create --out ~/backups
)"},
    {"setup", R"(usage: tona setup [options]
The guided setup: models, tasks and options. `tona setup --help` prints all of its options.
Example: tona setup
)"},
    {"start", ""},
    {"stop", ""},
    {"restart", ""},
    {"status", R"(usage: tona status [--json]
Server state, model, running conversations and memory. Exit code 3 when the server does not answer.
  --json   one JSON object instead of text
Example: tona status --json
)"},
    {"api", R"(usage: tona api [--show-key] [--json]
The OpenAI and Anthropic endpoints, the active model and the masked API key.
  --show-key   print the whole key
  --json       one JSON object instead of text
Example: tona api --show-key
)"},
    {"models", R"(usage: tona models [--task ID] [--json]
       tona models get <model> [--yes] [--json]
       tona models rm <model> [--yes]
Lists the models: installed, to download, coming; one that does not fit this machine says how much memory it needs.
`get` downloads one after showing its license and size, `rm` removes one from the disk after asking.
  --task ID   only the models for one task (coding, knowledge, documents, ...)
  --yes       download or remove without asking
  --json      JSON instead of text (get: one event per line)
Example: tona models get coder-iq1_m
)"},
    {"licence", R"(usage: tona licence [model]
Tona's license and the third-party licenses; with a model: its license, link, condition and license text.
Example: tona licence coder-iq1_m
)"},
    {"accept", R"(usage: tona accept <model>
Shows the use policy of a model with its license and the known limitations, asks, and records your answer.
Needs a terminal to ask on.
Example: tona accept coder-iq1_m
)"},
    {"use", R"(usage: tona use <model> [--yes] [--no-restart]
Switches the active model; a running server switches live, or restarts when context or agents change.
  --yes          cut running conversations on a restart without asking
  --no-restart   only save the choice
Example: tona use coder-iq1_m
)"},
    {"config", R"(usage: tona config list
       tona config get <key>
       tona config set <key> <value> [--yes] [--no-restart]
Reads and writes the settings (tona config list shows the keys). Agents and context restart the server.
  --yes          cut running conversations on a restart without asking
  --no-restart   only save the value
Example: tona config set agents automatic
)"},
    {"doctor", R"(usage: tona doctor [--answers] [--json]
Checks the machine, the install and the last start; one line each with the fix. Exit code 5 when one is not ok.
  --answers  asks the loaded model five small questions (a tool call, JSON to a schema, a number, a fact from a text,
             a form) and says for each whether the answer is right; needs the server running, takes under a minute
  --json     a JSON list instead of text
Example: tona doctor
)"},
    {"log", R"(usage: tona log [-n LINES]
Prints the last lines of the server log (default 40): the log file, or the journal of the unit under systemd.
  -n LINES   how many lines
Example: tona log -n 100
)"},
    {"memory", R"(usage: tona memory [list|on|off|add|delete|sure|adopt] [--all] [--json]
Project memory of the folder you are in (its git repository, else the folder; on by default): lists, switches on or off, edits.
  on, off      this project; --all every project, also future ones
  add          add <kind> <text>; kind is rule, decision, fact or dead_end; saved as sure
  delete       delete <id>, or --project for everything of this project
  sure         sure <id> marks one entry as sure
  adopt        take over the entries of a folder this project was renamed or moved from
Example: tona memory off
)"},
    {"detect", R"(usage: tona detect [--model FILE.gguf] [--first N] [--json] <file|->...
Does a text carry the Tona mark? Prints the score, the tokens and the verdict for each file; - reads standard input.
  --model FILE   a model whose tokenizer is used (repeatable; default: the installed models)
  --first N      only the first N tokens
  --json         JSON instead of text
Example: tona detect --first 200 essay.txt
)"},
    {"transcribe", R"(usage: tona transcribe <file|-> [options]
Turns speech into text through the local server; - reads standard input.
  --model ID  --language CODE  --out FILE  --url URL
  --format text|json|verbose_json|srt|vtt
  --diarize   speaker labels      --max-speakers N   (1 to 8)
Example: tona transcribe meeting.wav --format srt --out meeting.srt
)"},
    {"ocr", R"(usage: tona ocr <file> [options]
Reads an image or PDF page by page with the document reader of the local server (tona setup, Read scanned documents).
  --format markdown|text|json   (default markdown; json carries the blocks of every page)
  --out FILE  --language CODE  --url URL
Example: tona ocr scan.pdf --out scan.md
)"},
    {"cache", R"(usage: tona cache clear|status [--json]
Shows or clears what is stored about conversations: Lookback's session summaries and the prompt cache files of all
models (also in a TONA_CACHE_DIR outside the install folder), with their size. Only files with our own extension and
header are removed. A running server drops the conversations it holds in memory too.
  --json   JSON instead of text
Example: tona cache status
)"},
    {"claude", ""},
    {"opencode", ""},
    {"junie", ""},
    {"pi", ""},
    {"update", R"(usage: tona update [--check] [--yes] [--rollback] [--again]
Looks for a new release, shows version and size, asks, installs and restarts the server. It goes back by itself
when the new version does not start.
  --check      only look
  --yes        install without asking
  --rollback   go back to the previous version
  --again      install the release you went back from (it is not offered again by itself)
Example: tona update --check
)"},
    {"autostart", R"(usage: tona autostart on|off|status
Whether the server starts at login. `on` starts nothing before the next login; `off` leaves a running server alone.
Example: tona autostart on
)"},
    {"uninstall", R"(usage: tona uninstall [--yes] [--models]
Stops the server and removes the service and the install folder. App data and models stay.
  --yes      do not ask
  --models   remove the models as well
Example: tona uninstall --models
)"},
    {"completions", R"(usage: tona completions bash|zsh|fish|powershell
Prints the tab-completion script of a shell; nothing is installed.
Example: tona completions bash > ~/.local/share/bash-completion/completions/tona
)"},
};

}  // namespace

bool is_help_flag(const std::string& arg) { return arg == "--help" || arg == "-h"; }

std::string command_usage(const std::string& word) {
    const std::string name = word == "license" ? "licence" : word;
    const auto row = std::ranges::find_if(kRows, [&](const Row& r) { return name == r.name; });
    if (row == std::end(kRows)) return {};
    if (*row->usage) return row->usage;
    return is_agent(name) ? agent_usage(name) : service_usage(name);
}

const std::vector<std::string>& command_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const Row& r : kRows) v.emplace_back(r.name);
        return v;
    }();
    return names;
}

bool answer_help(const std::vector<std::string>& args, std::ostream& out) {
    if (args.size() == 2 && args[0] == "help") {  // "tona help start" is "tona start --help"
        const std::string usage = command_usage(args[1]);
        return !usage.empty() && (out << usage, true);
    }
    if (args.size() < 2 || is_agent(args[0]) || args[0] == "setup") return false;
    if (std::none_of(args.begin() + 1, args.end(), is_help_flag)) return false;
    const std::string usage = command_usage(args[0]);
    if (usage.empty()) return false;
    out << usage;
    return true;
}

int usage_error(std::ostream& err, const std::string& word, const std::string& message) {
    err << "tona " << word << ": " << message << "\n" << command_usage(word);
    return kExitUsage;
}

}  // namespace tona::client
