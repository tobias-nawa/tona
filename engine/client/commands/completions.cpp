// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// tona completions bash|zsh|fish|powershell: print shell tab-completion scripts to stdout.
#include <ostream>
#include <string>
#include <vector>

#include "client/commands/commands.h"
#include "client/commands/commands_internal.h"
#include "client/commands/help.h"

namespace tona::client {

namespace {

constexpr const char* kBash = R"(# bash completion for tona
_tona_completions() {
    local cur prev cmd
    COMPREPLY=()
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    cmd="${COMP_WORDS[1]}"

    local commands="top app setup start stop restart status api models licence accept use config doctor log memory detect transcribe ocr cache backup claude opencode junie pi update autostart uninstall completions help"

    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "${commands} --help --version" -- "${cur}") )
        return 0
    fi

    case "${cmd}" in
        top)
            COMPREPLY=( $(compgen -W "--url --tab --start" -- "${cur}") )
            ;;
        app)
            COMPREPLY=( $(compgen -W "--browser --no-open --server-only --lan --host --tls-cert --tls-key --public-url --qr url" -- "${cur}") )
            ;;
        setup)
            COMPREPLY=( $(compgen -W "--yes --models --print --json --dry-run --help" -- "${cur}") )
            ;;
        status|doctor)
            COMPREPLY=( $(compgen -W "--json" -- "${cur}") )
            ;;
        log)
            COMPREPLY=( $(compgen -W "-n" -- "${cur}") )
            ;;
        api)
            COMPREPLY=( $(compgen -W "--show-key --json" -- "${cur}") )
            ;;
        models)
            if [[ "${prev}" == "get" ]]; then
                COMPREPLY=( $(compgen -W "--yes --json" -- "${cur}") )
            else
                COMPREPLY=( $(compgen -W "get --task --json" -- "${cur}") )
            fi
            ;;
        use)
            COMPREPLY=( $(compgen -W "--yes --no-restart" -- "${cur}") )
            ;;
        config)
            COMPREPLY=( $(compgen -W "get set list --yes --no-restart" -- "${cur}") )
            ;;
        detect)
            COMPREPLY=( $(compgen -W "--model --first --json" -- "${cur}") )
            ;;
        transcribe)
            COMPREPLY=( $(compgen -W "--model --language --format --diarize --max-speakers --out --url" -- "${cur}") )
            ;;
        ocr)
            COMPREPLY=( $(compgen -W "--format --out --model --url" -- "${cur}") )
            ;;
        cache)
            COMPREPLY=( $(compgen -W "clear status --json" -- "${cur}") )
            ;;
        backup)
            COMPREPLY=( $(compgen -W "create verify restore --data-dir --out --passphrase-file" -- "${cur}") )
            ;;
        update)
            COMPREPLY=( $(compgen -W "--check --yes --rollback" -- "${cur}") )
            ;;
        autostart)
            COMPREPLY=( $(compgen -W "on off status" -- "${cur}") )
            ;;
        uninstall)
            COMPREPLY=( $(compgen -W "--yes --models" -- "${cur}") )
            ;;
        completions)
            COMPREPLY=( $(compgen -W "bash zsh fish powershell" -- "${cur}") )
            ;;
    esac
}
complete -F _tona_completions tona
)";

constexpr const char* kZsh = R"(#compdef tona
_tona() {
    local -a commands
    commands=(
        'top:open the terminal control center'
        'app:open the local chat and notes app'
        'setup:run the guided setup'
        'start:start the local server'
        'stop:stop the local server'
        'restart:restart the local server'
        'status:show server, model and memory status'
        'api:show OpenAI and Anthropic endpoints and API key'
        'models:list or download models'
        'licence:show the license of a model'
        'accept:review and accept a model use policy'
        'use:switch the active model'
        'config:read or update settings'
        'doctor:check GPU drivers, permissions and setup'
        'log:print the last lines of the server log'
        'memory:list, switch on or off, and edit project memory'
        'detect:check whether text carries the Tona mark'
        'transcribe:transcribe audio to text locally'
        'ocr:run local OCR on an image or PDF'
        'cache:inspect or clear Lookback session cache'
        'backup:create, verify, or restore a workspace backup'
        'claude:launch Claude Code against the local server'
        'opencode:launch OpenCode against the local server'
        'junie:launch Junie against the local server'
        'pi:launch Pi against the local server'
        'update:check for and install a signed release'
        'autostart:configure starting the server at login'
        'uninstall:remove Tona'
        'completions:print shell tab-completion script'
        'help:show command usage'
    )

    if (( CURRENT == 2 )); then
        _describe 'command' commands
        return
    fi

    case "$words[2]" in
        top) _arguments '--url[server URL]:url:' '--tab[initial tab]:tab:(start models settings)' '--start[start server if down]' ;;
        app) _arguments '--browser[open in the web browser]' '--no-open[do not open a window or browser]' '--server-only[headless server with QR code]' '--lan[listen on LAN for phone access]' '--host[bind IP address]:ip:' '--tls-cert[TLS certificate PEM]:file:_files' '--tls-key[TLS key PEM]:file:_files' '--public-url[reverse-proxy URL]:url:' '--qr[print Unicode QR code]' '1:action:(url)' ;;
        setup) _arguments '--yes[accept defaults]' '--models[model ids]:models:' '--print[print plan]' '--json[JSON output]' '--dry-run[no changes]' '--help[show help]' ;;
        status|doctor) _arguments '--json[JSON output]' ;;
        log) _arguments '-n[number of lines]:lines:' ;;
        api) _arguments '--show-key[reveal API key]' '--json[JSON output]' ;;
        models) _arguments '1:subcommand:(get)' '--task[filter by task]:task:' '--yes[skip confirmation]' '--json[JSON output]' ;;
        use) _arguments '--yes[skip confirmation]' '--no-restart[do not restart server]' ;;
        config) _arguments '1:action:(get set list)' '--yes[skip confirmation]' '--no-restart[do not restart server]' ;;
        detect) _arguments '--model[model GGUF]:file:_files' '--first[tokens to check]:count:' '--json[JSON output]' '*:file:_files' ;;
        transcribe) _arguments '--model[speech model]:model:' '--language[language code]:lang:' '--format[output format]:format:(text json verbose_json srt vtt)' '--diarize[add speaker labels]' '--max-speakers[speaker cap]:count:' '--out[output file]:file:_files' '--url[server URL]:url:' '1:file:_files' ;;
        ocr) _arguments '--format[output format]:format:(markdown text json)' '--out[output file]:file:_files' '--language[language hint]:code:' '--url[server URL]:url:' '1:file:_files' ;;
        cache) _arguments '1:action:(clear status)' '--json[JSON output]' ;;
        backup) _arguments '1:action:(create verify restore)' '--data-dir[workspace data directory]:dir:_files -/' '--out[destination file or folder]:path:_files' '--passphrase-file[passphrase file]:file:_files' '*:archive:_files' ;;
        update) _arguments '--check[check for updates without installing]' '--yes[skip confirmation]' '--rollback[roll back to previous version]' ;;
        autostart) _values 'state' on off status ;;
        uninstall) _arguments '--yes[skip confirmation]' '--models[also remove downloaded models]' ;;
        completions) _values 'shell' bash zsh fish powershell ;;
    esac
}
if [ "$funcstack[1]" = "_tona" ]; then
    _tona "$@"
else
    compdef _tona tona
fi
)";

constexpr const char* kFish = R"(# fish completion for tona
complete -c tona -f
complete -c tona -n "__fish_use_subcommand" -a top -d 'Open the terminal control center'
complete -c tona -n "__fish_use_subcommand" -a app -d 'Open the local chat and notes app'
complete -c tona -n "__fish_use_subcommand" -a setup -d 'Run the guided setup'
complete -c tona -n "__fish_use_subcommand" -a start -d 'Start the local server'
complete -c tona -n "__fish_use_subcommand" -a stop -d 'Stop the local server'
complete -c tona -n "__fish_use_subcommand" -a restart -d 'Restart the local server'
complete -c tona -n "__fish_use_subcommand" -a status -d 'Show server, model and memory status'
complete -c tona -n "__fish_use_subcommand" -a api -d 'Show OpenAI and Anthropic endpoints and API key'
complete -c tona -n "__fish_use_subcommand" -a models -d 'List or download models'
complete -c tona -n "__fish_use_subcommand" -a licence -d 'Show the license of a model'
complete -c tona -n "__fish_use_subcommand" -a accept -d 'Review and accept a model use policy'
complete -c tona -n "__fish_use_subcommand" -a use -d 'Switch the active model'
complete -c tona -n "__fish_use_subcommand" -a config -d 'Read or update settings'
complete -c tona -n "__fish_use_subcommand" -a doctor -d 'Check GPU drivers, permissions and setup'
complete -c tona -n "__fish_use_subcommand" -a log -d 'Print the last lines of the server log'
complete -c tona -n "__fish_seen_subcommand_from log" -s n -d 'Number of lines'
complete -c tona -n "__fish_use_subcommand" -a memory -d 'List, switch on or off, and edit project memory'
complete -c tona -n "__fish_use_subcommand" -a detect -d 'Check whether text carries the Tona mark'
complete -c tona -n "__fish_use_subcommand" -a transcribe -d 'Transcribe audio to text locally'
complete -c tona -n "__fish_use_subcommand" -a ocr -d 'Run local OCR on an image or PDF'
complete -c tona -n "__fish_use_subcommand" -a cache -d 'Inspect or clear Lookback session cache'
complete -c tona -n "__fish_use_subcommand" -a backup -d 'Create, verify, or restore a workspace backup'
complete -c tona -n "__fish_use_subcommand" -a claude -d 'Launch Claude Code against the local server'
complete -c tona -n "__fish_use_subcommand" -a opencode -d 'Launch OpenCode against the local server'
complete -c tona -n "__fish_use_subcommand" -a junie -d 'Launch Junie against the local server'
complete -c tona -n "__fish_use_subcommand" -a pi -d 'Launch Pi against the local server'
complete -c tona -n "__fish_use_subcommand" -a update -d 'Check for and install a signed release'
complete -c tona -n "__fish_use_subcommand" -a autostart -d 'Configure starting the server at login'
complete -c tona -n "__fish_use_subcommand" -a uninstall -d 'Remove Tona'
complete -c tona -n "__fish_use_subcommand" -a completions -d 'Print shell tab-completion script'
complete -c tona -n "__fish_use_subcommand" -a help -d 'Show command usage'
complete -c tona -n "__fish_use_subcommand" -l version -d 'Show version, platform and backend'
complete -c tona -n "__fish_seen_subcommand_from status doctor api models detect setup" -l json -d 'Machine-readable JSON output'
complete -c tona -n "__fish_seen_subcommand_from api" -l show-key -d 'Reveal the API key'
complete -c tona -n "__fish_seen_subcommand_from app" -l browser -d 'Open in the web browser'
complete -c tona -n "__fish_seen_subcommand_from app" -l no-open -d 'Do not open a window or browser'
complete -c tona -n "__fish_seen_subcommand_from app" -a url -d 'Print the sign-in URL'
complete -c tona -n "__fish_seen_subcommand_from models" -a get -d 'Download a model'
complete -c tona -n "__fish_seen_subcommand_from models" -l task -d 'Filter models by task'
complete -c tona -n "__fish_seen_subcommand_from use config update uninstall setup models" -l yes -d 'Skip confirmation'
complete -c tona -n "__fish_seen_subcommand_from use config" -l no-restart -d 'Do not restart the server'
complete -c tona -n "__fish_seen_subcommand_from config" -a 'get set list'
complete -c tona -n "__fish_seen_subcommand_from update" -l check -d 'Check for updates without installing'
complete -c tona -n "__fish_seen_subcommand_from update" -l rollback -d 'Roll back to previous version'
complete -c tona -n "__fish_seen_subcommand_from autostart" -a 'on off status'
complete -c tona -n "__fish_seen_subcommand_from uninstall" -l models -d 'Also remove downloaded models'
complete -c tona -n "__fish_seen_subcommand_from completions" -a 'bash zsh fish powershell'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l model -d 'Speech model id'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l language -d 'Language code'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l format -a 'text json verbose_json srt vtt' -d 'Output format'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l diarize -d 'Label speakers'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l max-speakers -d 'Maximum speakers (1-8)'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l out -d 'Write output to file'
complete -c tona -n "__fish_seen_subcommand_from transcribe" -l url -d 'Server URL'
complete -c tona -n "__fish_seen_subcommand_from ocr" -l format -a 'markdown text json' -d 'Output format'
complete -c tona -n "__fish_seen_subcommand_from ocr" -l out -d 'Write output to file'
complete -c tona -n "__fish_seen_subcommand_from ocr" -l language -d 'Language hint'
complete -c tona -n "__fish_seen_subcommand_from ocr" -l url -d 'Server URL'
complete -c tona -n "__fish_seen_subcommand_from cache" -a 'clear status'
complete -c tona -n "__fish_seen_subcommand_from cache" -l json -d 'Machine-readable JSON output'
complete -c tona -n "__fish_seen_subcommand_from backup" -a 'create verify restore'
complete -c tona -n "__fish_seen_subcommand_from backup" -l data-dir -d 'Workspace data directory'
complete -c tona -n "__fish_seen_subcommand_from backup" -l out -d 'Destination file or folder'
complete -c tona -n "__fish_seen_subcommand_from backup" -l passphrase-file -d 'Passphrase file'
)";

constexpr const char* kPowerShell = R"(# PowerShell completion for tona
Register-ArgumentCompleter -Native -CommandName tona -ScriptBlock {
    param($wordToComplete, $commandAst, $cursorPosition)
    $elements = $commandAst.CommandElements
    $commands = @(
        'top', 'app', 'setup', 'start', 'stop', 'restart', 'status', 'api',
        'models', 'licence', 'accept', 'use', 'config', 'doctor', 'log', 'memory', 'detect', 'transcribe', 'ocr', 'cache', 'backup',
        'claude', 'opencode', 'junie', 'pi', 'update', 'autostart',
        'uninstall', 'completions', 'help', '--version', '--help'
    )
    if ($elements.Count -le 1 -or ($elements.Count -eq 2 -and $wordToComplete -ne '')) {
        $pool = $commands
    } else {
        $sub = $elements[1].Extent.Text
        $pool = switch ($sub) {
            'top'         { @('--url', '--tab', '--start') }
            'app'         { @('--browser', '--no-open', '--server-only', '--lan', '--host', '--tls-cert', '--tls-key', '--public-url', '--qr', 'url') }
            'setup'       { @('--yes', '--models', '--print', '--json', '--dry-run', '--help') }
            'status'      { @('--json') }
            'doctor'      { @('--json') }
            'log'         { @('-n') }
            'api'         { @('--show-key', '--json') }
            'models'      { @('get', '--task', '--yes', '--json') }
            'use'         { @('--yes', '--no-restart') }
            'config'      { @('get', 'set', 'list', '--yes', '--no-restart') }
            'detect'      { @('--model', '--first', '--json') }
            'transcribe'  { @('--model', '--language', '--format', '--diarize', '--max-speakers', '--out', '--url') }
            'ocr'         { @('--format', '--out', '--language', '--url') }
            'cache'       { @('clear', 'status', '--json') }
            'backup'      { @('create', 'verify', 'restore', '--data-dir', '--out', '--passphrase-file') }
            'update'      { @('--check', '--yes', '--rollback') }
            'autostart'   { @('on', 'off', 'status') }
            'uninstall'   { @('--yes', '--models') }
            'completions' { @('bash', 'zsh', 'fish', 'powershell') }
            default       { @() }
        }
    }
    $pool | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
        [System.Management.Automation.CompletionResult]::new($_, $_, 'ParameterValue', $_)
    }
}
)";

const char* script_for(const std::string& shell) {
    if (shell == "bash") return kBash;
    if (shell == "zsh") return kZsh;
    if (shell == "fish") return kFish;
    if (shell == "powershell") return kPowerShell;
    return nullptr;
}

}  // namespace

int run_completions(const std::vector<std::string>& args, Io& io) {
    if (args.size() != 1) {
        return usage_error(*io.err, "completions", "expected one shell");
    }
    const char* script = script_for(args[0]);
    if (!script) {
        return usage_error(*io.err, "completions",
                           "unknown shell '" + args[0] + "' (expected: bash, zsh, fish, powershell)");
    }
    *io.out << script;
    return kExitOk;
}

}  // namespace tona::client
