#!/bin/bash
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
# tona-server as a systemd user service (macOS: a background process, no service yet). Called through just (hidden recipes start, stop, install-service) by tona and the installer
#   start      one is already running: nothing; installed service: systemctl --user start; otherwise a transient
#              service (systemd-run) that disappears with stop
#   stop       stop the service; if the server runs as a background process (macOS, Windows): SIGTERM to the PID of the pid file written by start
#   install    set the service up permanently, starts at login
#   uninstall  remove it again
# Settings from the environment (just sets them, also from work/tona.conf): TONA_MODEL, TONA_DRAFTER, TONA_PORT, TONA_CTX,
# TONA_PROFILE, TONA_ARGS, TONA_API_KEY_FILE (default ~/.config/tona/api-key, created on demand; none: no key);
# also passed on to the server: TONA_SEQS, TONA_RAM_GB, TONA_VRAM_GB, TONA_OEA_K0, TONA_ROLE_EFFORT, TONA_CLOCK_HOLD, TONA_PROMPT_CACHE_GB,
# TONA_PREFILL_FP8, TONA_DUMP_DIR.
# TONA_DIAG=1 (a developer's machine): allocation trace (one file per PID) and GPU core dump at a crash, in TONA_DIAG_DIR
# (default work/diag); toolchain/env.sh does the same for every other GPU process, scripts/diag-clean.sh the cleaning
set -euo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
# ExecStartPre of the installed service, without the server settings
if [ "${1:-}" = rotate-diag ]; then
    "$repo/scripts/diag-clean.sh" "${TONA_DIAG_DIR:?}"
    exit 0
fi
unit=tona-server
file=$HOME/.config/systemd/user/$unit.service
port=${TONA_PORT:-8662}
if [[ ! "$port" =~ ^[0-9]+$ ]]; then
    echo "invalid TONA_PORT: $port" >&2
    exit 2
fi
# macOS and Windows (Git Bash) have no systemd: the server is a background process that stop ends via its pid file
case "$(uname -s)" in Darwin | MINGW* | MSYS* | CYGWIN*) bg=1 ;; *) bg=0 ;; esac
# Memory limit as in just run: TONA_RAM_GB (page cache included), else RAM minus 6 GB for the rest of the system
if [ -n "${TONA_RAM_GB:-}" ]; then
    if [[ ! "$TONA_RAM_GB" =~ ^[0-9]+([.][0-9]+)?$ ]]; then
        echo "invalid TONA_RAM_GB: $TONA_RAM_GB" >&2
        exit 2
    fi
    limit=$(awk -v gb="$TONA_RAM_GB" 'BEGIN {printf "%d", gb * 1e9}')
elif [ "$bg" = 1 ]; then
    limit=0  # unused without systemd
elif [ "$(uname -s)" = Darwin ]; then
    limit=$(( $(sysctl -n hw.memsize) / 1073741824 - 6 ))G
else
    limit=$(( $(awk '/^MemTotal:/ {print $2}' /proc/meminfo) / 1048576 - 6 ))G
fi
use_hip=0
if [ "$bg" = 0 ]; then
    case "${TONA_BACKEND:-auto}" in
        hip | hip-*) use_hip=1 ;;
        auto | "") [ -e /dev/kfd ] && use_hip=1 ;;
    esac
fi
envs=("TONA_EXPERT_PROFILE=${TONA_PROFILE:-$repo/work/profile/experts-coder.bin}"
      "TONA_PROMPT_CACHE=$repo/work/prompt-cache")
if [ "$use_hip" = 1 ]; then
    envs=("ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-0}" "${envs[@]}")
fi
for k in TONA_SEQS TONA_RAM_GB TONA_VRAM_GB TONA_OEA_K0 TONA_ROLE_EFFORT TONA_CLOCK_HOLD TONA_PROMPT_CACHE_GB \
         TONA_PREFILL_FP8 TONA_DUMP_DIR TONA_PRIORITY TONA_BACKEND TONA_IDLE_UNLOAD_S TONA_IDLE_EXIT_S TONA_LAZY_LOAD \
         TONA_MODELS_CATALOG TONA_MODELS_DIR; do
    [ -n "${!k:-}" ] && envs+=("$k=${!k}")
done
if [ -z "${TONA_MODELS_CATALOG:-}" ] && [ -z "${TONA_MODELS_DIR:-}" ] && [ -d "$repo/work/models" ]; then
    envs+=("TONA_MODELS_DIR=$repo/work/models")
fi
# A rare fault can only be assigned to a buffer with the trace of the run that crashed and the GPU dump, so
# both are on for every start (research/measurements/2026-10-31-moe-sum-fault.md). The trace costs one line per
# allocation, one file per PID, so no start overwrites another's; the dump (tens of GB) is written only at a crash
# and needs a core limit above 0.
diag=""
if [ -n "${TONA_DIAG:-}" ] && [ "$TONA_DIAG" != 0 ]; then
    diag=${TONA_DIAG_DIR:-$repo/work/diag}
    envs+=("TONA_ALLOC_TRACE=$diag/alloc-trace-%p.txt")
    if [ "$use_hip" = 1 ]; then
        envs+=("TONA_KFD_SMI_LOG=$diag/kfd-smi-%p.log" "HSA_COREDUMP_PATTERN=$diag/gpucore-%p.core")
    fi
fi
# Key for /v1/* (tona reads it for coding agents); if missing, one is generated. Without: TONA_API_KEY_FILE=none
keyfile=${TONA_API_KEY_FILE:-$HOME/.config/tona/api-key}
if [ "$keyfile" != none ] && [ ! -s "$keyfile" ]; then
    mkdir -p "$(dirname "$keyfile")"
    (umask 077 && head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$keyfile")
fi
check_no_newlines() {
    local v
    for v in "$@"; do
        case "$v" in
            *$'\n'* | *$'\r'*)
                echo "newline not allowed in service configuration" >&2
                exit 2
                ;;
        esac
    done
}

# systemd unescapes %% in all unit values, but only expands $ and unescapes $$ in Exec*= lines (systemd.service(5)).
systemd_quote_env() {
    local s=$1
    s=${s//\\/\\\\}
    s=${s//\"/\\\"}
    s=${s//%/%%}
    printf '"%s"' "$s"
}

systemd_quote_exec() {
    local s=$1
    s=${s//\$/\$\$}
    systemd_quote_env "$s"
}

ctx=${TONA_CTX:-262144}
if [[ ! "$ctx" =~ ^[0-9]+$ ]]; then
    echo "invalid TONA_CTX: $ctx" >&2
    exit 2
fi
check_no_newlines "${TONA_DRAFTER:-}" "${TONA_ARGS:-}"
cmd=("$repo/work/build/engine/tona-server" "${TONA_MODEL:?}")
if [ -n "${TONA_DRAFTER:-}" ]; then
    read -r -a drafter_args <<< "$TONA_DRAFTER"
    cmd+=("${drafter_args[@]}")
fi
cmd+=(--port "$port" --ctx "$ctx")
if [ "$keyfile" != none ]; then
    cmd+=(--api-key-file "$keyfile")
fi
if [ -n "${TONA_ARGS:-}" ]; then
    read -r -a extra_args <<< "$TONA_ARGS"
    cmd+=("${extra_args[@]}")
fi
status() { curl -sf -m 1 "http://127.0.0.1:$port/status"; }
# Port of the running service (empty: none active); stop and start only touch a service on their own port
unit_port() {
    command -v systemctl >/dev/null || return 0
    systemctl --user -q is-active $unit 2>/dev/null || return 0
    systemctl --user show $unit -p ExecStart --value | grep -o -- '--port [0-9]*' | head -1 | cut -d' ' -f2
}

# PID to signal on stop. Any local process can listen on the port and answer /status with any PID (0 is our whole
# process group, 1 is init), so the PID is only used when ps says the process is a tona-server: the pid file written
# by start first, the /status PID only for a server started in a terminal (just run) that has no pid file.
# ps -o comm= is the check macOS, Linux and Git Bash share; a Windows PID that the Git Bash ps does not list is refused.
is_tona_server() {
    local comm
    [[ "$1" =~ ^[0-9]+$ ]] && [ "$1" -gt 1 ] || return 1
    comm=$(ps -p "$1" -o comm= 2>/dev/null) || return 1
    comm=$(basename "${comm// /}")
    [ "$comm" = tona-server ] || [ "$comm" = tona-server.exe ]
}
own_server_pid() {
    local pid
    for pid in "$(cat "$repo/work/tona-server.pid" 2>/dev/null || true)" \
               "$(status 2>/dev/null | sed -n 's/.*"pid":\([0-9]*\).*/\1/p' || true)"; do
        if is_tona_server "$pid"; then echo "$pid"; return 0; fi
    done
    return 1
}

if [ "$bg" = 1 ] && { [ "${1:-}" = install ] || [ "${1:-}" = uninstall ]; }; then
    echo "no service on macOS or Windows yet (launchd, Task Scheduler): tona start runs the server until tona stop" >&2
    exit 1
fi
case "${1:-}" in
start)
    if status >/dev/null; then echo "already running on port $port"; exit 0; fi
    if p=$(unit_port) && [ -n "$p" ]; then
        echo "tona-server already runs as a service on port $p; only one fits on the GPU (first: just port=$p stop)" >&2
        exit 1
    fi
    if [ "$bg" = 1 ]; then
        # no systemd (launchd comes with the release): a background process that stop ends via its pid file
        log=$repo/work/tona-server.log
        cd "$repo"
        nohup env "${envs[@]}" "${cmd[@]}" >"$log" 2>&1 </dev/null &
        echo $! >"$repo/work/tona-server.pid"
        echo "started on port $port (progress: tona, log: $log)"
        exit 0
    elif [ -f "$file" ]; then
        systemctl --user start $unit
    else
        systemctl --user reset-failed $unit 2>/dev/null || true
        if [ -n "$diag" ]; then mkdir -p "$diag"; "$repo/scripts/diag-clean.sh" "$diag"; fi
        args=()
        for e in "${envs[@]}"; do args+=(-E "$e"); done
        if [ -n "$diag" ]; then args+=(-p LimitCORE=infinity); fi
        systemd-run --user --unit=$unit --collect -q -p MemoryMax="$limit" -p MemorySwapMax=0 \
            --working-directory="$repo" "${args[@]}" "${cmd[@]}"
    fi
    echo "started on port $port (progress: tona, log: journalctl --user -u $unit -f)"
    ;;
alive)
    # exit 0 while the server process that start made is running (the readiness poll of the trial run asks)
    if [ "$bg" = 1 ]; then
        pid=$(cat "$repo/work/tona-server.pid" 2>/dev/null) && [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null || exit 1
        # an exited server that nobody reaped (a container without an init process) still answers kill -0
        if [ -r "/proc/$pid/stat" ]; then state=$(sed 's/.*) //' "/proc/$pid/stat" | cut -c1); [ "$state" != Z ]; fi
    else
        [ "$(unit_port)" = "$port" ]
    fi
    ;;
log)
    # the last lines of what the server printed
    if [ "$bg" = 1 ]; then
        tail -n 20 "$repo/work/tona-server.log" 2>/dev/null || true
    else
        journalctl --user -u $unit -n 20 --no-pager 2>/dev/null || true
    fi
    ;;
stop)
    if [ "$(unit_port)" = "$port" ]; then
        systemctl --user stop $unit
        echo "stopped"
    elif pid=$(own_server_pid); then
        # a native Windows process has a Windows PID that kill of Git Bash does not know
        if [ "$bg" = 1 ] && command -v taskkill >/dev/null && taskkill //PID "$pid" //F >/dev/null 2>&1; then :; else kill "$pid"; fi
        echo "stop sent to PID $pid"
    else
        echo "no server on port $port"
    fi
    ;;
install)
    check_no_newlines "$repo" "$port" "$limit" "$diag" "${envs[@]}" "${cmd[@]}"
    if systemctl --user -q is-active $unit && [ ! -f "$file" ]; then systemctl --user stop $unit; fi
    mkdir -p "$(dirname "$file")"
    exec_start=""
    for arg in "${cmd[@]}"; do
        q=$(systemd_quote_exec "$arg")
        exec_start="${exec_start:+$exec_start }$q"
    done
    {
        echo "# generated by scripts/tona-service.sh; to change: tona setup with other settings"
        echo "[Unit]"
        echo "Description=tona-server (local LLM engine, port $port)"
        echo "StartLimitIntervalSec=600"
        echo "StartLimitBurst=3"
        echo "[Service]"
        printf 'WorkingDirectory=%s\n' "${repo//%/%%}"
        # systemd expands %p in a unit file (to the unit prefix), so a literal %p is written as %%p
        for e in "${envs[@]}"; do printf 'Environment=%s\n' "$(systemd_quote_env "$e")"; done
        if [ -n "$diag" ]; then
            printf 'ExecStartPre=%s rotate-diag\n' "$(systemd_quote_exec "$repo/scripts/tona-service.sh")"
            printf 'Environment=%s\n' "$(systemd_quote_env "TONA_DIAG_DIR=$diag")"
            echo "LimitCORE=infinity"
        fi
        printf 'ExecStart=%s\n' "$exec_start"
        echo "MemoryMax=$limit"
        echo "MemorySwapMax=0"
        echo "Restart=on-failure"
        echo "RestartSec=30"
        echo "[Install]"
        echo "WantedBy=default.target"
    } > "$file"
    systemctl --user daemon-reload
    systemctl --user enable --now $unit
    echo "installed: $file, starts at login from now on"
    ;;
uninstall)
    systemctl --user disable --now $unit 2>/dev/null || true
    rm -f "$file"
    systemctl --user daemon-reload
    echo "removed"
    ;;
*)
    echo "Usage: $0 start|stop|install|uninstall" >&2
    exit 2
    ;;
esac
