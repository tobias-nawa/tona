# Server restart and stop

Decision: one rule on every platform. The server starts again after a crash, never after a stop that was asked for,
at most `kRestartBurst` (3) starts within `kRestartWindowSeconds` (600), with `kRestartDelaySeconds` (30) between two
starts. The three numbers are in [`installer/core/unit.h`](../../installer/core/unit.h); the systemd unit and the
supervisor read them. Code: [`engine/client/supervisor.h`](../../engine/client/supervisor.h) (the rule),
[`supervisor_run.cpp`](../../engine/client/supervisor_run.cpp) (processes), [`foreground.cpp`](../../engine/client/foreground.cpp).

## Behavior

| | Linux with systemd | macOS, Windows, Linux without systemd |
|---|---|---|
| Who restarts | the user unit (`Restart=on-failure`) | `tona start --foreground`, which stays as the parent of the server |
| Restarted | exit code other than 0, or a signal other than SIGHUP, SIGINT, SIGTERM, SIGPIPE | the same (Windows: any exit code other than 0) |
| Not restarted | `tona stop`, `systemctl stop`, uninstall, update restart, a clean exit (idle exit) | `tona stop`, the control center, uninstall, update restart, a clean exit (idle exit), Ctrl+C, logoff |
| Pause between starts | `RestartSec=30` | 30 s, ends at once on a stop request |
| Limit | `StartLimitBurst=3` in `StartLimitIntervalSec=600` | 3 starts in 600 s; the verdict comes at the third failure, not after another pause |
| After the limit | unit state `failed` | the supervisor ends; the last line of `server.log` is `Error: the server ended 3 times within 10 minutes and is not started again (last end: exit code 1; <last error of the server>). Start it with tona start. log: <path>`; `tona status`, `tona doctor` and the control center show it as the error of the last start |
| Memory cap | `MemoryHigh`, `MemoryMax`, no swap | none, see below |

While the supervisor waits for the pause, `state/server.restarting` exists: `tona start` ends the waiting supervisor and
starts at once, and the updater counts the server as ended (a unit in auto-restart is not active either).

If the supervisor itself ends without a stop (`kill -9`, a crash), the server ends too: on POSIX the server watches a pipe whose write end only the supervisor holds (`TONA_PARENT_PIPE`, `engine/base/parent_watch.h`; it also covers a supervisor that ended before the watch began) and runs the normal graceful stop when it closes; on Windows the job ends it.

Everything that ends the server on purpose ends the supervisor: `tona stop`, the updater and uninstall send SIGTERM to the
pid of `server.pid` (Windows: set the stop event, below). The supervisor passes the stop on, waits at most 20 s for the
server, then ends it. `tona stop` waits 30 s in all, so it sees the supervisor go.

## macOS: why not launchd `KeepAlive`

| | launchd `KeepAlive` | supervisor in `tona start --foreground` |
|---|---|---|
| Covers a server that `tona start` began | no, only the LaunchAgent's own job | yes, `tona start` and the LaunchAgent run the same command |
| Limit of 3 in 10 minutes | none (`ThrottleInterval` is a minimum gap) | yes |
| `tona stop` | needs `launchctl bootout`, else `KeepAlive` starts it again | SIGTERM to the pid file, as today |
| Testable on Linux | no | yes (`test_supervisor.cpp`) |

The plist keeps `RunAtLoad` only. A `KeepAlive` next to the supervisor would start the supervisor again after it gave up.

## Windows: where the restart lives

Constraints: no administrator, the server must be able to use the GPU of the logged-in desktop, stop when the user signs
out as the Run key does, no new background process.

| Option | Verdict |
|---|---|
| Supervisor in `tona start --foreground` | chosen. That process already exists for every Windows start (the Run key and `tona start` both run it), already holds the job object, and needs no rights. It lives and ends with the user's session. |
| Task Scheduler (restart on failure) | needs a second start path next to the Run key; the restart interval is at least one minute; a stop would have to end the task and not only the process; the limit and its message would be separate code. |
| Windows service | needs administrator to install and runs in session 0, away from the desktop session. |
| `tona-agent` as supervisor | not always installed or running; it has a 128 MB cap by design. |

The supervisor creates the named event `Local\TonaStop-<pid>` (session namespace, default security of the user, so another
user of the PC cannot open or set it), gives its name to the server in `TONA_STOP_EVENT`, and runs the server in a job
object that ends with it. `tona stop` and the updater (`terminate_process`, `proc_win32.cpp`) set the event, wait up to
25 s, then end the process as before. The server's stop thread (`SignalStopGuard`) waits on its own event and on the stop
event, and runs the same teardown as SIGTERM on Linux. A process without such an event (an older version) is ended at once.

Saving at a stop (`TONA_PROMPT_CACHE` set): after the last request ended and before the engines unload, the conversation in VRAM and the entries of the RAM
stash that are not on the SSD yet are written, newest first (`Generator::persist_on_stop`, `cache/stop_save.h`). A file is
written only if writing it is cheaper than computing it again (measured write rate, 250 MB/s until one is known, against
the measured prefill rate) and if it ends within the time that is left; a file that would not end is cancelled and
removed. The time is five sixths of `kServerStopGraceMs` (20 s, `base/stop_event.h`), which is also the source of the
systemd `TimeoutStopSec` and the launchd `ExitTimeOut` (grace plus the kill wait, 25 s); units that were written before
keep their old value until the next setup or update. A second stop signal ends the stop at once without saving. At the
end of a Windows session (logoff, shutdown, console close) the budget is the share of the time the system gives an
application (`SPI_GETWAITTOKILLTIMEOUT`) when that is below the normal budget. A stop that arrives while a request runs
saves the other conversations only; the running one is cancelled.

What the hard stop lost, what a graceful stop keeps:

| Part | Graceful stop (SIGTERM, stop event) | Hard stop |
|---|---|---|
| Prompt checkpoints on the SSD (`TONA_PROMPT_CACHE`) | the conversations worth a file are written first (below); the write in progress completes or is cancelled, no `.tmp` is left; queued writes beyond the budget are dropped (`DiskCacheWriter::abort_writes`, `test_disk_writer.cpp`) | the write in progress stays as a `.tmp` file |
| Expert profile (`TONA_EXPERT_PROFILE_OUT`, set by hand) | written in the destructor of the backend | not written |
| Lookback sessions | stored when a summary is made (`persist.save`), not at exit | same |
| GPU memory, HTTP connections | released by the destructors; clients get a closed connection | the OS reclaims them; the driver may log a reset |

The server writes `Stopped: the server finished its shutdown` as the last line of the log when the teardown ran.
`tools/e2e_cpu.py` checks it after `tona stop`: on Windows it proves that the stop event reached the server and a hard
`TerminateProcess` did not end it.

## Memory cap on macOS and Windows: proposal only

Linux caps the server at the RAM limit of `tona.conf` (`MemoryMax`, soft `MemoryHigh` at 90%). The server also keeps to
`TONA_RAM_GB` itself, so the cap is a second line of defense.

| | Option | Assessment |
|---|---|---|
| Windows | `JOBOBJECT_EXTENDED_LIMIT_INFORMATION.JobMemoryLimit` on the existing job | one line, but it limits commit charge: an allocation fails instead of the server being ended, and pinned GPU host memory counts. Needs a trial on a Windows machine with the largest model before it is worth it. No soft limit like `MemoryHigh`. |
| macOS | none found | launchd resource limits do not cap resident memory on current macOS (unchecked here); the arena governor already reacts to memory pressure. |

Decision: neither is built. The server already keeps to `TONA_RAM_GB` itself, and the Windows job limit fails allocations (including pinned GPU memory) instead of throttling, so it can break a working server; it is tried on the Windows VM only if a server is ever seen to exceed its limit.

## Open points

- The Windows code (job, stop event, console events) compiles only on Windows and is checked by `tools/e2e_cpu.py` there.
