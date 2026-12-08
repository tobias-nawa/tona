# Working on a shared machine: rules and traps

Builds, speed runs, quality runs, a desktop and the user's own server often share one machine. Each rule comes from a
failure (date given). Queue and guard: [testing.md](testing.md#speed-comparison-scriptsabpy); run sizes:
[measurement.md](measurement.md).

The rules apply whenever more than one job can touch the GPU, CPU or page cache. On a machine only one agent uses, the
queue is optional; the rest holds: no concurrent second GPU job and no build during a timed speed measurement (bounded builds alongside quality or golden runs are fine), no blocking HIP call while the
megakernel waits, stop processes by PID, own port (8662 is this repository's default).

## The queue

- **Every build and every GPU program goes through `scripts/gpu_queue.py --kind <exclusive|gpu|cpu> --label <x> --
  <cmd>`**: `exclusive` for speed measurements, `gpu` for quality, golden and correctness runs, `cpu` for builds and
  CPU-only work.
- **No bypass**, not even to "check a flag": never start `ab.py`, `tona-server` or another GPU program outside the
  queue, never pass `--no-lock`, never set `TONA_GPU_LOCK_HELD` or `TONA_CPU_LOCK_HELD` by hand. Read `--help` or the
  argument checks instead. (2026-11-16/17: a check run outside the queue collided with an exclusive run: out of
  memory, disturbed rounds.)
- **Every git worktree queues at the main checkout's lock** (`git rev-parse --git-common-dir`); no worktree gets its own
  `work/` with its own lock. (2026-11-17: one did and ran GPU jobs beside others.)
  This holds for every path to the lock: `scripts/gpu-lock.sh` and `scripts/ab.py` take it from
  `scripts/gpu_queue.py --lock-path`, and the queue refuses (exit 2) any other lock file inside the repository.
  (2026-11-30: a worktree's own `work/gpu.lock` let two jobs take 25 and 30 GB of GTT.)
- **A `gpu` or `exclusive` job starts on a free GPU.** The queue waits up to 120 s until the VRAM and GTT of earlier
  jobs are back at the desktop level, then stops with exit 75 and names the holders (PID and command). What is left of
  a job's process group is stopped (SIGTERM, then SIGKILL) when the job ends. `TONA_GPU_FREE_CHECK=0` skips the check.
- **`cpu` jobs run side by side**: up to `TONA_QUEUE_CPU_SLOTS` of them (default 2), each with
  `CMAKE_BUILD_PARALLEL_LEVEL` set to cores / slots unless you set it. An `exclusive` job waits for all of them and blocks
  them; `gpu` jobs are unchanged.
- **One build at a time per build directory.** `cpu` jobs run side by side, so two builds of one tree can meet: the
  recipes of the `justfile` run cmake through `scripts/build-lock.sh <dir>`, an exclusive flock on `<dir>/.tona-build.lock`
  (builds of other directories are not held up). Run your own cmake or ninja on a shared directory the same way.
  (2026-12-01: two builds of one directory rewrote the same object files; the second link failed on a half-written one.)
- **Never build while a speed measurement runs** (compiling distorts tok/s). The queue orders a build only as a `cpu`
  job.

## Telling when another run is done

- **An empty queue does not mean a run is over.** A long run (scale run, agentic eval) is several queue jobs with gaps.
  Wait for an explicit marker the other run writes after its last job (a `DONE` file in its run directory), not for an
  empty queue or a missing process. (2026-11-18: an agentic eval almost started in a gap of the scale run and would
  have evicted the page cache the next block measured.)
- **Files read during a page-cache measurement change it**: no large reads (traces, models, archives) while an R8 or
  any cold-path run measures.

## The desktop

- A `gpu` or `exclusive` job waits while somebody uses the desktop and is stopped (queue exit 75) when somebody comes
  back; a monitor woken to the lock screen does not count ([testing.md](testing.md), `scripts/desktop_guard.py`). Exit
  75: requeue the same job later (the round is lost, not wrong) and note it in the measurement file. (2026-11-17: a
  queued run took 13.6 of 16.3 GB VRAM while somebody worked; the desktop died with "Not enough memory for command
  submission".)
- `TONA_DESKTOP_GUARD=off` only when the owner of the machine explicitly allows a run beside their work.
- No VRAM-pressure tests (balloons, a second GPU program that fills VRAM) on the GPU that drives the desktop without a
  reserve and the owner's consent. (2026-11-15: such a test ended the desktop session.)
- The desktop's VRAM grows with uptime and open programs (1.4 GB after a reboot, 2 to 3 GB later on the RX 9060 XT
  machine) and long-context prefill depends on the expert slots that fit: write the desktop VRAM and the slot count of
  every server start into the measurement file.

## Processes and files

- **Stop processes by PID only, and only the ones you started.** `pkill -f <pattern>` also matches other people's
  servers and the shell that runs it. Record the PIDs you start; stop only those.
- **Delete nothing you have not checked.** Before you remove files that are not yours alone (a shared machine's
  directories, other worktrees, logs, model copies, caches): list the contents, find each result, log and script in the
  repository (a measurement file, a commit) or in a pinned source it can be rebuilt from, commit what is missing first
  (aggregates, no private data), then delete and say what you checked. When in doubt, keep it.
- Test servers on a free port chosen at start (`just _free-port`), never a fixed one and never the port of the machine
  owner's server; with a fixed port, two workers end up talking to each other's server.
- Run test servers under `systemd-run --user --scope -p MemoryMax=<class> -p MemorySwapMax=0`, so a runaway server
  cannot swap the desktop.
- Large files (models, builds, traces, benchmark data) under `work/` (ignored) or `/var/tmp`, never `/tmp` where it
  is RAM.
- **A build directory belongs to one worktree.** A CMake cache from another worktree points at that worktree's sources
  (configure fails, or the wrong sources build). Give every worktree its own (`just build_dir=<dir>
  installer_dir=<dir2> ...`).
- A golden check refuses a build that is older than its sources ("the build is stale"); rebuild, do not touch the
  timestamps.

## Comparisons

- **A yardstick gets the machine too:** when Tona runs with all physical cores, so does the engine it is compared with
  (`scripts/baseline.sh` takes the physical core count; 2026-11-18: llama.cpp was still pinned to the previous CPU's 6
  threads).
- **Agentic evals with greedy decoding: a retry repeats the answer.** When a model loops and the client times out, it
  resends the same request and a deterministic server answers identically until the task's wall cap. Stop a task at its
  first client timeout and at a wall cap, the same for every arm, and count "loop/timeout" as a model failure, separate
  from infrastructure failures. (2026-11-18: one SWE task repeated an identical 38,846-token loop 11 times in two
  hours.)
