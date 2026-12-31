# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import fcntl
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import gpu_queue
import pytest
from conftest import ROOT


@pytest.fixture(autouse=True)
def _outside_a_queue_job(monkeypatch):
    # `just test` itself runs as a queue job; its held markers would make these tests refuse or skip the queue.
    monkeypatch.delenv("TONA_GPU_LOCK_HELD", raising=False)
    monkeypatch.delenv("TONA_CPU_LOCK_HELD", raising=False)
    monkeypatch.setenv("TONA_GPU_FREE_CHECK", "0")  # what the real card holds must not decide these tests


def test_tickets_are_numbered_in_order_and_dead_ones_dropped(tmp_path):
    q = tmp_path / "gpu.lock.queue"
    a = gpu_queue.draw(q, "a")
    b = gpu_queue.draw(q, "b")
    assert [t[2] for t in gpu_queue.tickets(q)] == [a, b]
    dead = q / "0000000000-999999999.ticket"  # a PID that does not exist
    dead.write_text("x\n0\n")
    assert dead not in [t[2] for t in gpu_queue.tickets(q)]
    assert not dead.exists()


def test_wait_turn_returns_only_for_the_oldest_live_ticket(tmp_path, monkeypatch):
    q = tmp_path / "gpu.lock.queue"
    first = gpu_queue.draw(q, "first")
    second = gpu_queue.draw(q, "second")
    monkeypatch.setattr(gpu_queue, "POLL_S", 0.01)
    done = threading.Event()
    t = threading.Thread(target=lambda: (gpu_queue.wait_turn(q, second), done.set()))
    t.start()
    time.sleep(0.1)
    assert not done.is_set()  # first is still in line
    first.unlink()
    t.join(2)
    assert done.is_set()


def test_run_holds_the_lock_and_sets_the_held_variable(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("TONA_GPU_LOCK", str(lock))
    monkeypatch.delenv("TONA_GPU_LOCK_HELD", raising=False)
    out = tmp_path / "out"
    code = (
        "import fcntl, os, sys; "
        f"fd = open({str(lock)!r}, 'a'); "
        "busy = False\n"
        "try: fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n"
        "except BlockingIOError: busy = True\n"
        f"open({str(out)!r}, 'w').write(os.environ.get('TONA_GPU_LOCK_HELD', '') + ' ' + str(busy))"
    )
    assert gpu_queue.main(["--", sys.executable, "-c", code]) == 0
    assert out.read_text() == "1 True"  # the child sees the lock held (by its parent) and the variable set
    assert not list((tmp_path / "gpu.lock.queue").glob("*.ticket"))  # the ticket is gone afterwards


def test_an_outer_holder_runs_the_command_directly(tmp_path, monkeypatch):
    monkeypatch.setenv("TONA_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("TONA_GPU_LOCK_HELD", "1")
    assert gpu_queue.main(["--", sys.executable, "-c", "pass"]) == 0
    assert not (tmp_path / "gpu.lock.queue").exists()


SCRIPT = str(ROOT / "scripts" / "gpu_queue.py")


def _wait_path(path: Path, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        assert time.monotonic() < deadline, f"timed out waiting for {path}"
        time.sleep(0.01)


def _wait_ticket(qdir: Path, pid: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not list(qdir.glob(f"*-{pid}.ticket")):
        assert time.monotonic() < deadline, f"timed out waiting for ticket of pid {pid}"
        time.sleep(0.01)


def _cleanup_procs(*procs: subprocess.Popen) -> None:
    for p in procs:
        if p.poll() is None:
            p.kill()
            p.wait(5)


def _start(env, log, name, kind="exclusive", gate=None):
    """Spawn a queued job writing `name` (and `name.lower()` when `kind != 'exclusive_short'`).
    `gate` is an optional `(started_path, release_path)` pair for deterministic coordination."""
    start_mark, end_mark = name if isinstance(name, tuple) else (name, name.lower())
    lines = ["import pathlib, time", f"open({str(log)!r}, 'a').write({start_mark!r})"]
    if gate is not None:
        started, release = gate
        if started is not None:
            lines.append(f"pathlib.Path({str(started)!r}).write_text('1')")
        if release is not None:
            lines.append("deadline = time.monotonic() + 10.0")
            lines.append(
                f"while not pathlib.Path({str(release)!r}).exists() and time.monotonic() < deadline: time.sleep(0.01)"
            )
    if end_mark:
        lines.append(f"open({str(log)!r}, 'a').write({end_mark!r})")
    return subprocess.Popen(
        [sys.executable, SCRIPT, "--kind", kind, "--", sys.executable, "-c", "\n".join(lines)],
        env=env,
    )


def test_two_callers_run_in_arrival_order(tmp_path):
    lock = tmp_path / "gpu.lock"
    qdir = gpu_queue.queue_dir(lock)
    log = tmp_path / "log"
    env = {k: v for k, v in os.environ.items() if k != "TONA_GPU_LOCK_HELD"}
    env["TONA_GPU_LOCK"] = str(lock)
    a_started, a_release = tmp_path / "a.started", tmp_path / "a.release"
    procs: list[subprocess.Popen] = []
    try:
        first = _start(env, log, ("A", ""), gate=(a_started, a_release))
        procs.append(first)
        _wait_path(a_started)
        second = _start(env, log, ("B", ""))
        procs.append(second)
        _wait_ticket(qdir, second.pid)
        third = _start(env, log, ("C", ""))
        procs.append(third)
        _wait_ticket(qdir, third.pid)
        a_release.write_text("1")
        for p in procs:
            assert p.wait(10) == 0
    finally:
        a_release.touch()
        _cleanup_procs(*procs)
    assert log.read_text() == "ABC"


def test_status_lists_the_line(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv("TONA_GPU_LOCK", str(lock))
    gpu_queue.draw(gpu_queue.queue_dir(lock), "build")
    assert gpu_queue.main(["--status"]) == 0
    out = capsys.readouterr().out
    assert "free" in out and "build" in out
    ticket = next(gpu_queue.queue_dir(lock).glob("*.ticket"))
    ticket.write_text("build\n0\n")  # drawn long ago
    gpu_queue.main(["--status"])
    assert "waiting 0 min" not in capsys.readouterr().out


def test_kinds_conflict_only_with_equal_kinds_or_exclusive():
    c = gpu_queue.conflicts
    assert not c("gpu", "cpu") and not c("cpu", "gpu")
    assert c("gpu", "gpu") and c("cpu", "cpu")
    assert all(c("exclusive", k) and c(k, "exclusive") for k in gpu_queue.KINDS)


def test_old_tickets_without_kind_count_as_exclusive(tmp_path):
    q = tmp_path / "gpu.lock.queue"
    t = gpu_queue.draw(q, "old")
    t.write_text("old\n0\n")
    assert gpu_queue.ticket_kind(t) == "exclusive"


def test_draw_sanitizes_multiline_label(tmp_path):
    q = tmp_path / "gpu.lock.queue"
    t = gpu_queue.draw(q, "line1\nline2\nline3", kind="cpu")
    assert gpu_queue.ticket_kind(t) == "cpu"
    assert t.read_text().splitlines()[0] == "line1 line2 line3"


def test_a_gpu_job_and_a_cpu_job_overlap_but_exclusive_waits(tmp_path):
    lock = tmp_path / "gpu.lock"
    qdir = gpu_queue.queue_dir(lock)
    log = tmp_path / "log"
    env = {k: v for k, v in os.environ.items() if k not in ("TONA_GPU_LOCK_HELD", "TONA_CPU_LOCK_HELD")}
    env["TONA_GPU_LOCK"] = str(lock)
    g_started, g_release = tmp_path / "g.started", tmp_path / "g.release"
    c_started, c_release = tmp_path / "c.started", tmp_path / "c.release"
    procs: list[subprocess.Popen] = []
    try:
        g = _start(env, log, "G", "gpu", gate=(g_started, g_release))
        procs.append(g)
        _wait_path(g_started)
        c = _start(env, log, "C", "cpu", gate=(c_started, c_release))
        procs.append(c)
        _wait_path(c_started)
        x = _start(env, log, "X", "exclusive")
        procs.append(x)
        _wait_ticket(qdir, x.pid)
        g_release.write_text("1")
        c_release.write_text("1")
        for p in procs:
            assert p.wait(10) == 0
    finally:
        g_release.touch()
        c_release.touch()
        _cleanup_procs(*procs)
    out = log.read_text()
    assert out.index("C") < out.index("g")  # the cpu job started while the gpu job ran
    assert out.index("X") > max(out.index("g"), out.index("c"))  # exclusive waited for both


def test_a_cpu_job_may_not_start_gpu_work(tmp_path, monkeypatch):
    monkeypatch.setenv("TONA_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.delenv("TONA_GPU_LOCK_HELD", raising=False)
    monkeypatch.setenv("TONA_CPU_LOCK_HELD", "1")
    assert gpu_queue.main(["--kind", "gpu", "--", sys.executable, "-c", "pass"]) == 2
    assert gpu_queue.main(["--kind", "cpu", "--", sys.executable, "-c", "pass"]) == 0


def test_a_worktree_queues_at_the_lock_of_the_main_checkout(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(main)], check=True)
    subprocess.run(
        ["git", "-C", str(main), "commit", "-q", "--allow-empty", "-m", "x"],
        check=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        },
    )
    wt = tmp_path / "wt"
    subprocess.run(["git", "-C", str(main), "worktree", "add", "-q", str(wt)], check=True)
    assert gpu_queue.shared_root(wt).resolve() == main.resolve()
    assert gpu_queue.shared_root(main).resolve() == main.resolve()


# --- one lock for every worktree (2026-11-30: a worktree's own work/gpu.lock let two GPU jobs run side by side)


def _git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t"})  # fmt: skip


def _repo_with_worktree(tmp_path):
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q", "-b", "main")
    (main / "f").write_text("x")
    _git(main, "add", "f")
    _git(main, "commit", "-q", "-m", "x")
    wt = tmp_path / "main" / "work" / "wt-a"
    _git(main, "worktree", "add", "-q", str(wt))
    (wt / "work").mkdir()
    return main, wt


def test_the_lock_of_a_worktree_is_the_lock_of_the_main_checkout(tmp_path, monkeypatch):
    main, wt = _repo_with_worktree(tmp_path)
    monkeypatch.delenv("TONA_GPU_LOCK", raising=False)
    assert gpu_queue.shared_root(wt) == main
    assert gpu_queue.shared_root(main) == main
    assert main / "work" / "gpu.lock" == gpu_queue.shared_root(wt) / "work" / "gpu.lock"


def test_a_second_lock_inside_the_repository_is_refused(tmp_path, capsys):
    main, wt = _repo_with_worktree(tmp_path)
    (main / "work").mkdir(exist_ok=True)
    (main / "work" / "gpu.lock").touch()
    gpu_queue.check_lock_location(main / "work" / "gpu.lock", main)  # the shared one passes
    (wt / "work" / "gpu.lock").symlink_to(main / "work" / "gpu.lock")
    gpu_queue.check_lock_location(wt / "work" / "gpu.lock", main)  # a link to it too
    gpu_queue.check_lock_location(tmp_path / "elsewhere" / "gpu.lock", main)  # outside the repository: a test's own
    with pytest.raises(SystemExit) as e:
        gpu_queue.check_lock_location(wt / "work" / "gpu.lock.other", main)
    assert "second GPU lock" in str(e.value)


def test_gpu_lock_sh_in_a_worktree_takes_the_lock_of_the_main_checkout(tmp_path):
    main, wt = _repo_with_worktree(tmp_path)
    scripts = wt / "scripts"
    scripts.mkdir()
    for name in ("gpu-lock.sh", "gpu_queue.py", "desktop_guard.py"):
        (scripts / name).write_text((ROOT / "scripts" / name).read_text())
    job = scripts / "job.sh"
    job.write_text('#!/usr/bin/env bash\nsource "$(dirname "$0")/gpu-lock.sh"\necho "lock=$TONA_GPU_LOCK"\n')
    job.chmod(0o755)
    env = {"PATH": os.environ["PATH"], "TONA_GPU_FREE_CHECK": "0", "TONA_DESKTOP_GUARD": "off"}
    done = subprocess.run([str(job)], env=env, capture_output=True, text=True, timeout=30, check=False)
    # the old script chose <worktree>/work/gpu.lock here
    assert done.stdout.strip() == f"lock={main / 'work' / 'gpu.lock'}", done.stderr


# --- the GPU must be free of other users when a job starts


def _card(drm, vram_used_gib, gtt_used_gib, total_gib=16):
    dev = drm / "card1" / "device"
    dev.mkdir(parents=True)
    for name, gib in (("vram_total", total_gib), ("vram_used", vram_used_gib), ("gtt_used", gtt_used_gib)):
        (dev / f"mem_info_{name}").write_text(str(int(gib * (1 << 30))))


def test_a_free_card_passes_and_a_busy_one_is_named(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("TONA_GPU_FREE_CHECK")
    drm, kfd = tmp_path / "drm", tmp_path / "kfd"
    _card(drm, 2.4, 0.0)
    assert gpu_queue.gpu_is_free(drm)
    assert gpu_queue.wait_for_free_gpu("job", 0.0, drm, kfd, 0.01)
    (drm / "card1" / "device" / "mem_info_gtt_used").write_text(str(25 << 30))  # a server's pinned memory
    (kfd / str(os.getpid())).mkdir(parents=True)  # this process stands for the holder
    assert not gpu_queue.wait_for_free_gpu("job", 0.05, drm, kfd, 0.01)
    err = capsys.readouterr().err
    assert "25.0 GB GTT" in err and f"  {os.getpid()} " in err


def test_the_wait_ends_when_the_memory_comes_back(tmp_path, monkeypatch):
    monkeypatch.delenv("TONA_GPU_FREE_CHECK")
    drm, kfd = tmp_path / "drm", tmp_path / "kfd"
    _card(drm, 14.0, 3.0)
    threading.Timer(0.3, lambda: _card_free(drm)).start()
    assert gpu_queue.wait_for_free_gpu("job", 5.0, drm, kfd, 0.05)


def _card_free(drm):
    for name in ("vram_used", "gtt_used"):
        (drm / "card1" / "device" / f"mem_info_{name}").write_text("0")


def test_a_machine_without_a_readable_card_is_not_blocked(tmp_path):
    assert gpu_queue.gpu_memory(tmp_path / "none") is None
    assert gpu_queue.wait_for_free_gpu("job", 0.0, tmp_path / "none", tmp_path / "none")


def test_the_check_can_be_switched_off(tmp_path, monkeypatch):
    drm = tmp_path / "drm"
    _card(drm, 14.0, 3.0)
    monkeypatch.setenv("TONA_GPU_FREE_CHECK", "0")
    assert gpu_queue.wait_for_free_gpu("job", 0.0, drm, tmp_path / "kfd")


# --- what the job leaves behind is stopped when it ends


def test_leftovers_of_a_job_are_stopped_when_it_ends(tmp_path, monkeypatch):
    monkeypatch.setenv("TONA_GPU_LOCK", str(tmp_path / "gpu.lock"))
    monkeypatch.setenv("TONA_DESKTOP_GUARD", "off")
    monkeypatch.setenv("TONA_GPU_FREE_CHECK", "0")
    pidfile = tmp_path / "pid"
    # the main process starts a child that keeps running (a server nobody stopped) and ends at once
    child = f"import os, time; open({str(pidfile)!r}, 'w').write(str(os.getpid())); time.sleep(60)"
    wait = f"import os, time\nwhile not os.path.exists({str(pidfile)!r}): time.sleep(0.02)"
    main = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])\n{wait}"
    assert gpu_queue.main(["--kind", "cpu", "--", sys.executable, "-c", main]) == 0
    pid = int(pidfile.read_text())
    deadline = time.time() + 5
    while gpu_queue.alive(pid) and time.time() < deadline:
        time.sleep(0.05)
    assert not gpu_queue.alive(pid)


# --- cpu jobs run side by side, up to TONA_QUEUE_CPU_SLOTS


def test_blocked_by_counts_cpu_slots():
    b = gpu_queue.blocked_by
    assert b("cpu", [], 2) == 0 and b("cpu", ["cpu"], 2) == 0  # a slot is free
    assert b("cpu", ["cpu", "cpu"], 2) == 1  # both slots taken: one job must end first
    assert b("cpu", ["cpu", "cpu", "cpu"], 2) == 2
    assert b("cpu", ["gpu"], 2) == 0 and b("cpu", ["exclusive"], 2) == 1
    assert b("exclusive", ["cpu", "cpu"], 2) == 2 and b("gpu", ["cpu"], 2) == 0 and b("gpu", ["gpu"], 2) == 1


def test_two_cpu_jobs_overlap_and_exclusive_waits_for_both(tmp_path, monkeypatch):
    lock = tmp_path / "gpu.lock"
    qdir = gpu_queue.queue_dir(lock)
    log = tmp_path / "log"
    env = {k: v for k, v in os.environ.items() if k not in ("TONA_GPU_LOCK_HELD", "TONA_CPU_LOCK_HELD")}
    env["TONA_GPU_LOCK"] = str(lock)
    env["TONA_QUEUE_CPU_SLOTS"] = "2"
    env["TONA_GPU_FREE_CHECK"] = "0"
    env["TONA_DESKTOP_GUARD"] = "off"
    a_started, a_release = tmp_path / "a.started", tmp_path / "a.release"
    b_started, b_release = tmp_path / "b.started", tmp_path / "b.release"
    procs: list[subprocess.Popen] = []
    try:
        a = _start(env, log, "A", "cpu", gate=(a_started, a_release))
        procs.append(a)
        _wait_path(a_started)
        b = _start(env, log, "B", "cpu", gate=(b_started, b_release))
        procs.append(b)
        _wait_path(b_started)
        c = _start(env, log, "C", "cpu")  # a third cpu job: no slot left
        procs.append(c)
        _wait_ticket(qdir, c.pid)
        x = _start(env, log, "X", "exclusive")
        procs.append(x)
        _wait_ticket(qdir, x.pid)
        a_release.write_text("1")
        b_release.write_text("1")
        for p in procs:
            assert p.wait(15) == 0
    finally:
        a_release.touch()
        b_release.touch()
        _cleanup_procs(*procs)
    out = log.read_text()
    assert out.index("B") < out.index("a")  # B started while A still ran
    assert out.index("C") > min(out.index("a"), out.index("b"))  # C waited for a slot
    assert out.index("X") > max(out.index("a"), out.index("b"), out.index("c"))  # exclusive waited for all cpu jobs


def test_a_cpu_job_gets_its_share_of_the_cores(tmp_path, monkeypatch):
    monkeypatch.delenv("CMAKE_BUILD_PARALLEL_LEVEL", raising=False)
    monkeypatch.setenv("TONA_QUEUE_CPU_SLOTS", "4")
    monkeypatch.setattr(os, "cpu_count", lambda: 32)
    assert gpu_queue.held_env("cpu")["CMAKE_BUILD_PARALLEL_LEVEL"] == "8"
    monkeypatch.setenv("CMAKE_BUILD_PARALLEL_LEVEL", "3")
    assert gpu_queue.held_env("cpu")["CMAKE_BUILD_PARALLEL_LEVEL"] == "3"  # the caller's value stays
    assert "CMAKE_BUILD_PARALLEL_LEVEL" not in {k for k in gpu_queue.held_env("gpu") if k not in os.environ}


def test_a_zombie_is_not_alive(tmp_path):
    # a child that ended and was not reaped (what a container without a reaping PID 1 leaves behind)
    proc = subprocess.Popen(["true"], start_new_session=True)
    try:
        deadline = time.time() + 5
        while (
            time.time() < deadline and Path(f"/proc/{proc.pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
        ):
            time.sleep(0.02)
        assert not gpu_queue.alive(proc.pid)
        assert not gpu_queue.desktop_guard.group_alive(proc.pid)
    finally:
        proc.wait(5)
    assert gpu_queue.alive(os.getpid()) and not gpu_queue.alive(2**22 + 12345)


def test_stop_leftovers_stops_a_running_group(tmp_path, capsys):
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        assert gpu_queue.desktop_guard.group_alive(proc.pid)
        gpu_queue.stop_leftovers(proc.pid)
        proc.wait(5)
        assert "stopping group" in capsys.readouterr().err
        gpu_queue.stop_leftovers(proc.pid)  # nothing left: silent
        assert capsys.readouterr().err == ""
    finally:
        _cleanup_procs(proc)


def test_a_bad_slot_count_falls_back_and_zero_means_one(monkeypatch):
    monkeypatch.setenv("TONA_QUEUE_CPU_SLOTS", "many")
    assert gpu_queue.cpu_slots() == 2
    monkeypatch.setenv("TONA_QUEUE_CPU_SLOTS", "0")
    assert gpu_queue.cpu_slots() == 1


def test_holder_names_every_process_that_holds_the_lock(tmp_path):
    lock = tmp_path / "gpu.lock.cpu"
    assert gpu_queue.holder(lock) == ""  # no file: nothing holds it
    with open(lock, "a") as a, open(lock, "a") as b:
        assert gpu_queue.holder(lock) == ""
        fcntl.flock(a, fcntl.LOCK_SH)  # two shared holders (two cpu jobs), both of this process
        fcntl.flock(b, fcntl.LOCK_SH)
        assert gpu_queue.holder(lock) == f"{os.getpid()}, {os.getpid()}"
