# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
import argparse
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tidy
import tidy_shard
from conftest import commit_all, write


def test_shard_parts_are_complete_and_disjoint():
    names = [f"engine/f{i:02d}.cpp" for i in range(23)][::-1]
    for n in (1, 2, 4, 7, 30):
        parts = [tidy_shard.take_shard(names, (k, n)) for k in range(1, n + 1)]
        merged = [name for part in parts for name in part]
        assert sorted(merged) == sorted(names)
        assert len(merged) == len(set(merged))
    assert tidy_shard.take_shard(names, None) == names


@pytest.mark.parametrize("text", ["0/4", "5/4", "x", "1/0", "1", "1/4/2", "-1/4", "", "a/b"])
def test_shard_rejects_bad_values(text):
    with pytest.raises(argparse.ArgumentTypeError):
        tidy_shard.parse_shard(text)
    assert tidy_shard.parse_shard("3/4") == (3, 4)


def test_bad_shard_ends_with_a_code_other_than_zero():
    run = subprocess.run(
        [sys.executable, str(Path(tidy.__file__)), "--shard", "5/4", "engine/a.cpp"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 2 and "--shard" in run.stderr


def test_job_limit_is_cores_bounded_by_memory():
    gib = 1 << 30
    assert tidy_shard.job_limit(cores=4, memory=16 * gib) == 4
    assert tidy_shard.job_limit(cores=16, memory=6 * gib + gib // 2) == 6
    assert tidy_shard.job_limit(cores=8, memory=gib // 2) == 1
    assert 1 <= tidy_shard.job_limit() <= (os.cpu_count() or 1)


def test_default_jobs_is_small_off_ci_and_the_cap_on_ci(monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    assert tidy_shard.default_jobs(8) == 2 and tidy_shard.default_jobs(1) == 1
    monkeypatch.setenv("CI", "true")
    assert tidy_shard.default_jobs(4) == 4


def test_a_part_without_a_source_is_ok_and_says_so(repo, monkeypatch, capsys):
    write(repo, "engine/a.cpp", "int a;\n")
    commit_all(repo)
    monkeypatch.setattr(tidy, "check_database", lambda *a: None)
    monkeypatch.setattr(tidy, "database_files", lambda db: {str(repo / "engine/a.cpp")})
    monkeypatch.setattr(tidy, "tidy_sources", lambda *a: pytest.fail("a part without a source must not run clang-tidy"))
    out, sources = tidy.run_group(None, "db", ["engine/a.cpp"], 1, False, (2, 2))
    assert sources == [] and out == ""
    assert "part 2/2 has no source (the plan has 1), ok" in capsys.readouterr().err


def test_every_platform_only_entry_names_a_path_of_the_repository():
    root = Path(tidy.repo_root())
    stale = [p for entries in tidy.PLATFORM_ONLY.values() for p in entries if not (root / p).exists()]
    assert stale == []


def test_every_objective_cpp_source_is_left_to_the_mac():
    # Only Apple's toolchain builds a .mm file; one that the list lacks stops the gate on Linux
    linux_skips = tidy.other_platform("Linux")
    sources = [n for n in tidy.git("ls-files", "-z", "--", "engine/", "installer/") if n.endswith(".mm")]
    assert sources and [n for n in sources if not n.startswith(linux_skips)] == []


def test_the_sources_a_mac_cannot_build_are_not_linted_there():
    mac_skips = tidy.other_platform("Darwin")
    for name in (
        "engine/base/tests/test_omp_guard.cpp",
        "engine/cpu/ops/gemm_dot_avx512.cpp",
        "engine/media/audio/tests/aac_test_helper.cpp",
        "engine/media/audio/tests/test_aac_isolation.cpp",
        "engine/media/audio/tests/aac_win_child.cpp",
    ):
        assert name.startswith(mac_skips), name


def test_the_reduced_database_keeps_one_entry_per_distinct_command(tmp_path):
    import json

    import tidy_db

    def entry(output, define="-DA", form="command"):
        base = f"/usr/bin/c++ {define} -MD -MT {output}.o -MF {output}.o.d -o {output}.o -c /src/s.cpp"
        item = {"directory": "/b", "file": "/src/s.cpp"}
        if form == "command":
            item["command"] = base
        else:
            item["arguments"] = base.split()
        return item

    entries = [
        entry("t1"),
        entry("t2", form="arguments"),
        entry("t3"),
        entry("t4", define="-DB"),
        {"directory": "/b", "file": "/src/o.cpp", "command": "c++ -c /src/o.cpp -o o.o"},
    ]
    (tmp_path / "compile_commands.json").write_text(json.dumps(entries))
    (tmp_path / "CMakeCache.txt").write_text("X:BOOL=ON\n")
    out = tidy_db.reduced_database(tmp_path)
    kept = json.loads((out / "compile_commands.json").read_text())
    assert out.parent == tmp_path and (out / "CMakeCache.txt").is_file()
    assert [e["file"] for e in kept] == ["/src/s.cpp", "/src/s.cpp", "/src/o.cpp"]
    assert "-DA" in tidy_db.without_outputs(kept[0]) and "-DB" in tidy_db.without_outputs(kept[1])
    assert not {"-o", "-MF", "-MT", "t1.o"} & set(tidy_db.without_outputs(kept[0]))
