# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Tests for tools/hw_status_report.py: status parsing, Markdown summary, outputs, and release tier-1 gate."""

import json

import hw_status_report as hsr
import pytest
import select_rules

SHA = "0123456789abcdef0123456789abcdef01234567"


def _all_green_statuses() -> list[dict[str, str]]:
    return [
        {"context": f"hw/{p}", "state": "success", "description": "C3: golden identical"}
        for p in select_rules.TIER1_PROFILES
    ]


def test_parse_statuses_keeps_newest_entry_and_handles_combined_status_dict():
    raw_list = [
        {"context": "hw/hip-gfx1200", "state": "success", "description": "newer"},
        {"context": "hw/hip-gfx1200", "state": "failure", "description": "older"},
        {"context": "hw/cuda-sm89", "state": "pending", "description": None},
    ]
    parsed = hsr.parse_statuses(raw_list)
    assert parsed["hw/hip-gfx1200"] == {"state": "success", "description": "newer"}
    assert parsed["hw/cuda-sm89"] == {"state": "pending", "description": ""}

    combined = {
        "state": "success",
        "statuses": [{"context": "hw/metal-m1max", "state": "success", "description": "ok"}],
    }
    assert hsr.parse_statuses(combined) == {"hw/metal-m1max": {"state": "success", "description": "ok"}}
    assert hsr.parse_statuses("invalid") == {}


def test_parse_and_fetch_statuses_handle_slurped_multipage_arrays(monkeypatch):
    pages = [
        [
            {"context": "hw/hip-gfx1200", "state": "success", "description": "page1 newest"},
            {"context": "hw/cuda-sm89", "state": "success", "description": "page1 ok"},
        ],
        [
            {"context": "hw/hip-gfx1200", "state": "failure", "description": "page2 older"},
            {"context": "hw/metal-m1max", "state": "success", "description": "page2 only"},
        ],
    ]
    parsed = hsr.parse_statuses(pages)
    assert parsed == {
        "hw/hip-gfx1200": {"state": "success", "description": "page1 newest"},
        "hw/cuda-sm89": {"state": "success", "description": "page1 ok"},
        "hw/metal-m1max": {"state": "success", "description": "page2 only"},
    }

    seen_cmd: list[str] = []

    class FakeDone:
        returncode = 0
        stdout = json.dumps(pages)
        stderr = ""

    def fake_run(cmd, **_kwargs):
        seen_cmd[:] = cmd
        return FakeDone()

    monkeypatch.setattr(hsr.subprocess, "run", fake_run)
    fetched = hsr.fetch_statuses("owner/repo", SHA)
    assert seen_cmd == ["gh", "api", "--paginate", "--slurp", f"repos/owner/repo/commits/{SHA}/statuses?per_page=100"]
    assert fetched == parsed

    class FakeErr:
        returncode = 1
        stdout = ""
        stderr = "HTTP 500"

    monkeypatch.setattr(hsr.subprocess, "run", lambda *_a, **_k: FakeErr())
    with pytest.raises(RuntimeError, match="gh api failed"):
        hsr.fetch_statuses("owner/repo", SHA)


def test_select_target_profiles_for_all_single_pr_files_and_unknown():
    assert hsr.select_target_profiles("all", None) == (list(select_rules.TIER1_PROFILES), None)
    assert hsr.select_target_profiles("cuda-sm89", None) == (["cuda-sm89"], None)
    assert hsr.select_target_profiles("all", ["engine/core/backend.h"]) == (
        list(select_rules.ALL_PROFILES),
        "metal-m1max",
    )
    assert hsr.select_target_profiles("all", ["docs/README.md"]) == ([], None)
    with pytest.raises(ValueError, match="unknown profile"):
        hsr.select_target_profiles("nonexistent-gpu", None)


def test_render_summary_lists_missing_commands_legacy_and_counter_candidate():
    statuses = {
        "hw/hip-gfx1200": {"state": "success", "description": "C3: golden identical"},
        "maintainer-verify": {"state": "success", "description": "legacy ok"},
    }
    text = hsr.render_summary(
        SHA,
        ["hip-gfx1200", "metal-m1max"],
        statuses,
        counter="metal-m1max",
        heading="Hardware profile status summary",
    )
    assert "`hw/hip-gfx1200`" in text and "`success`" in text
    assert "`hw/metal-m1max`" in text and "`not reported`" in text
    assert "`maintainer-verify`" in text
    assert "Counter-candidate profile (shared code changed): `metal-m1max`." in text
    assert f"scripts/gpu-status.sh --profile metal-m1max --head {SHA} --post" in text
    assert f"scripts/gpu-status.sh --profile hip-gfx1200 --head {SHA} --post" not in text

    empty = hsr.render_summary(SHA, [], {}, None, "Hardware profile status summary")
    assert "No hardware profiles are affected" in empty


def test_write_github_outputs_selects_hosted_smoke_jobs(tmp_path):
    out_all = tmp_path / "all.out"
    hsr.write_github_outputs(out_all, list(select_rules.ALL_PROFILES))
    assert out_all.read_text() == (
        "run_cpu=true\nrun_metal=true\nprofiles=hip-gfx1200,cuda-sm89,cuda-sm120,metal-m1max\n"
    )

    out_metal = tmp_path / "metal.out"
    hsr.write_github_outputs(out_metal, ["metal-m1max"])
    assert out_metal.read_text() == "run_cpu=false\nrun_metal=true\nprofiles=metal-m1max\n"

    out_hip = tmp_path / "hip.out"
    hsr.write_github_outputs(out_hip, ["hip-gfx1200"])
    assert out_hip.read_text() == "run_cpu=true\nrun_metal=false\nprofiles=hip-gfx1200\n"

    out_none = tmp_path / "none.out"
    hsr.write_github_outputs(out_none, [])
    assert out_none.read_text() == "run_cpu=false\nrun_metal=false\nprofiles=\n"


def test_main_release_tier1_gate_passes_and_fails_on_missing_status_or_benchmarks(tmp_path, capsys):
    bench = tmp_path / "BENCHMARKS.md"
    bench.write_text("# Benchmarks\n", encoding="utf-8")
    green_json = tmp_path / "green.json"
    green_json.write_text(json.dumps(_all_green_statuses()), encoding="utf-8")
    summary = tmp_path / "summary.md"
    gh_out = tmp_path / "gh.out"

    rc = hsr.main(
        [
            "--sha",
            SHA,
            "--statuses-json",
            str(green_json),
            "--require-tier1",
            "--benchmarks",
            str(bench),
            "--summary",
            str(summary),
            "--github-output",
            str(gh_out),
        ]
    )
    assert rc == 0
    assert "Release tier-1 hardware gate" in summary.read_text(encoding="utf-8")
    assert "run_metal=true" in gh_out.read_text(encoding="utf-8")

    partial_json = tmp_path / "partial.json"
    partial_json.write_text(json.dumps(_all_green_statuses()[:2]), encoding="utf-8")
    assert (
        hsr.main(["--sha", SHA, "--statuses-json", str(partial_json), "--require-tier1", "--benchmarks", str(bench)])
        == 1
    )
    assert "hw/cuda-sm120: not reported" in capsys.readouterr().err

    assert (
        hsr.main(
            [
                "--sha",
                SHA,
                "--statuses-json",
                str(green_json),
                "--require-tier1",
                "--benchmarks",
                str(tmp_path / "missing.md"),
            ]
        )
        == 1
    )
    assert "missing or empty" in capsys.readouterr().err


def test_main_release_tier1_gate_prerelease_and_skip_escape_hatch(tmp_path, capsys):
    bench = tmp_path / "BENCHMARKS.md"
    bench.write_text("# Benchmarks\n", encoding="utf-8")
    partial_json = tmp_path / "partial.json"
    partial_json.write_text(json.dumps(_all_green_statuses()[:2]), encoding="utf-8")

    rc_pre = hsr.main(
        [
            "--sha",
            SHA,
            "--statuses-json",
            str(partial_json),
            "--require-tier1",
            "--prerelease",
            "--benchmarks",
            str(bench),
        ]
    )
    assert rc_pre == 0
    assert "prerelease tag" in capsys.readouterr().err

    rc_skip = hsr.main(
        [
            "--sha",
            SHA,
            "--statuses-json",
            str(partial_json),
            "--require-tier1",
            "--skip-gate",
            "--benchmarks",
            str(bench),
        ]
    )
    assert rc_skip == 0
    assert "skip_hw_gate enabled" in capsys.readouterr().err


def test_main_non_blocking_pr_summary_reads_pr_files(tmp_path):
    pr_files = tmp_path / "files.txt"
    pr_files.write_text("engine/backends/cuda/backend.cu\n", encoding="utf-8")
    empty_json = tmp_path / "empty.json"
    empty_json.write_text("[]", encoding="utf-8")
    summary = tmp_path / "summary.md"

    rc = hsr.main(
        [
            "--sha",
            SHA,
            "--statuses-json",
            str(empty_json),
            "--pr-files",
            str(pr_files),
            "--summary",
            str(summary),
        ]
    )
    assert rc == 0
    body = summary.read_text(encoding="utf-8")
    assert "`hw/cuda-sm89`" in body and "`hw/cuda-sm120`" in body
    assert "`hw/hip-gfx1200`" not in body
