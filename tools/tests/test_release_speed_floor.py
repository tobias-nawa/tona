# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Speed floor of a release (#1311), on recorded tona-bench output: no GPU needed."""

import json

import release_speed_floor as gate
from release_speed_floor import main

OUTPUT = """Backend {backend}, prefill 511, decode 128 in passes of 1, 3 rounds
  warmup: prefill 900.00 tok/s, decode 40.00 tok/s (not counted)
  round 1: prefill {p1} tok/s, decode {d1} tok/s, pass 25.00 ms, MTP fill 0.00 ms, step 0.00 ms
prefill: median {pm} tok/s, range {pl} ... {ph} (3 rounds)
decode: median {dm} tok/s, range {dl} ... {dh} (3 rounds)
pass: median 25.00 ms, range 24.00 ... 26.00 (3 rounds)
page-ins: 0 major faults over the whole run
"""


def output(backend="hip-gfx1200", **rates):
    values = {"pm": 1000.0, "pl": 990.0, "ph": 1010.0, "dm": 40.0, "dl": 39.0, "dh": 41.0, **rates}
    return OUTPUT.format(backend=backend, p1=values["pm"], d1=values["dm"], **values)


def floors_file(tmp_path, recorded=True):
    data = json.loads(gate.FLOORS.read_text())
    if recorded:
        data["platforms"]["linux-hip"]["measured"] = {
            "decode": {"median": 40.0, "spread": 2.0},
            "prefill": {"median": 1000.0, "spread": 20.0},
        }
        data["platforms"]["linux-hip"]["source"] = "research/measurements/x.md"
    path = tmp_path / "floors.json"
    path.write_text(json.dumps(data))
    return path


def run(tmp_path, text, *extra, recorded=True, platform="linux-hip"):
    out = tmp_path / "bench.txt"
    out.write_text(text)
    return main(["check", platform, "--output", str(out), "--floors", str(floors_file(tmp_path, recorded)), *extra])


def test_inside_the_spread_passes(tmp_path):
    assert run(tmp_path, output(dm=38.0, pm=980.0)) == 0  # floors are 38.0 and 980.0


def test_decode_below_the_floor_fails(tmp_path, capsys):
    assert run(tmp_path, output(dm=3.0)) == 1  # the #1309 case: 3 tok/s instead of 37
    assert "decode" in capsys.readouterr().err


def test_prefill_below_the_floor_fails_alone(tmp_path, capsys):
    assert run(tmp_path, output(pm=500.0)) == 1
    err = capsys.readouterr().err
    assert "prefill: 500.00 tok/s, floor 980.00 (BELOW THE FLOOR)" in err


def test_platform_without_a_floor_is_not_a_pass(tmp_path, capsys):
    assert run(tmp_path, output(), recorded=False) == 2
    assert "NO FLOOR" in capsys.readouterr().err


def test_other_settings_or_backend_are_refused(tmp_path):
    assert run(tmp_path, output().replace("prefill 511", "prefill 512")) == 3
    assert run(tmp_path, output(backend="metal-m1")) == 3
    assert run(tmp_path, "nothing") == 3


def test_record_stores_median_and_range_then_checks(tmp_path):
    out = tmp_path / "bench.txt"
    out.write_text(output(dm=40.0, dl=38.0, dh=41.0))
    source = tmp_path / "m.md"
    source.write_text("measurement")
    path = floors_file(tmp_path, recorded=False)
    assert main(["record", "linux-hip", "--output", str(out), "--source", str(source), "--floors", str(path)]) == 0
    entry = json.loads(path.read_text())["platforms"]["linux-hip"]
    assert entry["measured"]["decode"] == {"median": 40.0, "spread": 3.0} and entry["source"] == str(source)
    assert main(["check", "linux-hip", "--output", str(out), "--floors", str(path)]) == 0


def test_record_needs_an_existing_source(tmp_path):
    out = tmp_path / "bench.txt"
    out.write_text(output())
    path = floors_file(tmp_path, recorded=False)
    assert main(["record", "linux-hip", "--output", str(out), "--source", "nope.md", "--floors", str(path)]) == 3


def test_shipped_file_names_the_five_platforms():
    platforms = json.loads(gate.FLOORS.read_text())["platforms"]
    assert set(platforms) == {"linux-hip", "windows-hip", "macos-metal", "linux-cuda", "windows-cuda"}
