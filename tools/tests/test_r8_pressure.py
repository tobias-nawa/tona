"""The R8 pressure series: the summary against the expectation and the refusal of the service port."""

import json
import sys

import pytest
import r8_pressure


def row(decode=70.0, evicted=100, episode=50, pressured=True, **extra):
    return {
        "pair": 1,
        "target": 30000,
        "pressured": pressured,
        "decode": decode,
        "evicted_ms": evicted,
        "longest_episode_ms": episode,
        **extra,
    }


def write(tmp_path, rows):
    path = tmp_path / "r8.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_a_clean_series_meets_the_expectation(tmp_path):
    assert r8_pressure.summarize(write(tmp_path, [row(), row(pressured=False), row()])) == 0


def test_a_failed_request_misses(tmp_path):
    assert (
        r8_pressure.summarize(write(tmp_path, [row(), {"pair": 1, "target": 130000, "pressured": True, "error": "x"}]))
        == 1
    )


def test_four_slow_decodes_miss_and_three_pass(tmp_path):
    assert r8_pressure.summarize(write(tmp_path, [row(decode=40.0)] * 3 + [row()])) == 0
    assert r8_pressure.summarize(write(tmp_path, [row(decode=40.0)] * 4 + [row()])) == 1


def test_eviction_time_and_episode_limits(tmp_path):
    assert r8_pressure.summarize(write(tmp_path, [row(evicted=5000)])) == 1  # the maximum reaches 5 s
    assert r8_pressure.summarize(write(tmp_path, [row(episode=3000)])) == 1
    assert r8_pressure.summarize(write(tmp_path, [row(evicted=2400)] * 4)) == 0
    assert r8_pressure.summarize(write(tmp_path, [row(evicted=2600)] * 4)) == 1  # the mean reaches 2.5 s


def test_the_old_sum_of_five_seconds_no_longer_decides(tmp_path):
    # 10 requests of 0.6 s: 6 s in total (a miss under the old sum), mean 0.6 s and maximum 0.6 s (inside the band)
    assert r8_pressure.summarize(write(tmp_path, [row(evicted=600)] * 10)) == 0


def test_a_series_with_policies_is_judged_per_policy(tmp_path, capsys):
    rows = [row(policy="balanced", evicted=300)] * 3 + [row(policy="work", evicted=3000)] * 3
    assert r8_pressure.summarize(write(tmp_path, rows)) == 1
    out = capsys.readouterr().out
    assert "policy balanced" in out and "policy work" in out
    assert out.index("policy work") > out.index("MISS") or "MISS" in out.split("policy work")[1]


def test_unpressured_requests_do_not_count(tmp_path):
    assert (
        r8_pressure.summarize(write(tmp_path, [row(), row(pressured=False, decode=10.0, evicted=99999, episode=99999)]))
        == 0
    )


def test_the_own_counter_is_the_last_one_in_the_log(tmp_path):
    log = tmp_path / "server.log"
    assert r8_pressure.own_counter(log_with(log, "")) == ""
    line = "evicted_ms counter: /sys/{}/evicted_ms (0 ms so far), x\n"
    text = line.format("a") + "noise\n" + line.format("b")
    assert r8_pressure.own_counter(log_with(log, text)) == "/sys/b/evicted_ms"
    assert r8_pressure.own_counter(log_with(log, "evicted_ms counter: off (TONA_EVICT_CREDIT=0), x\n")) == ""


def test_the_snapshot_splits_the_server_from_the_other_processes(tmp_path, monkeypatch):
    own = tmp_path / "evicted_ms"
    own.write_text("123")
    monkeypatch.setattr(r8_pressure, "evicted_ms", lambda: 500)
    monkeypatch.setattr(r8_pressure, "psi_memory", dict)
    monkeypatch.setattr(r8_pressure, "vmstat", dict)
    snap = r8_pressure.snapshot(str(own))
    assert (snap["evicted_ms"], snap["own_evicted_ms"]) == (500, 123)
    assert r8_pressure.snapshot()["own_evicted_ms"] == 0


def test_the_summary_prints_the_split(tmp_path, capsys):
    r8_pressure.summarize(write(tmp_path, [row(evicted=900, own_evicted_ms=300)]))
    assert "server itself 0.3 s, of the other GPU processes 0.6 s" in capsys.readouterr().out


def test_the_pattern_gives_every_policy_the_same_pressured_pairs():
    pattern = ["work", "balanced", "balanced", "work"]
    pressured = [policy_of for i in range(20) if i % 2 == 1 for policy_of in [r8_pressure.policy_of_pair(pattern, i)]]
    assert pressured.count("work") == pressured.count("balanced") == 5
    assert r8_pressure.policy_of_pair([], 3) == ""


def test_policies_are_interleaved_by_default_and_sequential_only_on_request():
    assert r8_pressure.pattern_of(["work", "balanced"], 8, False) == ["work", "balanced", "balanced", "work"] * 2
    assert r8_pressure.pattern_of(["work", "balanced"], 4, True) == ["work", "work", "balanced", "balanced"]
    with pytest.raises(SystemExit):
        r8_pressure.pattern_of(["work", "balanced"], 10, False)
    with pytest.raises(SystemExit):
        r8_pressure.pattern_of(["work"], 8, False)


def test_sequential_needs_policies(monkeypatch):
    argv = ["r8_pressure.py", "--build", "x", "--pressure-files", "y"]
    monkeypatch.setattr(sys, "argv", [*argv, "--sequential"])
    with pytest.raises(SystemExit):
        r8_pressure.parse_args()
    monkeypatch.setattr(sys, "argv", [*argv, "--policies", "work,balanced", "--sequential"])
    assert r8_pressure.parse_args().sequential


def log_with(path, text):
    path.write_text(text)
    return path


@pytest.mark.parametrize("port", [8662, 8097])
def test_the_port_of_the_service_is_refused(monkeypatch, port):
    monkeypatch.setattr(sys, "argv", ["r8_pressure.py", "--build", "x", "--pressure-files", "y", "--port", str(port)])
    with pytest.raises(SystemExit):
        r8_pressure.parse_args()
