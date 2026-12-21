# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""scripts/ab.py: one discarded request after every server start, so that no measured request is the first (#1295)."""

import ab
import ab_measure
import ab_plan
import ab_server
import test_ab_plan
from ab_stats import Plan


def serve_once(monkeypatch, tmp_path, start_warmup: bool) -> list:
    events: list = []
    monkeypatch.setattr(ab_measure.ab_load, "wait_backup", lambda: None)
    monkeypatch.setattr(ab_measure.ab_load, "backup_running", lambda: False)
    monkeypatch.setattr(ab_server, "check_port", lambda port, wait=0.0: None)
    monkeypatch.setattr(ab_server, "start_server", lambda cfg, arm, log: events.append("start") or object())
    monkeypatch.setattr(ab_server, "wait_ready", lambda proc, port, timeout: events.append("ready"))
    monkeypatch.setattr(ab_server, "warm_request", lambda url, corpus: events.append(("warm", len(corpus))))
    monkeypatch.setattr(ab_server, "run_context", lambda *a, **k: events.append("measure") or ({}, {}))
    monkeypatch.setattr(ab_server, "stop_server", lambda proc: events.append("stop"))
    cfg = ab_server.ServerConfig(tmp_path, "m.gguf", "", 0)
    arms = {"A": ab_server.Arm("A", "a"), "B": ab_server.Arm("B", "b")}
    job = type("Job", (), {"ctx": 4096, "env": {}, "requests": [], "bench_set": False})()
    measurer = ab.Measurer(cfg, arms, [job], ab_server.Corpora("x" * 20000), tmp_path)
    measurer.start_warmup = start_warmup
    measurer("B")
    return events


def test_the_warm_request_comes_after_ready_and_before_the_first_measured_request(monkeypatch, tmp_path):
    events = serve_once(monkeypatch, tmp_path, True)
    assert events == ["start", "ready", ("warm", 20000), "measure", "stop"]


def test_without_start_warmup_the_first_request_is_measured_as_before(monkeypatch, tmp_path):
    assert serve_once(monkeypatch, tmp_path, False) == ["start", "ready", "measure", "stop"]


def test_the_warm_request_is_small_fixed_and_not_a_measured_prompt(monkeypatch):
    sent = []
    monkeypatch.setattr(ab_server, "post", lambda url, path, body, timeout=0: sent.append((path, body)))
    corpus = "".join(chr(65 + i % 26) for i in range(30000))
    ab_server.warm_request("http://x", corpus)
    ab_server.warm_request("http://x", corpus)
    assert len(sent) == 2 and sent[0] == sent[1]
    path, body = sent[0]
    prompt = body["messages"][0]["content"]
    assert path == "/v1/chat/completions" and body["max_tokens"] == ab_server.WARM_DECODE
    assert prompt.startswith(ab_server.WARM_HEAD) and corpus[-ab_server.WARM_CHARS :] in prompt
    assert not any(prompt.startswith(head) for head in ab_server.HEADS.values())


def test_the_plan_names_the_start_warmup():
    base = test_ab_plan.info()
    on = ab_plan.plan_markdown({**base, "start_warmup": True}, Plan(), 600.0)
    off = ab_plan.plan_markdown({**base, "start_warmup": False}, Plan(), 600.0)
    assert "One discarded request of about 2K tokens after every start." in on
    assert "discarded request" not in off
