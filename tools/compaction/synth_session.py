#!/usr/bin/env python3
# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Synthetic multi-hour coding session for the compaction rig: same structure as a recorded agent session, all text new.

The session is a made-up project (a small bookkeeping service) worked on by a user and an agent. What it contains on
purpose, so the recall probes and the continuity check have something to find:

- the task goal in the first message and rules in the second ("never touch vendor/", "run the tests before you finish")
- tool calls (Read, Grep, Edit, Write, Bash) with results of very different size, files read again later
- decisions the agent states with a reason, an error in one turn that is fixed two to five turns later
- pauses: most tool results come within 3 s, some after 10 to 60 s, the user answers after 1 to 15 minutes, now and then
  after more than 10 minutes

Everything comes from a seeded random generator and word lists in this file: same arguments, same output. No text of
any recording is used. Output: a JSON list of {"role", "content", "calls", "ts", "ts_end"} as session_to_messages.py
writes it.

    synth_session.py OUT.json [--turns N] [--seed S] [--result-chars N]
"""

import argparse
import json
import random
from datetime import UTC, datetime, timedelta

import synth_facts

VERBS = ("parse", "merge", "split", "load", "store", "render", "check", "build", "scan", "apply", "close", "open")
NOUNS = ("ledger", "entry", "account", "balance", "period", "report", "invoice", "batch", "rule", "journal", "index")
MODULES = ("parser", "store", "report", "cli", "rules", "batch", "export", "audit")
ERRORS = (
    "KeyError: 'currency'",
    "ValueError: period end before start",
    "AssertionError: expected 3 entries, got 2",
    "TypeError: unsupported operand type(s) for +: 'Decimal' and 'float'",
    "FileNotFoundError: no such file 'data/rates.csv'",
)
RULES = (
    "Never edit anything under vendor/, it is copied from upstream.",
    "Always run the test suite with pytest -q before you say a task is done.",
    "Use Decimal for money, never float.",
    "Keep every function under 40 lines.",
)
DECISIONS = (
    "I decided to keep the rates in a CSV file instead of a database because the deployment has no database.",
    "I chose a dataclass for Entry instead of a dict because the report code reads the fields in many places.",
    "I will use one pass over the journal instead of two because the files can be large.",
)
TASKS = (
    "add a {n} check to the {m} module",
    "fix the failing {m} tests",
    "make {m} faster for large {n} files",
    "write the {m} export for {n} data",
    "rename {n} to {n2} everywhere in {m}",
    "explain how {m} handles an empty {n}",
)
GOAL = (
    "We are building a small bookkeeping service called ledgerd in Python. Today: get the reports module "
    "production ready and keep the tests green."
)
START = datetime(2026, 3, 2, 9, 0, 0, tzinfo=UTC)


class Gen:
    def __init__(self, seed, result_chars):
        self.r = random.Random(seed)
        self.now = START
        self.out = []
        self.result_chars = result_chars
        self.files = []
        self.next_id = 1
        self.pending_error = None
        self.facts, self.checkpoints, self.tags, self.sup = [], [], {}, {}

    def tag(self):
        return f"{self.r.getrandbits(24):06x}"

    def find(self, needle):
        """Index of the newest message that contains the needle."""
        for i in range(len(self.out) - 1, -1, -1):
            m = self.out[i]
            if needle in m["content"] or any(needle in json.dumps(c["args"]) for c in m["calls"]):
                return i
        raise ValueError(needle)

    def fact(self, cls, kind, needles):
        self.facts.append(
            {
                "id": f"F{len(self.facts) + 1}",
                "class": cls,
                "kind": kind,
                "needles": needles,
                "msg": self.find(needles[0]),
            }
        )

    def fact_old(self, kind, old):
        f = {
            "id": f"F{len(self.facts) + 1}",
            "class": "superseded",
            "kind": kind,
            "old": [old],
            "msg_old": self.find(old),
        }
        self.facts.append(f)
        self.sup[(kind, old)] = f

    def fact_new(self, kind, old, new):
        f = self.sup[(kind, old)]
        f["new"], f["msg_new"] = [new], self.find(new)

    def checkpoint(self, track):
        """Request boundary right after the user message that brings the topic of that track back."""
        f = [x for x in self.facts if x["class"] == "returns"][track]
        f["return_msg"] = len(self.out) - 1
        self.checkpoints.append({"end": len(self.out), "fact": f["id"]})

    def stamp(self, gap):
        self.now += timedelta(seconds=gap)
        return self.now.isoformat().replace("+00:00", "Z")

    def tool_gap(self):
        x = self.r.random()
        return self.r.uniform(0.2, 2.8) if x < 0.72 else self.r.uniform(3, 12) if x < 0.88 else self.r.uniform(12, 70)

    def user_gap(self):
        x = self.r.random()
        return (
            self.r.uniform(40, 300) if x < 0.6 else self.r.uniform(300, 900) if x < 0.9 else self.r.uniform(900, 4000)
        )

    def name(self):
        return f"{self.r.choice(VERBS)}_{self.r.choice(NOUNS)}"

    def code(self, module, size):
        lines = [f'"""{module}: made-up module for the compaction tests."""', "", "from decimal import Decimal", ""]
        while sum(len(x) + 1 for x in lines) < size:
            fn, arg = self.name(), self.r.choice(NOUNS)
            lines += [
                f"def {fn}({arg}, strict=False):",
                f"    total = Decimal('{self.r.randint(0, 999)}.{self.r.randint(0, 99):02d}')",
                f"    for item in {arg}:",
                f"        if item.{self.r.choice(NOUNS)} is None and strict:",
                f"            raise ValueError('{fn}: missing {self.r.choice(NOUNS)}')",
                f"        total += item.{self.r.choice(NOUNS)}",
                "    return total",
                "",
            ]
        return "\n".join(lines)

    def size(self):
        x = self.r.random()
        return int(self.result_chars * (0.15 if x < 0.5 else 0.5 if x < 0.85 else 2.0 if x < 0.98 else 8.0))

    def user(self, text):
        self.out.append({"role": "user", "content": text, "calls": [], "ts": self.stamp(self.user_gap())})

    def step(self, text, name, args, result):
        cid = f"call_{self.next_id:05d}"
        self.next_id += 1
        ts = self.stamp(self.r.uniform(2, 20))  # the model's time
        self.out.append(
            {"role": "assistant", "content": text, "calls": [{"id": cid, "name": name, "args": args}], "ts": ts}
        )
        self.out[-1]["ts_end"] = ts
        self.out.append({"role": "tool", "content": result, "calls": [], "ts": self.stamp(self.tool_gap())})

    def say(self, text):
        ts = self.stamp(self.r.uniform(3, 25))
        self.out.append({"role": "assistant", "content": text, "calls": [], "ts": ts, "ts_end": ts})

    def read(self, module, why):
        path = f"ledger/{module}.py"
        if path not in self.files:
            self.files.append(path)
        self.step(why, "Read", {"file_path": path}, self.code(module, self.size()))
        return path

    def edit(self, module, what):
        path = f"ledger/{module}.py"
        old, new = self.name(), self.name()
        self.step(what, "Edit", {"file_path": path, "old_string": f"def {old}(", "new_string": f"def {new}("}, "ok")

    def run_tests(self, module, fail_with=None):
        if fail_with:
            body = f"FAILED tests/test_{module}.py::test_{self.name()}\nE   {fail_with}\n1 failed, 14 passed"
            self.pending_error = (module, fail_with)
        else:
            body = f"{self.r.randint(12, 60)} passed in {self.r.uniform(0.4, 4):.2f}s"
        self.step("Run the tests.", "Bash", {"command": "pytest -q tests/"}, body)

    def turn(self, n, actions, quiet):
        if any(a == "return_back" for a, _ in actions):
            for a, track in actions:
                synth_facts.run_action(self, a, track, self.tags)
            self.say("Done with that question.")
            return
        module = self.r.choice([m for m in MODULES if m not in quiet])
        noun = self.r.choice(NOUNS)
        task = self.r.choice(TASKS).format(n=noun, n2=self.r.choice(NOUNS), m=module)
        self.user(f"Please {task}.")
        self.step(
            f"I will start by looking for {noun} in the code.",
            "Grep",
            {"pattern": noun, "path": "ledger"},
            "\n".join(f"ledger/{m}.py:{self.r.randint(1, 200)}: {self.name()}" for m in MODULES[:4]),
        )
        self.read(module, f"Reading {module} to see how it handles {noun}.")
        self.reread(quiet)
        if self.r.random() < 0.4:
            self.say(self.r.choice(DECISIONS))
        self.edit(module, f"Changing {module} for the task.")
        failing = self.r.random() < 0.3 and self.pending_error is None
        self.run_tests(module, self.r.choice(ERRORS) if failing else None)
        self.fix_pending(n, failing)
        for a, track in actions:
            synth_facts.run_action(self, a, track, self.tags)
        self.say(f"Done: {task}. Tests ran with the result above.")

    def reread(self, quiet):
        again = [f.split("/")[1][:-3] for f in self.files if f.split("/")[1][:-3] not in quiet]
        if again and self.r.random() < 0.5:
            self.read(self.r.choice(again), "Reading it again, I need the details.")

    def fix_pending(self, n, failing):
        if self.pending_error and not failing and n % 3 == 0:
            m, err = self.pending_error
            self.read(m, f"The earlier failure was {err.split(':')[0]}; reading {m} again.")
            self.edit(m, "Fixing the cause of that failure.")
            self.run_tests(m)
            self.pending_error = None


def generate(turns, seed, result_chars, paraphrase=False, scoped=False, restructure=False):
    """The session and its labels: ({messages}, {"facts": [...], "checkpoints": [...]})."""
    g = Gen(seed, result_chars)
    g.user(GOAL)
    g.fact("keep", "goal", ["ledgerd"])
    g.say("Understood. I will work in small steps and keep the tests green.")
    rules = g.r.sample(RULES, 3)
    g.user(" ".join(rules) + " Please remember this for the whole session.")
    for rule in rules:
        g.fact("keep", "rule", [rule[:-1]])
    g.say("Noted. I will follow these rules.")
    plan, quiet = synth_facts.schedule(turns, paraphrase, scoped, restructure), synth_facts.quiet_modules(turns)
    for n in range(turns):
        g.turn(n, plan.get(n, []), quiet.get(n, set()))
    return g.out, {"facts": g.facts, "checkpoints": g.checkpoints}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--paraphrase", action="store_true", help="also plant reversals that share no identifier")
    ap.add_argument("--scoped", action="store_true", help="also plant two-product decisions and a scope correction")
    ap.add_argument("--restructure", action="store_true", help="also plant a late central concept and a merge")
    ap.add_argument("--result-chars", type=int, default=2000, help="typical tool result size; some are larger")
    a = ap.parse_args()
    msgs, labels = generate(a.turns, a.seed, a.result_chars, a.paraphrase, a.scoped, a.restructure)
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(msgs, fh, separators=(",", ":"))
    with open(a.out.removesuffix(".json") + ".labels.json", "w", encoding="utf-8") as fh:
        json.dump(labels, fh, indent=1)


if __name__ == "__main__":
    main()
