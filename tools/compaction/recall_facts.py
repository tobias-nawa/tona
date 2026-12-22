# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Facts and wordings of the recall bench (recall_bench.py): made-up settings of a bookkeeping service, each with the
words it is stated in and the other ways to ask for it. All text is invented for this test.

A fact: subj (what it is about), thing (what is set), value, the German words of both, other English words for both
(alt_), and category (the role word of "the limit we set earlier"). The English statement and the questions are
built from these fields in recall_bench.py.
"""

import json
from pathlib import Path

FIELDS = ("subj", "thing", "value", "alt_subj", "alt_thing", "subj_de", "thing_de", "category")

TABLE = """
invoice export|retry limit|7|billing dump|maximum attempts|limit
audit log|retention period|90 days|review journal|storage duration|duration
batch import|chunk size|500 rows|bulk loader|portion length|size
report cache|expiry time|15 minutes|summary memo|validity span|duration
rates file|download timeout|20 seconds|exchange table|fetch deadline|limit
csv parser|strict mode|disabled|table reader|pedantic switch|switch
store|backup schedule|nightly at 02:00|repository|archive routine|schedule
cli|default output format|json|command line tool|standard print layout|format
journal|rounding mode|half even|bookkeeping record|cents handling|mode
rules engine|maximum recursion depth|12|policy evaluator|nesting ceiling|limit
account sync|polling interval|45 seconds|ledger mirror|refresh cadence|interval
payment gateway|api key name|stripe_live|card processor|credential label|name
balance check|tolerance|0.01|reconciliation test|allowed deviation|limit
period close|lock date|the 5th of each month|month end|freeze day|date
tax table|source url|tax.example.org|levy chart|origin address|address
mail notifier|sender address|ledgerd@example.org|email alert|from field|address
test database|fixture path|tests/data/fixtures|sample data store|seed location|path
deploy script|target environment|staging-eu|release routine|destination stage|target
user import|duplicate policy|skip|member upload|clash handling|policy
currency module|base currency|EUR|money component|home denomination|currency
log writer|rotation size|50 MB|trace recorder|rollover threshold|size
session cookie|lifetime|8 hours|login token|validity duration|duration
pdf renderer|page margin|20 mm|document printer|border width|size
webhook|signature algorithm|hmac-sha256|callback receiver|signing scheme|algorithm
"""
GERMAN = json.loads((Path(__file__).resolve().parents[2] / "bench" / "quality" / "recall-german.json").read_text())
FACTS = [
    (*line.split("|")[:5], de[0], de[1], line.split("|")[5])
    for line, de in zip(TABLE.strip().splitlines(), GERMAN["facts"], strict=True)
]


def fact(i):
    return dict(zip(FIELDS, FACTS[i], strict=True))


def snake(words):
    return "_".join(words.lower().replace("-", " ").split())


def statement(f, placement, lang):
    """(user text, assistant text, tool output or None): the sentence that carries the fact, per place. A German
    statement exists for user messages and decisions only (config files carry English keys)."""
    if lang == "de":
        if placement == "user":
            return GERMAN["user"].format(**f), None, None
        return None, GERMAN["decision"].format(**f), None
    if placement == "user":
        return f"For the {f['subj']}, the {f['thing']} is {f['value']}. Keep it like that. Then continue.", None, None
    if placement == "decision":
        return None, f"I decided that the {f['thing']} of the {f['subj']} will be {f['value']}.", None
    path = f"config/{snake(f['subj'])}.yaml"
    body = f"{snake(f['subj'])}:\n  {snake(f['thing'])}: {f['value']}\n  enabled: true\n"
    return f"Please look at {path} and tell me if it needs a change.", None, f"$ cat {path}\n{body}"


def plural(phrase):
    head, _, last = phrase.rpartition(" ")
    if last.endswith("y") and last[-2:-1] not in "aeiou":
        last = last[:-1] + "ies"
    elif last.endswith("s"):
        last += "es"
    else:
        last += "s"
    return (head + " " + last).strip()


def question(f, kind, style="task"):
    """The request text of a kind: same, other, inflect (plural forms), xlang_de (German about English text),
    xlang_en (English about German text), same_de (German about German text), role. Style `task` is an instruction
    with filler words, `ask` a short focused question."""
    en = {
        "same": (f["thing"], f["subj"]),
        "other": (f["alt_thing"], f["alt_subj"]),
        "xlang_en": (f["thing"], f["subj"]),
        "inflect": (plural(f["thing"]), plural(f["subj"])),
    }
    if kind in en:
        thing, subj = en[kind]
        if style == "ask":
            return f"What was the {thing} of the {subj}?"
        return f"Please change the {thing} of the {subj} back to what we agreed."
    if kind in ("xlang_de", "same_de"):
        if style == "ask":
            return GERMAN["ask"].format(**f)
        return GERMAN["task"].format(**f)
    if kind == "role":
        if style == "ask":
            return f"What was the {f['category']} we set earlier for the {f['subj']}?"
        return f"Use the {f['category']} we set earlier for the {f['subj']} again."
    raise ValueError(kind)


def generic_question(f):
    """A request that needs nothing old but shares the words of a setting."""
    return f"In general, what is a sensible {f['thing']} for a small service like this?"


NEW_TOPIC = (
    "Add a dark mode toggle to the settings page of the web interface.",
    "Write a short README section that explains how to install the package.",
    "Translate the error messages of the login form into Spanish.",
    "Draw a diagram of the deployment pipeline for the team wiki.",
    "Explain the difference between a mutex and a semaphore.",
)
