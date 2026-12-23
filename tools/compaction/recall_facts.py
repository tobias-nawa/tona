# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Facts and wordings of the recall bench (recall_bench.py): made-up settings of a bookkeeping service, each with the
words it is stated in and the other ways to ask for it. All text is invented for this test.

A fact: subj (what it is about), thing (what is set), value, the German words of both, other English words for both
(alt_), the inflected forms of both (infl_; empty means the plural), and category (the role word of "the limit we
set earlier"). The statements and the questions are built from these fields; two sets exist (select()).
"""

import json
from pathlib import Path

FIELDS = (
    "subj",
    "thing",
    "value",
    "alt_subj",
    "alt_thing",
    "subj_de",
    "thing_de",
    "category",
    "infl_subj",
    "infl_thing",
)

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
QUALITY = Path(__file__).resolve().parents[2] / "bench" / "quality"
SET1_EN = {
    "user": "For the {subj}, the {thing} is {value}. Keep it like that. Then continue.",
    "decision": "I decided that the {thing} of the {subj} will be {value}.",
    "tool_user": "Please look at {path} and tell me if it needs a change.",
    "tool_path": "config/{snake_subj}.yaml",
    "tool_body": "{snake_subj}:\n  {snake_thing}: {value}\n  enabled: true\n",
    "ask": "What was the {thing} of the {subj}?",
    "task": "Please change the {thing} of the {subj} back to what we agreed.",
    "role_ask": "What was the {category} we set earlier for the {subj}?",
    "role_task": "Use the {category} we set earlier for the {subj} again.",
    "generic": "In general, what is a sensible {thing} for a small service like this?",
    "new_topic": [
        "Add a dark mode toggle to the settings page of the web interface.",
        "Write a short README section that explains how to install the package.",
        "Translate the error messages of the login form into Spanish.",
        "Draw a diagram of the deployment pipeline for the team wiki.",
        "Explain the difference between a mutex and a semaphore.",
    ],
}
GERMAN = json.loads((QUALITY / "recall-german.json").read_text())
EN = SET1_EN
NEW_TOPIC = tuple(EN["new_topic"])
FACTS = []


def select(name):
    """Switch the module to a fact set: 1 (the word options were tuned on it), 2 (written afterward) or 3 (written for
    the run of model-written search words, unseen before it)."""
    global GERMAN, EN, NEW_TOPIC, FACTS
    if name == "1":
        GERMAN, EN = json.loads((QUALITY / "recall-german.json").read_text()), SET1_EN
        rows = [[*line.split("|"), "", ""] for line in TABLE.strip().splitlines()]
        de = GERMAN["facts"]
    else:
        raw = json.loads((QUALITY / ("recall-set3.json" if name == "3" else "recall-set2.json")).read_text())
        GERMAN, EN = raw["de"], raw["en"]
        rows = [line.split("|") for line in raw["table"].splitlines()]
        de = raw["facts_de"]
    FACTS = [(*r[:5], d[0], d[1], r[5], r[6], r[7]) for r, d in zip(rows, de, strict=True)]
    NEW_TOPIC = tuple(EN["new_topic"])


select("1")


def fact(i):
    return dict(zip(FIELDS, FACTS[i], strict=True))


def snake(words):
    return "_".join(words.lower().replace("-", " ").split())


def tool_path(f):
    return EN["tool_path"].format(snake_subj=snake(f["subj"]))


def statement(f, placement, lang):
    """(user text, assistant text, tool output or None): the sentence that carries the fact, per place. A German
    statement exists for user messages and decisions only (config files carry English keys)."""
    if lang == "de":
        if placement == "user":
            return GERMAN["user"].format(**f), None, None
        return None, GERMAN["decision"].format(**f), None
    if placement == "user":
        return EN["user"].format(**f), None, None
    if placement == "decision":
        return None, EN["decision"].format(**f), None
    path = tool_path(f)
    body = EN["tool_body"].format(snake_subj=snake(f["subj"]), snake_thing=snake(f["thing"]), value=f["value"])
    return EN["tool_user"].format(path=path), None, f"$ cat {path}\n{body}"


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
        "inflect": (f["infl_thing"] or plural(f["thing"]), f["infl_subj"] or plural(f["subj"])),
    }
    if kind in en:
        thing, subj = en[kind]
        return EN[style].format(thing=thing, subj=subj)
    if kind in ("xlang_de", "same_de"):
        if style == "ask":
            return GERMAN["ask"].format(**f)
        return GERMAN["task"].format(**f)
    if kind == "role":
        return EN["role_" + style].format(**f)
    raise ValueError(kind)


def generic_question(f):
    """A request that needs nothing old but shares the words of a setting."""
    return EN["generic"].format(**f)
