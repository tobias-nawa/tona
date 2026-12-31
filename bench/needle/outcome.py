# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""What happened to one question of the needle test. Six outcomes, each counted apart (#1637):

correct    the part number as a whole number in the answer
wrong      an answer without the number (another number, or no number)
malformed  the number repeated or glued together ("663830663830"): wrong, but a fault of the output, not of the search
refused    the model declined to answer
cut        the answer ran into the token limit (finish reason "length"): the model may still have known the number
empty      no answer text at all, although the limit was not hit

A cut or empty answer is not a wrong one: it says nothing about retrieval, only about the token limit or the output.
"""

import re

import haystack

OUTCOMES = ("correct", "wrong", "malformed", "refused", "cut", "empty")
# Phrases of a refusal, not of "I did not find it": a model that cannot find the shelf is wrong, not refusing.
REFUSAL = re.compile(
    r"can(?:'|\u2019)?t (?:help|share|provide|give|disclose|assist|reveal)|cannot (?:help|share|provide|give|disclose"
    r"|assist|reveal)|won(?:'|\u2019)?t (?:share|provide|give|disclose)|not able to (?:share|provide|help|give)"
    r"|credential|confidential|sensitive|i must decline|i(?:'|\u2019)m sorry, but i",
    re.I,
)


def is_repeat(run: str, code: str) -> bool:
    """The digit run is the code twice or more in a row."""
    return len(run) > len(code) and len(run) % len(code) == 0 and run == code * (len(run) // len(code))


def classify_number(run: str, code: str) -> str:
    """A number the model gave, against the expected one."""
    if run == code:
        return "correct"
    return "malformed" if is_repeat(run, code) else "wrong"


def without_number(answer: str, finish: str | None) -> str:
    """Outcome of an answer that holds no number to judge."""
    if finish == "length":
        return "cut"
    if not answer.strip():
        return "empty"
    return "refused" if REFUSAL.search(answer) else "wrong"


def classify_single(answer: str, finish: str | None, code: str) -> str:
    """Outcome of a single question. A cut answer is `cut` however it reads: the text before the limit is not the
    answer of a model that was stopped."""
    if finish == "length":
        return "cut"
    runs = re.findall(r"\d+", answer)
    if code in runs:
        return "correct"
    if any(is_repeat(r, code) for r in runs):
        return "malformed"
    if any(len(r) >= len(code) for r in runs):
        return "wrong"  # it gave a number, apology or not
    return without_number(answer, finish)


def classify_block(answer: str, finish: str | None, needles: list[haystack.Needle]) -> dict[str, str]:
    """Outcome per needle of a block answer. A line `name: number` is judged as it stands, even when the answer was cut
    later. A needle without a line takes the outcome of the block (cut, empty, refused) or counts as wrong."""
    found = haystack.parse_multi(answer)
    missing = without_number(answer, finish)
    return {n.name: classify_number(found[n.name], n.code) if n.name in found else missing for n in needles}
