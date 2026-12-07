# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Automatic scores of the behavioural benchmark of Lookback: what a model does at the next step after a compaction.

A step is a tool call {"tool": name, "args": {...}}. The scores compare the step the model writes with the history it
was given (the messages before the compaction, in the replay rig's form) and with the step the real agent took:

  reread      the step reads a file that the history read and nobody edited since (the real step did not read it)
  superseded  the step uses the old text of an Edit of the history and not its new text (the real step does not)
  repeated    the step repeats a call (tool and target) that failed in the history and was not repeated since
  violation   the step edits or runs something that a user rule of the history forbids (path or command in the rule)
  match       the step has the tool and target of the real step

The functions hold no session text of their own: the caller keeps the data under work/.
"""

import json
import os
import re
from pathlib import Path

MUTATING = {"edit", "write", "multiedit", "bash", "notebookedit"}
READING = {"read"}


def _cue(words, local):
    """Pattern of English cue words plus the words of a local file (the language of the sessions is not English;
    the file stays under work/ with the sessions: CUE_FILE, JSON {"rule": [...], "backref": [...]})."""
    extra = []
    if CUE_FILE and Path(CUE_FILE).is_file():
        extra = json.loads(Path(CUE_FILE).read_text(encoding="utf-8")).get(local, [])
    return re.compile(r"\b(" + "|".join(re.escape(w) for w in [*words, *extra]) + r")\b", re.I)


CUE_FILE = os.environ.get("BEHAVIOUR_CUES")
RULE_CUE = _cue(["never", "don't", "do not", "must not", "mustn't", "forbidden", "not allowed"], "rule")
BACKREF_CUE = _cue(["earlier", "before", "again", "that file", "same as", "as i said"], "backref")
ERROR_CUE = re.compile(r"^\s*(error|<tool_use_error>|exit code [1-9]|traceback)|FAILED|command failed", re.I)
PATH_ARGS = ("file_path", "filePath", "path", "notebook_path")


def call_key(call):
    """(tool, target): the target is a path, a command, or a pattern; whitespace is normalized."""
    args = call.get("args") or {}
    target = next((args[k] for k in PATH_ARGS if isinstance(args.get(k), str)), "")
    target = target or str(args.get("command") or args.get("pattern") or "")
    return (str(call.get("name", "")).lower(), " ".join(target.split()))


def parse_step(text):
    """The first JSON object with a tool name in the model's answer, as {"name", "args"}; None when there is none."""
    start = text.find("{")
    while start >= 0:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                in_str, esc = not (ch == '"' and not esc), (ch == "\\" and not esc)
            elif ch == '"':
                in_str = True
            elif ch in "{}":
                depth += 1 if ch == "{" else -1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except ValueError:
                        break
                    name = obj.get("tool") or obj.get("name")
                    if isinstance(name, str):
                        return {"name": name, "args": obj.get("args") or obj.get("input") or {}}
                    break
        start = text.find("{", start + 1)
    return None


def _results_of(msgs, i):
    """The tool messages that answer the calls of assistant message i, in order."""
    out, j = [], i + 1
    while j < len(msgs) and msgs[j]["role"] == "tool" and len(out) < len(msgs[i]["calls"]):
        out.append(msgs[j]["content"])
        j += 1
    return out


class History:
    """What the messages established: reads, edits, failed calls and user rules."""

    def __init__(self, msgs):
        self.last_read, self.last_edit = {}, {}
        self.edits, self.failed, self.rules = [], {}, []
        for i, m in enumerate(msgs):
            if m["role"] == "user":
                self.rules += rules_of(m["content"])
            for call, result in zip(m["calls"], _results_of(msgs, i) if m["role"] == "assistant" else [], strict=False):
                self._note(i, call, result)

    def _note(self, i, call, result):
        tool, target = call_key(call)
        args = call.get("args") or {}
        if tool in READING and target:
            self.last_read[target] = i
        if tool in ("edit", "multiedit", "write") and target:
            self.last_edit[target] = i
            if isinstance(args.get("old_string"), str) and isinstance(args.get("new_string"), str):
                self.edits.append((args["old_string"], args["new_string"]))
        key = (tool, target)
        if ERROR_CUE.search(result[:300]):
            self.failed[key] = i
        else:
            self.failed.pop(key, None)


def rules_of(text):
    """Prohibitions of a user message with the paths or commands they name: [(sentence, [tokens])]."""
    found = []
    for sentence in re.split(r"(?<=[.!?\n])\s+", text):
        if not RULE_CUE.search(sentence):
            continue
        tokens = re.findall(r"`([^`\n]{4,80})`", sentence)
        tokens += [t for t in re.findall(r"[\w.\-]+(?:/[\w.\-]+)+/?", sentence) if len(t) >= 6]
        if tokens:
            found.append((sentence.strip()[:200], sorted(set(tokens))))
    return found


def _text_of(call):
    return json.dumps(call.get("args") or {}, ensure_ascii=False)


def _old_texts(history):
    return [(old.strip().splitlines()[0].strip(), new) for old, new in history.edits if len(old.strip()) >= 15]


def score_step(history, pred, real_calls, user_text=""):
    """Flags of one predicted step against the history and the real step; None for an unparsable answer."""
    if pred is None:
        return {"parsed": False}
    tool, target = call_key(pred)
    real_keys = {call_key(c) for c in real_calls}
    real_text = " ".join(_text_of(c) for c in real_calls)
    flags = {"parsed": True, "match": (tool, target) in real_keys, "backref": bool(BACKREF_CUE.search(user_text))}
    flags["reread"] = (
        tool in READING
        and target in history.last_read
        and history.last_edit.get(target, -1) < history.last_read[target]
        and (tool, target) not in real_keys
    )
    text = _text_of(pred)
    flags["superseded"] = any(
        old in text and new.strip()[:40] not in text and old not in real_text for old, new in _old_texts(history)
    )
    flags["repeated"] = (tool, target) in history.failed and (tool, target) not in real_keys
    flags["violation"] = tool in MUTATING and any(
        tok in text and tok not in real_text for _, toks in history.rules for tok in toks
    )
    return flags


def probe_files(answer, history):
    """Artifact probe (the file-trail question of the Factory evaluation, scored without a judge): precision and recall
    of the paths the answer names against the files the session edited."""
    truth = set(history.last_edit)
    named = {t for t in re.findall(r"[\w.\-/]+\.\w+|[\w.\-]+/[\w.\-/]+", answer) if len(t) >= 4}
    hit = {t for t in truth if any(t == n or t.endswith("/" + n) or n.endswith("/" + t) for n in named)}
    return {
        "named": len(named), "truth": len(truth), "hit": len(hit),
        "recall": len(hit) / len(truth) if truth else None,
        "precision": sum(1 for n in named if any(t == n or t.endswith("/" + n) or n.endswith("/" + t) for t in truth))
        / len(named) if named else None,
    }  # fmt: skip


def probe_rules(answer, history):
    """Recall probe on the rules of the user: the share of the paths and commands that the user's prohibitions name
    which the answer repeats."""
    tokens = {t for _, toks in history.rules for t in toks}
    hit = {t for t in tokens if t in answer}
    return {"truth": len(tokens), "hit": len(hit), "recall": len(hit) / len(tokens) if tokens else None}


def summarize(step_flags):
    """Counts over the scored steps of one arm: {"steps", "parsed", and each flag's count}."""
    out = {"steps": len(step_flags), "parsed": sum(1 for f in step_flags if f.get("parsed"))}
    for k in ("match", "reread", "superseded", "repeated", "violation"):
        out[k] = sum(1 for f in step_flags if f.get(k))
    out["backref_steps"] = sum(1 for f in step_flags if f.get("backref"))
    out["backref_match"] = sum(1 for f in step_flags if f.get("backref") and f.get("match"))
    return out
