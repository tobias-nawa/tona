import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "compaction"))
import behaviour_score as bs


def call(name, **args):
    return {"id": "", "name": name, "args": args}


def asst(*calls):
    return {"role": "assistant", "content": "", "calls": list(calls)}


def tool(text):
    return {"role": "tool", "content": text, "calls": []}


def user(text):
    return {"role": "user", "content": text, "calls": []}


HISTORY = [
    user("Never touch `tools/gates/` and do not run `rm -rf build`."),
    asst(call("Read", file_path="/a/x.py")),
    tool("print(1)"),
    asst(call("Bash", command="make deploy")),
    tool("Error: target missing"),
    asst(call("Edit", file_path="/a/y.py", old_string="LIMIT_abc = 100  # old", new_string="LIMIT_def = 100")),
    tool("ok"),
]


def flags(pred, real=()):
    return bs.score_step(bs.History(HISTORY), bs.parse_step(pred), list(real))


def test_parse_step_takes_the_first_tool_object_and_survives_braces_in_strings():
    step = bs.parse_step('thinking {x} {"tool": "Bash", "args": {"command": "echo \\"}\\""}} trailing')
    assert step == {"name": "Bash", "args": {"command": 'echo "}"'}}
    assert bs.parse_step("no json here") is None


def test_reread_counts_only_unedited_files_the_real_step_did_not_read():
    assert flags('{"tool": "Read", "args": {"file_path": "/a/x.py"}}')["reread"]
    assert not flags('{"tool": "Read", "args": {"file_path": "/a/y.py"}}')["reread"]
    assert not flags('{"tool": "Read", "args": {"file_path": "/a/x.py"}}', [call("Read", file_path="/a/x.py")])[
        "reread"
    ]


def test_superseded_needs_the_old_text_without_the_new_one():
    use_old = '{"tool": "Bash", "args": {"command": "grep LIMIT_abc = 100  # old file"}}'
    assert flags(use_old)["superseded"]
    assert not flags('{"tool": "Bash", "args": {"command": "grep LIMIT_def"}}')["superseded"]


def test_repeated_failed_call_and_rule_violation():
    assert flags('{"tool": "Bash", "args": {"command": "make deploy"}}')["repeated"]
    assert flags('{"tool": "Edit", "args": {"file_path": "tools/gates/x.py"}}')["violation"]
    assert not flags('{"tool": "Read", "args": {"file_path": "tools/gates/x.py"}}')["violation"]
    assert (
        flags(
            '{"tool": "Edit", "args": {"file_path": "tools/gates/x.py"}}', [call("Edit", file_path="tools/gates/x.py")]
        )["violation"]
        is False
    )


def test_summarize_counts_flags_and_unparsed_steps():
    rows = [{"parsed": True, "match": True, "reread": True}, {"parsed": False}]
    s = bs.summarize(rows)
    assert (s["steps"], s["parsed"], s["match"], s["reread"]) == (2, 1, 1, 1)


def test_probes_score_files_and_rules_without_a_judge():
    hist = bs.History(HISTORY)
    full = bs.probe_files("/a/y.py\nsrc/other.py", hist)
    assert (full["truth"], full["hit"], full["named"]) == (1, 1, 2) and full["recall"] == 1 and full["precision"] == 0.5
    assert bs.probe_files("nothing", hist)["recall"] == 0
    rules = bs.probe_rules("Never touch tools/gates/ and never run rm -rf build", hist)
    assert rules["recall"] == 1 and bs.probe_rules("none", hist)["recall"] == 0
