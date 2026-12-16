# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Every gate script with a command line entry runs somewhere: pre-commit, the justfile, a workflow, or as a module
imported by a gate that does. A gate that nothing calls reports nothing, and the gap stays invisible."""

import re

from conftest import ROOT

GATES = ROOT / "tools/gates"
MAIN = re.compile(r"""^if __name__ == ["']__main__["']:""", re.M)


def wiring_text():
    parts = [ROOT / ".pre-commit-config.yaml", ROOT / "justfile", *sorted((ROOT / ".github/workflows").glob("*.yml"))]
    return "\n".join(p.read_text(encoding="utf-8") for p in parts if p.is_file())


def imported_modules(path):
    text = path.read_text(encoding="utf-8")
    found = set(re.findall(r"^\s*import (\w+)", text, re.M)) | set(re.findall(r"^\s*from (\w+) import", text, re.M))
    return found


def unwired_gates():
    text = wiring_text()
    runnable = {p.stem: p for p in GATES.glob("*.py") if MAIN.search(p.read_text(encoding="utf-8"))}
    wired = {s for s in runnable if re.search(rf"\b{re.escape(s)}\.py\b", text)}
    # a gate imported by a wired gate is part of it; follow the imports until nothing new is wired
    stems = {p.stem: p for p in GATES.glob("*.py")}
    todo = list(wired)
    reached = set(wired)
    while todo:
        for mod in imported_modules(stems[todo.pop()]):
            if mod in stems and mod not in reached:
                reached.add(mod)
                todo.append(mod)
    return sorted(set(runnable) - reached)


def test_every_gate_with_an_entry_point_is_wired():
    assert unwired_gates() == [], "gates that no hook, recipe, or workflow runs: " + ", ".join(unwired_gates())


def test_the_check_sees_an_unwired_gate(tmp_path, monkeypatch):
    import sys

    mod = sys.modules[__name__]
    gates = tmp_path / "tools/gates"
    gates.mkdir(parents=True)
    (gates / "wired.py").write_text("import helper\nif __name__ == '__main__':\n    pass\n")
    (gates / "helper.py").write_text("if __name__ == '__main__':\n    pass\n")
    (gates / "lonely.py").write_text('if __name__ == "__main__":\n    pass\n')
    (tmp_path / "justfile").write_text("check:\n    python3 tools/gates/wired.py\n")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "GATES", gates)
    assert unwired_gates() == ["lonely"]
