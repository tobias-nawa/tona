# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Playwright tests for #1415: the model picker lists chat models only and names no model while none is loaded."""

from __future__ import annotations

from harness import expect, wait_until

SPEECH = ("Cohere Transcribe", "Nemotron 3 Diarization")


def _menu_names(page) -> list[str]:
    page.click("#model-btn")
    names = page.locator("#model-menu .model-opt-name").all_text_contents()
    page.keyboard.press("Escape")
    return names


def _open(env):
    page = env.open()
    wait_until(lambda: page.inner_text("#model-name").strip() not in ("", "No model"), "the picker has a label")
    return page


def test_picker_lists_chat_models_only(env) -> None:
    page = _open(env)
    names = _menu_names(page)
    expect(names == ["Ornith 1.5 35B", "Coder"], f"only chat models are listed: {names}")
    expect(page.inner_text("#model-name") == "Ornith 1.5 35B", "the loaded model is selected")


def test_picker_names_no_model_while_stopped(env) -> None:
    env.fx.engine("down")
    page = _open(env)
    label = page.inner_text("#model-name")
    expect(label == "Choose a model", f"a stopped engine selects no model: {label!r}")
    names = _menu_names(page)
    expect(not any(s in n for n in names for s in SPEECH), f"no speech model in the list: {names}")
    expect(page.locator("#model-menu [aria-selected=true]").count() == 0, "no row is marked as current")


PICKER = [test_picker_lists_chat_models_only, test_picker_names_no_model_while_stopped]
