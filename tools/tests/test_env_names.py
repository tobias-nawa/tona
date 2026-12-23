# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""A setting of docs/use/environment.md is named after what it does, never after a model.

One person switches between models while tona.conf holds one value per setting, so `TONA_KV_FORMAT` serves every
model and a model that does not support the value starts in its own default and says so. The model words come from
data/modeldb (the first word of the name and of the id of every record), not from a list kept here.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT = ROOT / "docs" / "use" / "environment.md"
MIN_WORD = 4  # shorter first words ("o3", "glm") are not told apart from plain words

# First words of model families that are also plain words in a setting name (TONA_VRAM_STEP_SLOTS)
PLAIN_WORDS = {"step"}


def model_words() -> set[str]:
    words: set[str] = set()
    for path in (ROOT / "data" / "modeldb" / "models").glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        for field in (record["name"], record["id"]):
            word = re.split(r"[^A-Za-z0-9]+", field)[0].lower()
            if len(word) >= MIN_WORD and not word.isdigit():
                words.add(word)
    return words - PLAIN_WORDS


def documented_settings() -> list[str]:
    return re.findall(r"^\| `(TONA_[A-Z0-9_]+)`", ENVIRONMENT.read_text(encoding="utf-8"), re.M)


def test_the_list_of_model_words_is_not_empty():
    assert len(model_words()) > 100


def test_no_setting_is_named_after_a_model():
    words = model_words()
    named = sorted(
        (name, part) for name in set(documented_settings()) for part in name.lower().split("_")[1:] if part in words
    )
    assert named == [], f"settings named after a model (name them after what they do): {named}"
