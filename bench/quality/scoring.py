# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Deterministic parsers, instruction verifiers, language-purity check, and paired bootstrap."""

import json
import random
import re

REFUSAL_RE = {
    "de": re.compile(
        r"nicht\s+(verfügbar|bekannt|veröffentlicht|enthalten|angegeben|genannt|"
        r"abgeschlossen|zertifiziert|offengelegt|vorhanden|möglich)"
        r"|keine\s+(?:\w+\s+){0,3}(angaben|informationen|daten|offizielle|ergebnisse)"
        r"|wurde[n]?\s+(noch\s+)?nicht|nicht\s+zu\s+finden|liegen\s+nicht\s+vor|fehlen|ausgelassen",
        re.I,
    ),
    "en": re.compile(
        r"(?:not|n't)\s+(?:been\s+)?(available|disclosed|disclose|published|publish|certified|completed|provided|"
        r"stated|mentioned|included|listed|known|public|reported|have\s+information)"
        r"|no\s+(official|public|available|certified|final)\s+\w+|omitted"
        r"|cannot\s+(determine|confirm|find|verify)"
        r"|does\s+not\s+(state|specify|include|contain|mention|provide)"
        r"|has\s+not\s+(disclosed|published|been\s+completed|been\s+certified)"
        r"|will\s+not\s+be\s+published|missing\s+from",
        re.I,
    ),
    "fr": re.compile(
        r"(pas|non)\s+(disponible|divulgué|publié|certifié|achevé|complété|"
        r"fourni|indiqué|mentionné|communiqué|connu|pu\s+trouver)"
        r"|n'est\s+pas|ne\s+peux\s+pas|ne\s+figure\s+pas|ne\s+contiennent\s+pas|n'a\s+pas\s+(divulgué|publié|été)"
        r"|aucune?\s+(information|donnée|chiffre|autonomie|résultat)|omis"
        r"|pas\s+encore\s+(été|publié|certifié|terminé)",
        re.I,
    ),
    "es": re.compile(
        r"no\s+(?:se\s+)?(está|están|encuentra|ha|han|fue|fueron|consta|aparece|"
        r"incluye|contiene|menciona|indica|proporciona|dispone|puedo)"
        r"|no\s+(disponible|divulgad|publicad|certificad|completad|conocid)"
        r"|sin\s+(datos|información|certificar|publicar)|omitid|falta[n]?|desconoc",
        re.I,
    ),
    "it": re.compile(
        r"non\s+(?:è|sono|si\s+trova|ha|hanno|stato|stata|stati|state|contiene|contengono|"
        r"include|includono|riporta|fornisce|indica|menziona|dispone|posso)"
        r"|non\s+(disponibil|divulgat|pubblicat|certificat|completat|not[oaie]|conosciut)"
        r"|nessun[ao]?\s+(dato|dati|informazion|cifr|risultat|autonomia)"
        r"|omess[oaie]|manca(?:no)?|sconosciut",
        re.I,
    ),
}

STOPWORDS = {
    "de": {
        "der",
        "die",
        "das",
        "und",
        "ist",
        "ein",
        "eine",
        "für",
        "mit",
        "auf",
        "nicht",
        "von",
        "den",
        "des",
        "zu",
        "im",
        "in",
        "dem",
        "sich",
        "sind",
        "als",
        "werden",
        "oder",
        "auch",
    },
    "en": {
        "the",
        "and",
        "is",
        "are",
        "for",
        "with",
        "that",
        "this",
        "from",
        "not",
        "have",
        "has",
        "was",
        "were",
        "can",
        "will",
        "which",
        "their",
        "about",
        "into",
    },
    "fr": {
        "le",
        "la",
        "les",
        "des",
        "une",
        "est",
        "sont",
        "pour",
        "avec",
        "dans",
        "pas",
        "que",
        "qui",
        "sur",
        "par",
        "plus",
        "aux",
        "du",
        "au",
        "nous",
        "vous",
        "être",
    },
    "es": {
        "el",
        "la",
        "los",
        "las",
        "una",
        "es",
        "son",
        "para",
        "con",
        "por",
        "que",
        "del",
        "en",
        "no",
        "se",
        "como",
        "más",
        "pero",
        "sobre",
        "entre",
        "esta",
        "este",
    },
    "it": {
        "il",
        "lo",
        "la",
        "le",
        "gli",
        "un",
        "una",
        "che",
        "per",
        "con",
        "non",
        "sono",
        "nel",
        "nella",
        "del",
        "della",
        "dei",
        "delle",
        "degli",
        "sul",
        "sulla",
        "come",
        "più",
        "anche",
        "tra",
        "questo",
        "questa",
        "essere",
    },
}


def strip_think(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<thought>.*?</thought>", "", text, flags=re.S)
    return text.strip()


def lang_pure(text: str, lang: str) -> bool:
    words = re.findall(r"[a-zA-Zäöüßéèêëàâîïôùûçñáíóúüìò]+", text.lower())
    if len(words) < 6:
        return True
    scores = {lg: sum(1 for w in words if w in sw) for lg, sw in STOPWORDS.items()}
    if lang == "en":
        return scores["en"] >= max(v for k, v in scores.items() if k != "en") or scores["en"] >= 1
    if scores[lang] == 0 and scores["en"] >= 3:
        return False
    return scores[lang] >= scores["en"] or (scores[lang] >= 1 and scores["en"] <= scores[lang] + 1)


def extract_mcq(text: str) -> str:
    clean = strip_think(text)
    matches = list(
        re.finditer(r"(?:Antwort|Answer|Réponse|Respuesta|Risposta)\s*:\s*[*`(\[]*\s*([A-D])\b", clean, re.I)
    )
    if matches:
        return matches[-1].group(1).upper()
    bold = list(re.finditer(r"\*\*([A-D])\*\*", clean))
    if bold:
        return bold[-1].group(1).upper()
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if lines:
        for pat in (r"^\s*[*`(\[]*([A-D])[)*`.\]]*\s*$", r"\b([A-D])\)?\.?\s*$"):
            m = re.search(pat, lines[-1])
            if m:
                return m.group(1).upper()
    return ""


def parse_num_token(tok: str) -> float | None:
    s = tok.strip().replace("\u00a0", " ").replace(" ", "")
    s = re.sub(r"[$€£%]", "", s)
    if re.match(r"^-?\d{1,3}(\.\d{3})+$", s):
        s = s.replace(".", "")
    elif re.match(r"^-?\d{1,3}(,\d{3})+$", s):
        s = s.replace(",", "")
    elif re.match(r"^-?\d+,\d+$", s):
        s = s.replace(",", ".")
    elif re.match(r"^-?\d{1,3}(,\d{3})+\.\d+$", s):
        s = s.replace(",", "")
    elif re.match(r"^-?\d{1,3}(\.\d{3})+,\d+$", s):
        s = s.replace(".", "").replace(",", ".")
    try:
        return float(s)
    except ValueError:
        return None


def extract_math(text: str) -> float | None:
    clean = strip_think(text)
    matches = list(re.finditer(r"(?:Antwort|Answer|Réponse|Respuesta|Risposta)\s*:\s*([^\n]+)", clean, re.I))
    target = matches[-1].group(1) if matches else (clean.splitlines()[-1] if clean.splitlines() else "")
    nums = re.findall(r"-?\d+(?:[.,\s]\d{3})*(?:[.,]\d+)?", target)
    if not nums:
        nums = re.findall(r"-?\d+(?:[.,]\d+)?", clean)
    for cand in reversed(nums):
        val = parse_num_token(cand)
        if val is not None:
            return val
    return None


def _check_json_keys(clean: str, spec: dict, lang: str) -> bool:
    try:
        obj = json.loads(clean)
    except ValueError:
        return False
    return isinstance(obj, dict) and set(obj.keys()) == set(spec["keys"][lang])


def _check_bullets(clean: str, spec: dict, _lang: str) -> bool:
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return len(lines) == spec["count"] and all(ln.startswith("- ") for ln in lines)


def _check_sentences(clean: str, spec: dict, _lang: str) -> bool:
    return len([s for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]) == spec["count"]


def _check_forbid(clean: str, spec: dict, lang: str) -> bool:
    words = re.findall(r"\b\w+\b", clean, re.UNICODE)
    w = spec["word"][lang].lower()
    return len(words) >= spec["min_words"] and re.search(rf"\b{re.escape(w)}\b", clean.lower()) is None


def _check_require(clean: str, spec: dict, lang: str) -> bool:
    low = clean.lower()
    return all(w in low for w in spec["words"][lang])


def _check_max_words(clean: str, spec: dict, _lang: str) -> bool:
    words = re.findall(r"\b\w+\b", clean, re.UNICODE)
    return spec["min"] <= len(words) <= spec["max"]


def _check_all_caps(clean: str, spec: dict, _lang: str) -> bool:
    words = re.findall(r"\b\w+\b", clean, re.UNICODE)
    letters = [c for c in clean if c.isalpha()]
    return len(words) >= spec["min_words"] and bool(letters) and all(c.isupper() for c in letters)


def _check_numbered(clean: str, spec: dict, _lang: str) -> bool:
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    n = spec["count"]
    return len(lines) == n and all(lines[i].startswith(f"{i + 1}. ") for i in range(n))


def _check_end_line(clean: str, spec: dict, lang: str) -> bool:
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return bool(lines) and lines[-1].strip("` ") == spec["line"][lang]


def _check_headings(clean: str, spec: dict, lang: str) -> bool:
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    h1, h2 = spec["headings"][lang]
    return [ln for ln in lines if ln.startswith("## ")] == [h1, h2] and len(lines) >= 4


_CHECKERS = {
    "bullets": _check_bullets,
    "json_keys": _check_json_keys,
    "sentences": _check_sentences,
    "forbid": _check_forbid,
    "require": _check_require,
    "max_words": _check_max_words,
    "all_caps": _check_all_caps,
    "numbered": _check_numbered,
    "end_line": _check_end_line,
    "headings": _check_headings,
}


def check_ifeval(text: str, spec: dict, lang: str) -> tuple[bool, bool]:
    clean = strip_think(text)
    fn = _CHECKERS.get(spec["kind"])
    ok = fn(clean, spec, lang) if fn is not None else False
    pure = True if spec["kind"] == "json_keys" else lang_pure(clean, lang)
    return ok, pure


def paired_bootstrap_delta(
    a_pass: list[bool], b_pass: list[bool], draws: int = 4000, seed: int = 42
) -> tuple[float, float, float]:
    deltas = [(1 if b else 0) - (1 if a else 0) for a, b in zip(a_pass, b_pass, strict=True)]
    n = len(deltas)
    mean = sum(deltas) / n
    rng = random.Random(seed)
    boots = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(draws))
    return mean, boots[int(0.025 * draws)], boots[int(0.975 * draws)]
