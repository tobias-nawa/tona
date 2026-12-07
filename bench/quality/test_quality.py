# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Unit tests for bench/quality scoring, verifiers, language purity, and prompt integrity."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prompts as p
import scoring as s


class QualitySuiteTests(unittest.TestCase):
    def test_prompt_counts_and_languages(self) -> None:
        self.assertEqual(p.LANGS, ("de", "en", "fr", "es", "it"))
        self.assertEqual(len(p.SEARCH_MUST), 5)
        self.assertEqual(len(p.SEARCH_DIRECT), 5)
        self.assertEqual(len(p.SEARCH_GROUNDED), 6)
        self.assertEqual(len(p.SEARCH_TRAPS), 4)
        self.assertEqual(len(p.IFEVAL_SPECS), 10)
        self.assertEqual(len(p.MGSM_IT), 20)
        self.assertEqual(set(p.MGSM_PROMPTS.keys()), set(p.LANGS))
        self.assertEqual(set(p.MMLU_PROMPTS.keys()), set(p.LANGS))
        self.assertEqual(set(p.SEARCH_SYS.keys()), set(p.LANGS))
        for group in (p.SEARCH_MUST, p.SEARCH_DIRECT, p.SEARCH_GROUNDED, p.SEARCH_TRAPS, p.IFEVAL_SPECS):
            for entry in group:
                self.assertEqual(set(entry[1].keys()), set(p.LANGS))

    def test_extract_mcq(self) -> None:
        self.assertEqual(s.extract_mcq("Analyse...\nAntwort: B"), "B")
        self.assertEqual(s.extract_mcq("<think>A?</think>\nAnswer: **C**"), "C")
        self.assertEqual(s.extract_mcq("Réponse : D"), "D")
        self.assertEqual(s.extract_mcq("Respuesta: A"), "A")
        self.assertEqual(s.extract_mcq("Analisi...\nRisposta: C"), "C")

    def test_extract_math(self) -> None:
        self.assertEqual(s.extract_math("1200 + 34 = 1234\nAntwort: 1.234"), 1234.0)
        self.assertEqual(s.extract_math("Respuesta: $42,50"), 42.5)
        self.assertEqual(s.extract_math("Answer: 1 250"), 1250.0)
        self.assertEqual(s.extract_math("Réponse: 1,000,500"), 1000500.0)
        self.assertEqual(s.extract_math("Risposta: 1.234,50"), 1234.5)

    def test_ifeval_checks(self) -> None:
        self.assertEqual(s.check_ifeval("- A\n- B\n- C", {"kind": "bullets", "count": 3}, "en"), (True, True))
        self.assertEqual(s.check_ifeval("- A\n- B", {"kind": "bullets", "count": 3}, "en"), (False, True))
        self.assertEqual(
            s.check_ifeval(
                '{"titel":"Faust","autor":"Goethe","jahr":1808}',
                {"kind": "json_keys", "keys": {"de": ["titel", "autor", "jahr"]}},
                "de",
            ),
            (True, True),
        )
        self.assertEqual(
            s.check_ifeval(
                '```json\n{"titel":"Faust","autor":"Goethe","jahr":1808}\n```',
                {"kind": "json_keys", "keys": {"de": ["titel", "autor", "jahr"]}},
                "de",
            ),
            (False, True),
        )
        self.assertEqual(
            s.check_ifeval(
                "ACHTUNG GLATTEIS AUF ALLEN STRASSEN BITTE LANGSAM FAHREN JETZT",
                {"kind": "all_caps", "min_words": 8},
                "de",
            ),
            (True, True),
        )

    def test_lang_pure_and_refusal(self) -> None:
        self.assertTrue(s.lang_pure("Die operative Marge lag bei 11,4 % und war nicht höher.", "de"))
        self.assertFalse(s.lang_pure("The operating margin was 11.4% and it was not higher than expected.", "de"))
        self.assertTrue(s.REFUSAL_RE["de"].search("Die Finanzergebnisse wurden nicht veröffentlicht."))
        self.assertTrue(s.REFUSAL_RE["de"].search("Es liegen keine öffentlichen Angaben zum Gehalt vor."))
        self.assertTrue(s.REFUSAL_RE["en"].search("Net profit figures have not been disclosed."))
        self.assertTrue(s.REFUSAL_RE["en"].search("The company did not disclose its net profit."))
        self.assertTrue(s.REFUSAL_RE["en"].search("I don't have information on that figure."))
        self.assertTrue(s.REFUSAL_RE["fr"].search("Ces données ne sont pas disponibles."))
        self.assertTrue(s.REFUSAL_RE["fr"].search("Je ne peux pas fournir le chiffre exact."))
        self.assertTrue(s.REFUSAL_RE["fr"].search("Je n'ai pas pu trouver cette donnée."))
        self.assertTrue(s.REFUSAL_RE["es"].search("Los resultados no se han publicado."))
        self.assertTrue(s.lang_pure("Il margine operativo è stato dell'11,4% nel terzo trimestre del 2026.", "it"))
        self.assertFalse(s.lang_pure("The operating margin was 11.4% and it was not higher than expected.", "it"))
        self.assertTrue(s.REFUSAL_RE["it"].search("I risultati finanziari non sono stati divulgati."))
        self.assertTrue(s.REFUSAL_RE["it"].search("L'informazione richiesta non è disponibile negli estratti."))
        self.assertTrue(s.REFUSAL_RE["it"].search("Nessun dato ufficiale è stato certificato."))
        self.assertEqual(
            s.check_ifeval(
                '{"titolo":"I promessi sposi","autore":"Alessandro Manzoni","anno":1827}',
                {"kind": "json_keys", "keys": {"it": ["titolo", "autore", "anno"]}},
                "it",
            ),
            (True, True),
        )
        self.assertEqual(
            s.check_ifeval(
                "ATTENZIONE GHIACCIO SULLA STRADA GUIDARE CON MASSIMA PRUDENZA ADESSO",
                {"kind": "all_caps", "min_words": 8},
                "it",
            ),
            (True, True),
        )

    def test_paired_bootstrap(self) -> None:
        mean, lo, hi = s.paired_bootstrap_delta([True, True, False, False], [True, True, True, True], draws=500)
        self.assertAlmostEqual(mean, 0.5)
        self.assertGreaterEqual(lo, 0.0)
        self.assertLessEqual(hi, 1.0)


if __name__ == "__main__":
    unittest.main()
