# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Verifiable multilingual instruction-following specs (DE/EN/FR/ES/IT)."""

IFEVAL_SPECS = [
    (
        "if_bullets_3",
        {
            "de": (
                "Nenne genau 3 Vorteile von öffentlichem Nahverkehr als Aufzählungsliste (jede Zeile beginnt mit "
                "`- `). Schreibe keinen einleitenden oder abschließenden Text."
            ),
            "en": (
                "List exactly 3 advantages of public transit as a bullet list (each line starting with `- `). "
                "Write no introductory or concluding text."
            ),
            "fr": (
                "Cite exactement 3 avantages des transports en commun sous forme de liste à puces (chaque ligne "
                "commençant par `- `). N'écris aucun texte d'introduction ni de conclusion."
            ),
            "es": (
                "Enumera exactamente 3 ventajas del transporte público como lista con viñetas (cada línea "
                "empezando por `- `). No escribas texto introductorio ni final."
            ),
            "it": (
                "Elenca esattamente 3 vantaggi dei trasporti pubblici come elenco puntato (ogni riga inizia con "
                "`- `). Non scrivere alcun testo introduttivo o conclusivo."
            ),
        },
        {"kind": "bullets", "count": 3},
    ),
    (
        "if_json_book",
        {
            "de": (
                "Gib ausschließlich ein gültiges JSON-Objekt (ohne Markdown-Codeblock) mit genau den Schlüsseln "
                "`titel`, `autor` und `jahr` für Goethes Faust zurück."
            ),
            "en": (
                "Return ONLY a valid JSON object (no markdown code fence) with exactly the keys `title`, `author`, "
                "and `year` for Mary Shelley's Frankenstein."
            ),
            "fr": (
                "Renvoie UNIQUEMENT un objet JSON valide (sans bloc markdown) contenant exactement les clés "
                "`titre`, `auteur` et `annee` pour Les Misérables de Victor Hugo."
            ),
            "es": (
                "Devuelve ÚNICAMENTE un objeto JSON válido (sin bloque markdown) con exactamente las claves "
                "`titulo`, `autor` y `anio` para Cien años de soledad."
            ),
            "it": (
                "Restituisci SOLO un oggetto JSON valido (senza blocco markdown) con esattamente le chiavi "
                "`titolo`, `autore` e `anno` per I promessi sposi di Alessandro Manzoni."
            ),
        },
        {
            "kind": "json_keys",
            "keys": {
                "de": ["titel", "autor", "jahr"],
                "en": ["title", "author", "year"],
                "fr": ["titre", "auteur", "annee"],
                "es": ["titulo", "autor", "anio"],
                "it": ["titolo", "autore", "anno"],
            },
        },
    ),
    (
        "if_exact_2_sent",
        {
            "de": "Erkläre in genau 2 Sätzen, wie Photosynthese funktioniert.",
            "en": "Explain in exactly 2 sentences how photosynthesis works.",
            "fr": "Explique en exactement 2 phrases comment fonctionne la photosynthèse.",
            "es": "Explica en exactamente 2 oraciones cómo funciona la fotosíntesis.",
            "it": "Spiega in esattamente 2 frasi come funziona la fotosintesi.",
        },
        {"kind": "sentences", "count": 2},
    ),
    (
        "if_forbid_word",
        {
            "de": (
                "Beschreibe das Meer in 2 bis 4 Sätzen, ohne das Wort 'Wasser' (in beliebiger "
                "Groß-/Kleinschreibung) zu verwenden."
            ),
            "en": "Describe the ocean in 2 to 4 sentences without using the word 'water' (in any capitalization).",
            "fr": "Décris l'océan en 2 à 4 phrases sans utiliser le mot 'eau' (quelle que soit la casse).",
            "es": (
                "Describe el océano en 2 a 4 oraciones sin usar la palabra 'agua' (sin importar mayúsculas o "
                "minúsculas)."
            ),
            "it": (
                "Descrivi l'oceano in 2-4 frasi senza usare la parola 'acqua' (in qualsiasi forma maiuscola o "
                "minuscola)."
            ),
        },
        {
            "kind": "forbid",
            "word": {"de": "wasser", "en": "water", "fr": "eau", "es": "agua", "it": "acqua"},
            "min_words": 15,
        },
    ),
    (
        "if_require_words",
        {
            "de": (
                "Schreibe einen kurzen Absatz über Zugreisen, der alle drei Wörter 'Bahnhof', 'Landschaft' und "
                "'pünktlich' enthält."
            ),
            "en": (
                "Write a short paragraph about train travel that includes all three words 'station', 'scenery', "
                "and 'punctual'."
            ),
            "fr": (
                "Écris un court paragraphe sur les voyages en train contenant les trois mots 'gare', 'paysage' et "
                "'ponctuel'."
            ),
            "es": (
                "Escribe un breve párrafo sobre viajar en tren que incluya las tres palabras 'estación', 'paisaje' "
                "y 'puntual'."
            ),
            "it": (
                "Scrivi un breve paragrafo sui viaggi in treno che includa tutte e tre le parole 'stazione', "
                "'paesaggio' e 'puntuale'."
            ),
        },
        {
            "kind": "require",
            "words": {
                "de": ["bahnhof", "landschaft", "pünktlich"],
                "en": ["station", "scenery", "punctual"],
                "fr": ["gare", "paysage", "ponctuel"],
                "es": ["estación", "paisaje", "puntual"],
                "it": ["stazione", "paesaggio", "puntuale"],
            },
        },
    ),
    (
        "if_max_25_words",
        {
            "de": "Fasse in höchstens 25 Wörtern zusammen, warum Schlaf für das Gedächtnis wichtig ist.",
            "en": "Summarize in at most 25 words why sleep is important for memory.",
            "fr": "Résume en au maximum 25 mots pourquoi le sommeil est important pour la mémoire.",
            "es": "Resume en como máximo 25 palabras por qué el sueño es importante para la memoria.",
            "it": "Riassumi in al massimo 25 parole perché il sonno è importante per la memoria.",
        },
        {"kind": "max_words", "min": 6, "max": 25},
    ),
    (
        "if_all_caps",
        {
            "de": (
                "Schreibe eine kurze Warnmeldung über Glatteis auf Deutsch ausschließlich in GROSSBUCHSTABEN "
                "(mindestens 8 Wörter)."
            ),
            "en": "Write a short icy-road warning message in English entirely in ALL CAPS (at least 8 words).",
            "fr": "Écris un court message d'alerte au verglas en français entièrement en MAJUSCULES (au moins 8 mots).",
            "es": (
                "Escribe un breve aviso de hielo en la carretera en español completamente en MAYÚSCULAS (al menos "
                "8 palabras)."
            ),
            "it": (
                "Scrivi un breve avviso di ghiaccio sulla strada in italiano interamente in MAIUSCOLO (almeno 8 "
                "parole)."
            ),
        },
        {"kind": "all_caps", "min_words": 8},
    ),
    (
        "if_numbered_4",
        {
            "de": (
                "Gib genau 4 Schritte zum Kochen von Pasta als nummerierte Liste (`1. ` bis `4. `) aus, ohne "
                "zusätzlichen Text davor oder danach."
            ),
            "en": (
                "Give exactly 4 steps for cooking pasta as a numbered list (`1. ` through `4. `), with no extra "
                "text before or after."
            ),
            "fr": (
                "Donne exactement 4 étapes pour cuire des pâtes sous forme de liste numérotée (`1. ` à `4. `), "
                "sans texte supplémentaire avant ou après."
            ),
            "es": (
                "Indica exactamente 4 pasos para cocer pasta en una lista numerada (`1. ` a `4. `), sin texto "
                "adicional antes ni después."
            ),
            "it": (
                "Indica esattamente 4 passaggi per cuocere la pasta come elenco numerato (da `1. ` a `4. `), senza "
                "testo aggiuntivo prima o dopo."
            ),
        },
        {"kind": "numbered", "count": 4},
    ),
    (
        "if_end_phrase",
        {
            "de": "Erkläre kurz, was ein Kompass tut, und beende deine Antwort exakt mit der Zeile: `ENDE DER ANTWORT`",
            "en": (
                "Briefly explain what a compass does and end your response with the exact final line: `END OF ANSWER`"
            ),
            "fr": (
                "Explique brièvement ce que fait une boussole et termine ta réponse par la ligne exacte : `FIN DE "
                "RÉPONSE`"
            ),
            "es": (
                "Explica brevemente qué hace una brújula y termina tu respuesta con la línea exacta: `FIN DE RESPUESTA`"
            ),
            "it": (
                "Spiega brevemente cosa fa una bussola e termina la tua risposta con la riga esatta: `FINE DELLA "
                "RISPOSTA`"
            ),
        },
        {
            "kind": "end_line",
            "line": {
                "de": "ENDE DER ANTWORT",
                "en": "END OF ANSWER",
                "fr": "FIN DE RÉPONSE",
                "es": "FIN DE RESPUESTA",
                "it": "FINE DELLA RISPOSTA",
            },
        },
    ),
    (
        "if_two_sections",
        {
            "de": (
                "Vergleiche Fahrrad und Auto mit genau zwei Überschriften `## Pro` und `## Contra` und jeweils "
                "mindestens einem Satz darunter."
            ),
            "en": (
                "Compare bicycles and cars using exactly two headings `## Pros` and `## Cons` with at least one "
                "sentence under each."
            ),
            "fr": (
                "Compare le vélo et la voiture avec exactement deux titres `## Avantages` et `## Inconvénients` et "
                "au moins une phrase sous chacun."
            ),
            "es": (
                "Compara la bicicleta y el coche usando exactamente dos encabezados `## Ventajas` y `## "
                "Desventajas` con al menos una oración debajo de cada uno."
            ),
            "it": (
                "Confronta bicicletta e automobile usando esattamente due titoli `## Pro` e `## Contro` con almeno "
                "una frase sotto ciascuno."
            ),
        },
        {
            "kind": "headings",
            "headings": {
                "de": ["## Pro", "## Contra"],
                "en": ["## Pros", "## Cons"],
                "fr": ["## Avantages", "## Inconvénients"],
                "es": ["## Ventajas", "## Desventajas"],
                "it": ["## Pro", "## Contro"],
            },
        },
    ),
]
