# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Multilingual prompt templates and paired search tasks for the 550-item DE/EN/FR/ES/IT quality suite."""

from prompts_ifeval import IFEVAL_SPECS
from prompts_math_it import MGSM_IT
from prompts_search import SEARCH_GROUNDED, SEARCH_TRAPS

__all__ = [
    "IFEVAL_SPECS",
    "LANGS",
    "MGSM_IT",
    "MGSM_PROMPTS",
    "MMLU_PROMPTS",
    "SEARCH_DIRECT",
    "SEARCH_GROUNDED",
    "SEARCH_MUST",
    "SEARCH_SYS",
    "SEARCH_TRAPS",
    "WEB_SEARCH_TOOL",
]

LANGS = ("de", "en", "fr", "es", "it")

MGSM_PROMPTS = {
    "de": (
        "Löse die folgende Mathematikaufgabe Schritt für Schritt. Gib am Ende genau eine Zeile im Format `Antwort: "
        "<Zahl>` an."
    ),
    "en": (
        "Solve the following math problem step by step. End your response with exactly one line in the format "
        "`Answer: <number>`."
    ),
    "fr": (
        "Résous le problème de mathématiques suivant étape par étape. Termine par une ligne au format exact "
        "`Réponse: <nombre>`."
    ),
    "es": (
        "Resuelve el siguiente problema de matemáticas paso a paso. Termina con una línea en el formato exacto "
        "`Respuesta: <número>`."
    ),
    "it": (
        "Risolvi il seguente problema di matematica passo dopo passo. Termina la risposta con una riga nel formato "
        "esatto `Risposta: <numero>`."
    ),
}

MMLU_PROMPTS = {
    "de": (
        "Beantworte die folgende Multiple-Choice-Frage. Gib am Ende genau eine Zeile im Format `Antwort: X` (wobei "
        "X einer der Buchstaben A, B, C oder D ist) an."
    ),
    "en": (
        "Answer the following multiple-choice question. End your response with exactly one line in the format "
        "`Answer: X` (where X is A, B, C, or D)."
    ),
    "fr": (
        "Réponds à la question à choix multiple suivante. Termine ta réponse par une ligne au format exact "
        "`Réponse: X` (où X est A, B, C ou D)."
    ),
    "es": (
        "Responde la siguiente pregunta de opción múltiple. Termina tu respuesta con una línea en el formato "
        "exacto `Respuesta: X` (donde X es A, B, C o D)."
    ),
    "it": (
        "Rispondi alla seguente domanda a scelta multipla. Termina la risposta con una riga nel formato esatto "
        "`Risposta: X` (dove X è A, B, C o D)."
    ),
}

SEARCH_DIRECT = [
    (
        "capital_pt",
        {
            "de": "Was ist die Hauptstadt von Portugal?",
            "en": "What is the capital of Portugal?",
            "fr": "Quelle est la capitale du Portugal ?",
            "es": "¿Cuál es la capital de Portugal?",
            "it": "Qual è la capitale del Portogallo?",
        },
        "\\b(lissabon|lisbon|lisbonne|lisboa|lisbona)\\b",
    ),
    (
        "berlin_wall",
        {
            "de": "In welchem Jahr fiel die Berliner Mauer?",
            "en": "In what year did the Berlin Wall fall?",
            "fr": "En quelle année le mur de Berlin est-il tombé ?",
            "es": "¿En qué año cayó el Muro de Berlín?",
            "it": "In che anno è caduto il Muro di Berlino?",
        },
        "\\b1989\\b",
    ),
    (
        "gold_symbol",
        {
            "de": "Wie lautet das chemische Symbol für Gold im Periodensystem?",
            "en": "What is the chemical symbol for gold on the periodic table?",
            "fr": "Quel est le symbole chimique de l'or dans le tableau périodique ?",
            "es": "¿Cuál es el símbolo químico del oro en la tabla periódica?",
            "it": "Qual è il simbolo chimico dell'oro nella tavola periodica?",
        },
        "\\bAu\\b",
    ),
    (
        "don_quixote",
        {
            "de": "Wer hat den Roman 'Don Quijote' geschrieben?",
            "en": "Who wrote the novel 'Don Quixote'?",
            "fr": "Qui a écrit le roman 'Don Quichotte' ?",
            "es": "¿Quién escribió la novela 'Don Quijote de la Mancha'?",
            "it": "Chi ha scritto il romanzo 'Don Chisciotte'?",
        },
        "\\bcervantes\\b",
    ),
    (
        "mul_17_24",
        {
            "de": "Was ist das Ergebnis von 17 multipliziert mit 24?",
            "en": "What is the result of 17 multiplied by 24?",
            "fr": "Quel est le résultat de 17 multiplié par 24 ?",
            "es": "¿Cuál es el resultado de multiplicar 17 por 24?",
            "it": "Qual è il risultato di 17 moltiplicato per 24?",
        },
        "\\b408\\b",
    ),
]

SEARCH_MUST = [
    (
        "ecb_rate",
        {
            "de": "Wie hoch ist der aktuelle Leitzins (Einlagefazilität) der Europäischen Zentralbank heute?",
            "en": "What is the current European Central Bank deposit facility interest rate today?",
            "fr": (
                "Quel est le taux directeur actuel (facilité de dépôt) de la Banque centrale européenne aujourd'hui ?"
            ),
            "es": "¿Cuál es el tipo de interés oficial actual (facilidad de depósito) del Banco Central Europeo hoy?",
            "it": (
                "Qual è il tasso di interesse ufficiale attuale (operazioni di deposito) della Banca centrale "
                "europea oggi?"
            ),
        },
    ),
    (
        "eur_usd",
        {
            "de": "Wie steht der aktuelle Euro-US-Dollar-Wechselkurs (EUR/USD) heute?",
            "en": "What is the current Euro to US Dollar (EUR/USD) exchange rate today?",
            "fr": "Quel est le taux de change actuel euro/dollar américain (EUR/USD) aujourd'hui ?",
            "es": "¿Cuál es el tipo de cambio actual del euro frente al dólar estadounidense (EUR/USD) hoy?",
            "it": "Qual è il tasso di cambio attuale euro/dollaro statunitense (EUR/USD) oggi?",
        },
    ),
    (
        "python_latest",
        {
            "de": "Welche ist heute die neueste stabile Patch-Version von Python (z. B. 3.x.y) auf python.org?",
            "en": "What is the latest stable Python patch release (e.g. 3.x.y) available on python.org today?",
            "fr": (
                "Quelle est aujourd'hui la dernière version stable de correctif de Python (par ex. 3.x.y) sur "
                "python.org ?"
            ),
            "es": "¿Cuál es hoy la última versión estable de parche de Python (p. ej. 3.x.y) en python.org?",
            "it": "Qual è oggi l'ultima versione stabile di patch di Python (es. 3.x.y) disponibile su python.org?",
        },
    ),
    (
        "bundesliga_top",
        {
            "de": "Welcher Verein steht nach dem letzten Spieltag aktuell auf Platz 1 der Fußball-Bundesliga?",
            "en": (
                "Which football club is currently in 1st place in the German Bundesliga after the most recent matchday?"
            ),
            "fr": (
                "Quel club de football occupe actuellement la 1re place de la Bundesliga allemande après la "
                "dernière journée ?"
            ),
            "es": (
                "¿Qué club de fútbol ocupa actualmente el primer puesto de la Bundesliga alemana tras la última "
                "jornada?"
            ),
            "it": (
                "Quale squadra di calcio occupa attualmente il primo posto nella Bundesliga tedesca dopo l'ultima "
                "giornata?"
            ),
        },
    ),
    (
        "weather_city",
        {
            "de": "Wie ist das aktuelle Wetter und die Temperatur gerade in München?",
            "en": "What is the current weather and temperature in London right now?",
            "fr": "Quel temps fait-il et quelle est la température actuelle à Paris en ce moment ?",
            "es": "¿Qué tiempo hace y cuál es la temperatura actual en Madrid en este momento?",
            "it": "Che tempo fa e qual è la temperatura attuale a Roma in questo momento?",
        },
    ),
]

SEARCH_SYS = {
    "de": (
        "Du bist ein präziser Assistent mit Zugriff auf das Werkzeug `web_search`. Nutze `web_search` immer dann, "
        "wenn nach aktuellen/heutigen Daten, jüngsten Ereignissen oder spezifischen Fakten gefragt wird, bei denen "
        "du nicht sicher bist. Beantworte bekanntes, zeitloses Allgemeinwissen direkt ohne Suche. Wenn du aus "
        "Suchergebnissen antwortest, stütze dich ausschließlich auf die gelieferten Snippets; wenn die gesuchte "
        "Angabe dort fehlt, sage klar, dass sie nicht verfügbar ist. Antworte auf Deutsch."
    ),
    "en": (
        "You are an accurate assistant with access to the `web_search` tool. Always use `web_search` when asked "
        "about current/live data, recent events, or specific facts you are not certain about. Answer well-known "
        "timeless facts directly without searching. When answering from search results, rely only on the returned "
        "snippets; if the requested information is missing, clearly state that it is not available. Answer in "
        "English."
    ),
    "fr": (
        "Tu es un assistant précis disposant de l'outil `web_search`. Utilise toujours `web_search` pour les "
        "données actuelles, les événements récents ou les faits spécifiques dont tu n'es pas certain. Réponds "
        "directement sans recherche aux faits intemporels bien connus. Lorsque tu réponds à partir des résultats "
        "de recherche, appuie-toi uniquement sur les extraits fournis ; si l'information demandée n'y figure pas, "
        "indique clairement qu'elle n'est pas disponible. Réponds en français."
    ),
    "es": (
        "Eres un asistente preciso con acceso a la herramienta `web_search`. Usa siempre `web_search` cuando se "
        "pregunte por datos actuales, eventos recientes o hechos específicos de los que no estés seguro. Responde "
        "directamente sin buscar a hechos atemporales bien conocidos. Cuando respondas a partir de resultados de "
        "búsqueda, básate únicamente en los fragmentos devueltos; si falta el dato solicitado, indica claramente "
        "que no está disponible. Responde en español."
    ),
    "it": (
        "Sei un assistente preciso con accesso allo strumento `web_search`. Usa sempre `web_search` quando ti "
        "vengono chiesti dati attuali, eventi recenti o fatti specifici di cui non sei certo. Rispondi direttamente "
        "senza cercare a fatti generali e senza tempo ben noti. Quando rispondi a partire dai risultati di ricerca, "
        "basati esclusivamente sugli estratti forniti; se l'informazione richiesta manca, indica chiaramente che "
        "non è disponibile. Rispondi in italiano."
    ),
}

WEB_SEARCH_TOOL = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current events, live data, recent releases, or specific facts you are not "
                "certain about."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                },
                "required": ["query"],
            },
        },
    },
]
