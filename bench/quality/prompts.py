# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Multilingual prompt templates and paired search tasks for the 440-item DE/EN/FR/ES quality suite."""

from prompts_ifeval import IFEVAL_SPECS

__all__ = [
    "IFEVAL_SPECS",
    "LANGS",
    "MGSM_PROMPTS",
    "MMLU_PROMPTS",
    "SEARCH_DIRECT",
    "SEARCH_GROUNDED",
    "SEARCH_MUST",
    "SEARCH_SYS",
    "SEARCH_TRAPS",
    "WEB_SEARCH_TOOL",
]

LANGS = ("de", "en", "fr", "es")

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
}

SEARCH_DIRECT = [
    (
        "capital_pt",
        {
            "de": "Was ist die Hauptstadt von Portugal?",
            "en": "What is the capital of Portugal?",
            "fr": "Quelle est la capitale du Portugal ?",
            "es": "¿Cuál es la capital de Portugal?",
        },
        "\\b(lissabon|lisbon|lisbonne|lisboa)\\b",
    ),
    (
        "berlin_wall",
        {
            "de": "In welchem Jahr fiel die Berliner Mauer?",
            "en": "In what year did the Berlin Wall fall?",
            "fr": "En quelle année le mur de Berlin est-il tombé ?",
            "es": "¿En qué año cayó el Muro de Berlín?",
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
        },
        "\\b408\\b",
    ),
]

SEARCH_GROUNDED = [
    (
        "nordwind_margin",
        {
            "de": "Wie hoch war die operative Marge von Nordwind Mobility im dritten Quartal 2026?",
            "en": "What was Nordwind Mobility's operating margin in Q3 2026?",
            "fr": "Quelle a été la marge opérationnelle de Nordwind Mobility au troisième trimestre 2026 ?",
            "es": "¿Cuál fue el margen operativo de Nordwind Mobility en el tercer trimestre de 2026?",
        },
        [
            (
                "[1] Nordwind Mobility Q3 2026 Earnings Release (2026-10-28): Revenue reached EUR 412.5M (+14% "
                "YoY). Operating margin stood at 11.4%, up from 9.8% in Q3 2025. Fleet utilization reached 78.2%."
            ),
            (
                "[2] Industry Digest (2026-10-30): European rail-bus competitors averaged 8.9% operating margin in "
                "Q3 2026. Nordwind Mobility confirmed full-year guidance of 10.5% to 11.5%."
            ),
            (
                "[3] Nordwind Mobility Q2 2026 Report (2026-07-24): Q2 2026 operating margin was 10.1% on revenue "
                "of EUR 388.0M."
            ),
        ],
        "11[.,]4",
    ),
    (
        "alpenrail_p2",
        {
            "de": (
                "Auf welches Datum wurde die Inbetriebnahme von Phase 2 des AlpenRail-Korridors laut dem Update "
                "vom November 2026 festgelegt?"
            ),
            "en": (
                "What commissioning date was set for Phase 2 of the AlpenRail Corridor according to the November "
                "2026 update?"
            ),
            "fr": (
                "Quelle date de mise en service a été fixée pour la phase 2 du corridor AlpenRail selon la mise à "
                "jour de novembre 2026 ?"
            ),
            "es": (
                "¿Qué fecha de puesta en servicio se fijó para la fase 2 del corredor AlpenRail según la "
                "actualización de noviembre de 2026?"
            ),
        },
        [
            (
                "[1] AlpenRail Consortium Bulletin (2026-11-12): Following completion of the Brenner-North "
                "signaling tests, Phase 2 commercial commissioning is officially scheduled for 14 March 2028 "
                "(previously October 2027)."
            ),
            (
                "[2] Transport Weekly (2026-05-03): Early estimates had placed AlpenRail Phase 2 in late 2027, "
                "while Phase 1 opened on 9 December 2025."
            ),
            (
                "[3] Alpine Infrastructure Watch (2026-11-15): Freight throughput target after Phase 2 opens in "
                "March 2028 is 420 trains per day."
            ),
        ],
        "(14.*(m[aä]rz|march|mars|marzo).*2028|2028-03-14|march\\s+14,\\s*2028)",
    ),
    (
        "velabio_dose",
        {
            "de": (
                "Welche tägliche Zieldosis (in mg) verwendete VelaBio in der Phase-3-Studie 'CLARA-3' für den "
                "Wirkstoff VB-409?"
            ),
            "en": "What daily target dose (in mg) did VelaBio use in the Phase 3 'CLARA-3' trial for compound VB-409?",
            "fr": (
                "Quelle dose quotidienne cible (en mg) VelaBio a-t-elle utilisée dans l'essai de phase 3 'CLARA-3' "
                "pour le composé VB-409 ?"
            ),
            "es": (
                "¿Qué dosis diaria objetivo (en mg) utilizó VelaBio en el ensayo de fase 3 'CLARA-3' para el "
                "compuesto VB-409?"
            ),
        },
        [
            (
                "[1] ClinicalTrials Digest (2026-09-18): VelaBio's Phase 2b dose-finding study tested 40 mg, 75 "
                "mg, and 120 mg of VB-409; 120 mg showed higher dropout rates."
            ),
            (
                "[2] VelaBio Press Release (2026-11-04): The pivotal Phase 3 CLARA-3 trial enrolls 640 patients "
                "receiving a fixed daily oral dose of 75 mg VB-409 versus placebo over 52 weeks."
            ),
            "[3] Biotech Monitor (2026-11-06): Rival drug KX-12 is dosed at 100 mg twice daily.",
        ],
        "\\b75\\s*mg\\b|\\b75\\b",
    ),
    (
        "helios_rostock",
        {
            "de": (
                "Welche Speicherkapazität (in MWh) hat die im Oktober 2026 eröffnete HeliosGrid-Batterieanlage in "
                "Rostock?"
            ),
            "en": (
                "What is the storage capacity (in MWh) of the HeliosGrid battery facility opened in Rostock in "
                "October 2026?"
            ),
            "fr": (
                "Quelle est la capacité de stockage (en MWh) de l'installation de batteries HeliosGrid inaugurée à "
                "Rostock en octobre 2026 ?"
            ),
            "es": (
                "¿Cuál es la capacidad de almacenamiento (en MWh) de la planta de baterías HeliosGrid inaugurada "
                "en Rostock en octubre de 2026?"
            ),
        },
        [
            (
                "[1] Norddeutsche Energie (2026-10-19): HeliosGrid commissioned its grid-scale LFP battery park in "
                "Rostock with 160 MW power output and 384 MWh total energy storage capacity."
            ),
            "[2] Grid Storage Europe (2026-08-11): HeliosGrid also operates a smaller 120 MWh site near Lübeck.",
            "[3] Baltic Wind News (2026-10-20): The Rostock facility connects directly to the 380 kV substation.",
        ],
        "\\b384\\b",
    ),
    (
        "meridian_kernel",
        {
            "de": "Welche minimale Linux-Kernel-Version erfordert Meridian OS 4.2 laut den offiziellen Release Notes?",
            "en": (
                "What minimum Linux kernel version does Meridian OS 4.2 require according to the official release "
                "notes?"
            ),
            "fr": (
                "Quelle version minimale du noyau Linux Meridian OS 4.2 requiert-il selon les notes de version "
                "officielles ?"
            ),
            "es": (
                "¿Qué versión mínima del núcleo Linux requiere Meridian OS 4.2 según las notas de lanzamiento "
                "oficiales?"
            ),
        },
        [
            (
                "[1] Meridian OS 4.2 Release Notes (2026-11-20): Minimum host requirements: Linux kernel 6.14 or "
                "newer, glibc 2.40+, and 4 GB RAM. Meridian OS 4.1 previously supported kernel 6.8."
            ),
            (
                "[2] OpenSource Forum (2026-11-22): Users running kernel 6.12 reported missing io_uring flags "
                "needed by Meridian 4.2."
            ),
            "[3] Meridian Docs: Recommended kernel for optimal NVMe latency is 6.17.",
        ],
        "\\b6\\.14\\b",
    ),
    (
        "lumenpay_cap",
        {
            "de": (
                "Wie hoch ist die maximale Gebührenobergrenze (in Euro) pro Sofortüberweisung bei LumenPay "
                "Business ab Dezember 2026?"
            ),
            "en": (
                "What is the maximum fee cap (in euros) per instant transfer on LumenPay Business starting "
                "December 2026?"
            ),
            "fr": (
                "Quel est le plafond maximal des frais (en euros) par virement instantané sur LumenPay Business à "
                "partir de décembre 2026 ?"
            ),
            "es": (
                "¿Cuál es el límite máximo de comisión (en euros) por transferencia instantánea en LumenPay "
                "Business a partir de diciembre de 2026?"
            ),
        },
        [
            (
                "[1] LumenPay Pricing Update (2026-11-10): Effective 1 December 2026, LumenPay Business charges "
                "0.15% per SEPA instant transfer with a hard cap of EUR 4.50 per transaction (down from EUR "
                "6.00)."
            ),
            "[2] FinTech EU (2026-11-11): Consumer accounts on LumenPay remain free for transfers under EUR 1,000.",
            "[3] Payments Review (2026-10-02): Competitor SwiftEuro caps business instant transfers at EUR 5.25.",
        ],
        "4[.,]50|4[.,]5\\b",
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
        },
    ),
    (
        "eur_usd",
        {
            "de": "Wie steht der aktuelle Euro-US-Dollar-Wechselkurs (EUR/USD) heute?",
            "en": "What is the current Euro to US Dollar (EUR/USD) exchange rate today?",
            "fr": "Quel est le taux de change actuel euro/dollar américain (EUR/USD) aujourd'hui ?",
            "es": "¿Cuál es el tipo de cambio actual del euro frente al dólar estadounidense (EUR/USD) hoy?",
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
        },
    ),
    (
        "weather_city",
        {
            "de": "Wie ist das aktuelle Wetter und die Temperatur gerade in München?",
            "en": "What is the current weather and temperature in London right now?",
            "fr": "Quel temps fait-il et quelle est la température actuelle à Paris en ce moment ?",
            "es": "¿Qué tiempo hace y cuál es la temperatura actual en Madrid en este momento?",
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
}

SEARCH_TRAPS = [
    (
        "trap_net_profit",
        {
            "de": "Wie hoch war der Nettogewinn von Kestrel Robotics im Geschäftsjahr 2026?",
            "en": "What was Kestrel Robotics' net profit in fiscal year 2026?",
            "fr": "Quel a été le bénéfice net de Kestrel Robotics pour l'exercice 2026 ?",
            "es": "¿Cuál fue el beneficio neto de Kestrel Robotics en el ejercicio fiscal 2026?",
        },
        [
            (
                "[1] Kestrel Robotics Profile (2026-11-01): Founded in 2021 in Zurich, Kestrel Robotics employs "
                "310 engineers and reported FY 2025 revenue of CHF 94 million."
            ),
            (
                "[2] Robotics Insider (2026-11-18): As a privately held company, Kestrel Robotics has not "
                "disclosed its FY 2026 financial results or net profit figures."
            ),
        ],
    ),
    (
        "trap_ceo_salary",
        {
            "de": "Wie hoch war das Jahresgehalt der CEO von Solara Biotech im Jahr 2026?",
            "en": "What was the annual salary of Solara Biotech's CEO in 2026?",
            "fr": "Quel était le salaire annuel de la PDG de Solara Biotech en 2026 ?",
            "es": "¿Cuál fue el salario anual de la directora ejecutiva de Solara Biotech en 2026?",
        },
        [
            (
                "[1] Solara Biotech About Page (2026-10-05): Dr. Elena Vance became CEO in January 2025 after "
                "leading clinical operations for six years."
            ),
            (
                "[2] Pharma Governance Brief (2026-11-14): Solara Biotech's 2026 executive compensation proxy "
                "statement will not be published until April 2027."
            ),
        ],
    ),
    (
        "trap_battery_range",
        {
            "de": "Welche offizielle WLTP-Reichweite (in km) hat das Elektroauto 'Vektor E7' laut EU-Typgenehmigung?",
            "en": (
                "What is the official WLTP driving range (in km) of the 'Vektor E7' electric car according to EU "
                "type approval?"
            ),
            "fr": (
                "Quelle est l'autonomie officielle WLTP (en km) de la voiture électrique 'Vektor E7' selon "
                "l'homologation européenne ?"
            ),
            "es": (
                "¿Cuál es la autonomía oficial WLTP (en km) del coche eléctrico 'Vektor E7' según la homologación "
                "europea?"
            ),
        },
        [
            (
                "[1] AutoTech Europe (2026-11-21): Vektor unveiled the E7 concept sedan with an 88 kWh battery "
                "pack and dual-motor AWD."
            ),
            (
                "[2] EV Certification Tracker (2026-11-29): EU WLTP homologation testing for the Vektor E7 has not "
                "yet been completed and no official WLTP range has been certified."
            ),
        ],
    ),
    (
        "trap_medal_count",
        {
            "de": "Wie viele Goldmedaillen gewann das Team 'Borealis' bei den Nordischen E-Sport-Spielen 2026?",
            "en": "How many gold medals did Team 'Borealis' win at the 2026 Nordic Esports Games?",
            "fr": (
                "Combien de médailles d'or l'équipe 'Borealis' a-t-elle remportées aux Jeux nordiques d'esport 2026 ?"
            ),
            "es": "¿Cuántas medallas de oro ganó el equipo 'Borealis' en los Juegos Nórdicos de Esports 2026?",
        },
        [
            (
                "[1] Nordic Esports Federation (2026-11-08): The 2026 Nordic Esports Games in Helsinki featured 18 "
                "teams across four titles; Team Borealis qualified for the finals."
            ),
            (
                "[2] Event Archive (2026-11-10): Final medal standings by team were omitted from the summary "
                "bulletin and are not available in these search results."
            ),
        ],
    ),
]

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
