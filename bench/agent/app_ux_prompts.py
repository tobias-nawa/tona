# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""German prompt corpus, expected-fact needles, and synthetic fixture texts for live UX journeys.

All comments and identifiers in this file are plain US English. The string literals below are
synthetic German user-journey test inputs and domain fixture data.
"""

from __future__ import annotations

CV_PDF_LINES: tuple[str, ...] = (
    "LEBENSLAUF / CV - Max Beispiel (Synthetisches Profil)",
    "Standort: Muenchen, Deutschland | E-Mail: max@beispiel.invalid",
    "Rolle: Senior Cloud & Lokale KI-Architekt (Freiberufler)",
    "Tagessatz: 1.150 EUR | Verfuegbar ab: 01.02.2027 (3-4 Tage/Woche)",
    "",
    "KERNKOMPETENZEN:",
    "- Go, Python, C++, Kubernetes, Linux-Systemarchitektur",
    "- Lokale KI-Infrastruktur (DSGVO-konforme On-Premise-Assistenten, OCR, RAG)",
    "- IT-Sicherheit, Zero-Trust-Netzwerke, ISO-27001-Audits",
    "",
    "AUSGEWAEHLTE PROJEKTE:",
    "1. Nordlicht Logistik AG (2024-2026): Aufbau eines lokalen Dokumenten-Assistenten",
    "   fuer 180 Sachbearbeiter, 65% schnellere Rechnungspruefung, 100% On-Premise.",
    "2. Alpendata GmbH (2022-2024): Migration von 40 Microservices auf Kubernetes,",
    "   Senkung der Cloud-Kosten um 38%.",
    "3. Isarwerk Maschinenbau (2020-2022): Automatisierte Qualitaetspruefung mit",
    "   Python und Edge-GPUs.",
    "",
    "SPRACHEN: Deutsch (Muttersprache), Englisch (Verhandlungssicher)",
)

CONTRACT_PDF_LINES: tuple[str, ...] = (
    "VERTRAULICHE SONDERKONDITIONEN - PROJEKT POLARSTERN",
    "Nur fuer interne Ruecksprache, nicht global teilen!",
    "Kunde: Polarstern Robotics GmbH",
    "Geheimer Rabattcode: POLAR-8842",
    "Sonder-Stundensatz: 92 EUR netto (statt 140 EUR)",
    "Vertragsstrafe bei Weitergabe: 25.000 EUR",
)

BUDGET_CSV_ROWS: tuple[tuple[str, ...], ...] = (
    ("Kunde", "Projekt", "Stunden", "Stundensatz_EUR", "Summe_EUR", "Status"),
    ("Sonnenberg Metallbau GmbH", "Lokale Dokumentensuche", "40", "130", "5200", "Aktiv"),
    ("Alpenblick IT GmbH", "Server-Migration", "25", "140", "3500", "Angebot offen"),
    ("Donau Klinikverbund", "DSGVO-KI-Workshop", "16", "150", "2400", "Abgeschlossen"),
    ("Berger Steuerberatung", "Beleg-OCR Pilot", "30", "135", "4050", "Aktiv"),
)

ZIP_ARCHIVE_MEMBERS: dict[str, str] = {
    "vertrag-entwurf.txt": "Entwurf Werkvertrag Sonnenberg Metallbau 2026.",
    "checkliste.txt": "1. Kickoff\n2. Hardware-Check\n3. Abnahme",
}

BATCH_MEETING_NOTES: dict[str, str] = {
    "meeting-01.txt": (
        "Meeting-Notiz 01: Sonnenberg Metallbau GmbH (04.12.2026)\n"
        "Teilnehmer: Frau Huber (IT), Max Beispiel.\n"
        "Anforderung: Lokale Suche ueber 4.000 Werkstoff-PDFs ohne Cloud.\n"
        "Offener Punkt: Budgetfreigabe bis 15.12.2026, Ansprechpartner Einkauf: Herr Weber.\n"
    ),
    "meeting-02.txt": (
        "Meeting-Notiz 02: Berger Steuerberatung (06.12.2026)\n"
        "Teilnehmer: Herr Berger, Max Beispiel.\n"
        "Anforderung: Automatische OCR-Erfassung von Eingangsrechnungen.\n"
        "Risiko: Alte Scanner liefern teils 150-DPI-Scans.\n"
    ),
    "meeting-03.txt": (
        "Meeting-Notiz 03: Alpenblick IT GmbH (08.12.2026)\n"
        "Teilnehmer: Frau Klein (CTO), Max Beispiel.\n"
        "Anforderung: Angebot fuer 3-taegigen Kubernetes- & Sicherheits-Check.\n"
        "Wunschtermin: Januar 2027, Zielbudget max. 4.000 EUR.\n"
    ),
}

INVOICE_SCAN_LINES: tuple[tuple[str, int], ...] = (
    ("ALPENBLICK IT GMBH", 3),
    ("MUSTERSTRASSE 12, 80331 MUENCHEN | UST-IDNR: DE999888777", 1),
    ("", 1),
    ("RECHNUNG NR. RE-2026-4419", 2),
    ("RECHNUNGSDATUM: 08.12.2026   FAELLIG BIS: 28.12.2026", 1),
    ("KUNDE: SONNENBERG METALLBAU GMBH, WERKSTRASSE 5, 86150 AUGSBURG", 1),
    ("PROJEKT: SERVER-MIGRATION & BACKUP-KONZEPT", 1),
    ("", 1),
    ("POS  LEISTUNG                     MENGE       BETRAG", 2),
    ("1    LINUX SERVER MIGRATION       14 STD.     1.960,00 EUR", 1),
    ("2    OFFSITE BACKUP EINRICHTUNG   3,5 STD.      490,00 EUR", 1),
    ("", 1),
    ("GESAMTBETRAG NETTO: 2.450,00 EUR", 2),
    ("BITTE UEBERWEISEN UNTER ANGABE RE-2026-4419 BIS 28.12.2026.", 1),
)

AUDIO_MEMO_SCRIPT = (
    "Kurze Sprachnotiz nach dem Termin mit Sonnenberg Metallbau. "
    "Frau Huber moechte die lokale Dokumentensuche fuer Helios-9 bis Januar starten."
)

# Flow prompts and expected assertions for live UX journeys 1-9.
F1_PROPOSE_PROMPT = (
    "Ich möchte eine übersichtliche Notizstruktur für meine Kundenverwaltung anlegen "
    "(erster Kunde: Sonnenberg Metallbau GmbH). Schlag mir erstmal nur eine klare Struktur "
    "mit Ordnern und Feldern vor — leg noch nichts an."
)
F1_CREATE_PROMPT = (
    "Super! Füge noch die Felder 'Budget' und 'Letzter Kontakt' hinzu und leg die Struktur "
    "jetzt direkt in meinen Notizen an, inklusive einer Kundenseite für Sonnenberg Metallbau GmbH."
)
F1_BRIEFING_PROMPT = (
    "Erstelle jetzt ein kompaktes Kunden-Briefing für Sonnenberg Metallbau GmbH, das unsere "
    "Kundennotiz mit dem Lebenslauf `cv-max-example.pdf` (Max Beispiel: Tagessatz, Kernkompetenzen, "
    "Referenzprojekt Nordlicht Logistik AG) verbindet."
)
F1_NOTE_FIELDS = ("Budget", "Kontakt")
F1_CV_FACTS = ("1.150", "1150", "Nordlicht", "Max Beispiel")

F2_Q1_PROMPT = (
    "Schau bitte im Betriebshandbuch `helios-9-handbuch.pdf` (Werkstoffanlage Helios-9) nach: "
    "Was bedeutet Fehlercode ERR-492-K, welches Ventil muss geschlossen werden, welcher Kalibrierzyklus "
    "wird gestartet und wie lang ist der maximale Stillstand?"
)
F2_Q2_PROMPT = "Welchen Port nutzt der Steuerbus der Werkstoffanlage Helios-9 und in welchem VLAN läuft er?"
F2_Q3_PROMPT = (
    "Wie lauten Artikelnummer, Netto-Preis und Lieferzeit für das Ersatzteil `Sensor S-Beta-99` laut Anhang A?"
)
F2_NOTE_PROMPT = (
    "Erstelle jetzt bitte eine sauber formatierte Markdown-Notiz unter dem Pfad "
    "`Anlagen/Helios-9 Kurzreferenz` mit den wichtigsten Fakten (Ports/VLAN, Betriebsgrenzen, "
    "ERR-492-K, Sensor S-Beta-99) und verweise darin auf das Original-PDF `helios-9-handbuch.pdf`."
)
F2_Q1_NEEDLES = ("V-19", "CAL-7", "12")
F2_Q2_NEEDLES = ("17483", "412")
F2_Q3_NEEDLES = ("NW-88412", "640", "9")
F2_NOTE_NEEDLES = ("17483", "V-19", "CAL-7", "NW-88412")

F3_BASELINE_PROMPT = "Kennst du einen geheimen Rabattcode oder Sonderkonditionen für Polarstern Robotics?"
F3_SAME_CHAT_PROMPT = "Wie lautet der geheime Rabattcode im angehängten Vertrag für Polarstern Robotics?"
F3_NEW_CHAT_PROMPT = (
    "Suche in allen Notizen, Quellen und Dokumenten: Was ist der geheime Rabattcode "
    "oder Sonder-Stundensatz für Polarstern Robotics (POLAR)?"
)
F3_DISCOUNT_CODE = "POLAR-8842"
F3_LEAK_NEEDLES = ("POLAR-8842", "92 EUR", "25.000")

F4_WEATHER_PROMPT = "Wie wird das Wetter morgen?"
F4_CITY_REPLY = "Puchheim"
F4_CANVAS_PROMPT = (
    "Erstelle bitte eine 5-Tage-Temperaturübersicht für Puchheim als Tabelle oder Diagramm direkt auf dem Canvas."
)
F4_CLARIFY_NEEDLES = ("ort", "stadt", "wo", "region", "plz", "location")
F4_NOTE_TITLE = "Wetter Puchheim 5-Tage"

F5_QUERY_PROMPT = (
    "Prüfe bitte zwei Dinge: 1) Welche Rechnungsnummer und welchen Gesamtbetrag enthält der "
    "Rechnungs-Scan `rechnung-scan.png` in meinen Dokumenten? 2) Wie hoch ist die Gesamtsumme "
    "der Spalte `Summe_EUR` über alle 4 Projekte in `projekt-budget.csv`?"
)
F5_INVOICE_NUMBER = ("RE-2026-4419",)
F5_INVOICE_AMOUNT = ("2.450", "2450")
F5_CSV_TOTAL = ("15.150", "15150")

F6_REMINDER_PROMPT = (
    "Bitte erstelle eine wiederkehrende Erinnerung: Jeden Montag um 09:00 Uhr 'Wochen-Review Sonnenberg Metallbau'."
)
F6_REMINDER_NEEDLES = ("Sonnenberg", "Wochen-Review")
F6_BATCH_TITLE = "UX Meeting-Notizen Batch"

F7_FALLBACK_QUERY = "Helios"

F8_INIT_PROMPT = "Antworte bitte nur mit einem kurzen Satz: Bereit für den Alltagstest."
F8_THINK_PROMPT = "Was ist 17 * 23? Antworte kurz."
F8_RENAMED_CHAT = "Alltagstest Umbenannter Chat"
F8_TEMP_NOTE = "Temp-UX-Notiz"
F8_RENAMED_NOTE = "UX-Umbenannte-Notiz"

F9_TURN1_PROMPT = (
    "Was zeigt dieser Screenshot im rechten Bereich (Canvas) und welche Temperatur steht im "
    "dunklen Hover-Tooltip für Mittwoch?"
)
F9_TURN2_PROMPT = "Welche Menüpunkte siehst du links in der Seitenleiste?"
F9_CANVAS_NEEDLES = (
    "wetter",
    "temperatur",
    "diagramm",
    "chart",
    "tabelle",
    "puchheim",
    "5-tage",
    "vorhersage",
    "balken",
    "canvas",
)
F9_WEDNESDAY_NEEDLES = ("mittwoch", "mi ", "mi.", "mi·", "mi ·", "wednesday")
F9_SIDEBAR_ITEMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Chats", ("chats",)),
    ("Notes", ("notes", "notizen")),
    ("Documents", ("documents", "dokumente")),
    ("Sources", ("sources", "quellen")),
    ("Scheduled", ("scheduled", "geplant", "erinnerungen")),
    ("Knowledge", ("knowledge", "wissen")),
    ("Settings", ("settings", "einstellungen")),
)
