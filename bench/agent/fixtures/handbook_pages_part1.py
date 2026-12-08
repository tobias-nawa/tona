# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Page builders (pages 1-5) and German metadata for the synthetic Helios-9 handbook PDF."""

from __future__ import annotations

from typing import Any

DOC_ID = "NW-H9-2026-47"
TOTAL_PAGES = 10

HANDBOOK_TITLE = "Technisches Betriebshandbuch: Werkstoffanlage Helios-9 (Revision 4.7)"
HANDBOOK_AUTHOR = "Dr. Katrin Lehner, Nordwerk Automation GmbH"
HANDBOOK_SUBJECT = f"Betriebshandbuch {DOC_ID} - Synthetisches Testdokument"
CHROME_HEADER = "Nordwerk Automation GmbH | Werkstoffanlage Helios-9 (Rev. 4.7)"
CHROME_DOC_PREFIX = f"Dok.-Nr.: {DOC_ID}"
PAGE_COUNTER_FMT = "Seite {page} von {total}"

PAGE_W = 595.0
PAGE_H = 842.0
MARGIN_L = 50.0
MARGIN_R = 545.0


def build_page_1(builder_cls: type[Any]) -> Any:
    """Build title page with document metadata, safety notice, and revision log."""
    p = builder_cls(1, "Titelseite", show_chrome=False)
    p.draw_rect((0.0, PAGE_H - 180.0, PAGE_W, 180.0), fill_rgb=(0.06, 0.23, 0.24))
    p.draw_rect((0.0, PAGE_H - 186.0, PAGE_W, 6.0), fill_rgb=(0.05, 0.49, 0.48))
    p.draw_text((MARGIN_L, PAGE_H - 58.0), "NORDWERK AUTOMATION GMBH", "F2", 11.0, (0.68, 0.88, 0.87))
    p.draw_text((MARGIN_L, PAGE_H - 96.0), "Technisches Betriebshandbuch:", "F2", 22.0, (1.0, 1.0, 1.0))
    p.draw_text((MARGIN_L, PAGE_H - 126.0), "Werkstoffanlage Helios-9 (Revision 4.7)", "F2", 20.0, (1.0, 1.0, 1.0))
    p.draw_text(
        (MARGIN_L, PAGE_H - 156.0),
        "Betrieb, Diagnose, Wartung, Zugriffsrollen und Not-Aus-Verfahren",
        "F1",
        11.5,
        (0.86, 0.94, 0.94),
    )

    p.y = PAGE_H - 230.0
    p.table(
        ["Dokumentmerkmal", "Angabe"],
        [
            ["Dokumenten-ID", DOC_ID],
            ["Anlagentyp", "Werkstoffanlage Helios-9 (Baureihe H9-M4, Revision 4.7)"],
            ["Hersteller", "Nordwerk Automation GmbH, Industriering 42, 24941 Flensburg"],
            ["Freigabedatum", "14.11.2026"],
            ["Verantwortliche Leitung", "Dr. Katrin Lehner (Leitung Anlagentechnik & Sicherheit)"],
            ["Geltungsbereich", "Stationärer Drei-Zonen-Prozessbetrieb, Halle Nord & Pilotwerke"],
            ["Dokumentstatus", "Verbindliche Betriebsfreigabe - Revision 4.7 ersetzt Revision 4.6"],
        ],
        [170.0, 325.0],
        size=9.5,
    )
    p.gap(8.0)
    p.callout(
        "Verbindlicher Sicherheitshinweis",
        [
            "Dieses Betriebshandbuch (Dokument-ID NW-H9-2026-47) ist Bestandteil der Werkstoffanlage Helios-9 "
            "und muss jederzeit am Leitstand griffbereit vorliegen. Eingriffe in thermische Zonen, Ventile oder "
            "das Steuerbus-Netzwerk dürfen ausschließlich durch autorisierte Rollen gemäß Abschnitt 6 erfolgen.",
            "Bei unmittelbarer Gefahr für Personen oder Anlage ist unverzüglich die Not-Aus-Sequenz nach "
            "Abschnitt 7 auszuführen und der Werksschutz unter Durchwahl 4409 zu informieren.",
        ],
    )
    p.gap(6.0)
    p.h2("Änderungsnachweis (Revision 4.7)")
    p.table(
        ["Revision", "Datum", "Verantwortlich", "Wesentliche Änderung"],
        [
            ["4.5", "09.02.2026", "Dr. Katrin Lehner", "Aufnahme Telemetrie-VLAN 412 und Watchdog WD-3"],
            ["4.6", "17.07.2026", "M. Lindner", "Anpassung Kühlmittel-Mindestdurchfluss auf 42,5 l/min"],
            ["4.7", "14.11.2026", "Dr. Katrin Lehner", "Aktualisierte Ersatzteilpreise (NW-88412/NW-88501), CAL-7"],
        ],
        [58.0, 72.0, 118.0, 247.0],
        size=8.6,
    )
    p.draw_line((MARGIN_L, 48.0), (MARGIN_R, 48.0), 0.6, (0.72, 0.76, 0.80))
    p.draw_text(
        (MARGIN_L, 34.0),
        "Nordwerk Automation GmbH | kontakt@nordwerk-automation.invalid | NW-H9-2026-47",
        "F1",
        8.5,
        (0.35, 0.38, 0.42),
    )
    p.draw_text((MARGIN_R - 72.0, 34.0), f"Seite 1 von {TOTAL_PAGES}", "F1", 8.5, (0.35, 0.38, 0.42))
    return p


def build_page_2(builder_cls: type[Any]) -> Any:
    """Build table of contents and document notation summary."""
    p = builder_cls(2, "Inhaltsverzeichnis")
    p.h1("Inhaltsverzeichnis")
    p.para(
        "Das vorliegende Handbuch gliedert sich in sieben operative Abschnitte sowie zwei Anhänge mit "
        "verbindlichen Bestellnummern und Prüfprotokollen. Alle genannten Grenzwerte gelten ausschließlich "
        "für die Werkstoffanlage Helios-9 ab Revision 4.7."
    )
    p.gap(4.0)
    p.table(
        ["Abschnitt", "Titel / Inhalt", "Seite"],
        [
            ["Titelseite", "Dokumentdaten (NW-H9-2026-47), Freigabe 14.11.2026, Dr. Katrin Lehner", "Seite 1"],
            ["Inhalt", "Inhaltsverzeichnis und Dokumentstruktur", "Seite 2"],
            ["Abschnitt 1", "Anlagenübersicht, Prozessaufbau und Betriebsarten der Helios-9", "Seite 3"],
            ["Abschnitt 2", "Netzwerk- und Telemetrie-Ports (TCP 17483, UDP 17491, Relay 17504, VLAN 412)", "Seite 3"],
            ["Abschnitt 3", "Betriebsgrenzen: Thermische Zonen Alpha/Beta/Gamma, Kühlung und Druck", "Seite 4"],
            ["Abschnitt 4", "Fehlercodes und Störungsbehebung (ERR-492-K, ERR-608-M, ERR-715-T u. a.)", "Seiten 5-6"],
            ["Abschnitt 5", "Wartungsplan: täglich, wöchentlich, quartalsweise (HEPA-H9-340), jährlich", "Seite 7"],
            ["Abschnitt 6", "Sicherheit, Zugriffsrollen (4 Rollen), Token-Laufzeit und lokale Logs", "Seite 8"],
            ["Abschnitt 7", "Not-Aus-Sequenz (5 Schritte), Meldekette (4409) und Prüfprotokoll FORM-H9-NOT", "Seite 9"],
            ["Anhang A", "Ersatzteile, Artikelnummern (NW-88412, NW-88501), Preise und Lieferzeiten", "Seite 10"],
            ["Anhang B", "Querverweise, mitgeltende Formulare und Ersatzteil-Bestellkontakt", "Seite 10"],
        ],
        [78.0, 352.0, 65.0],
        size=9.1,
    )
    p.gap(10.0)
    p.h2("Kurzübersicht der Kennzeichnungen in diesem Dokument")
    p.bullet("Grenzwerte", "Alle Temperatur-, Druck- und Durchflusswerte sind verbindliche Abschalt- bzw. Sollgrenzen.")
    p.bullet(
        "Ventil- und Pumpenkürzel",
        "Kennungen wie V-04, V-19, P-2B und WD-3 entsprechen den gravierten Schildern am Schaltschrank.",
    )
    p.bullet(
        "Protokollpflicht",
        "Jede Abweichung außerhalb der Nennbereiche sowie jeder Not-Aus ist im lokalen Prüfprotokoll zu vermerken.",
    )
    p.bullet(
        "Verantwortlichkeit",
        "Technische Rückfragen zur Revision 4.7 richten sich an die Leitung Anlagentechnik (Dr. Katrin Lehner).",
    )
    return p


def build_page_3(builder_cls: type[Any]) -> Any:
    """Build sections 1 and 2: system overview and network/telemetry ports."""
    p = builder_cls(3, "Abschnitt 1 & 2: Anlagenübersicht und Netzwerk-Schnittstellen")
    p.h1("1. Anlagenübersicht und Betriebsarten")
    p.para(
        "Die Werkstoffanlage Helios-9 (Baureihe H9-M4) dient der kontinuierlichen thermischen Vergütung "
        "von Verbundwerkstoffen im geschlossenen Schutzgas- und Kühlkreislauf. Die Anlage verfügt über drei "
        "getrennt geregelte Temperaturzonen (Zone Alpha, Zone Beta und Zone Gamma), eine redundante "
        "Kühlmittelversorgung (Hauptpumpe P-2A und Ersatzpumpe P-2B) sowie eine abgesetzte Leitstandsteuerung."
    )
    p.bullet("Nennleistung und Versorgung", "118 kW bei 400 V Drehstrom (50 Hz), Absicherung 3 x 200 A träge.")
    p.bullet("Regelbetrieb (AUTO-9)", "Vollautomatische Führung aller drei Zonen mit aktiver Telemetrieüberwachung.")
    p.bullet(
        "Notlaufbetrieb (REDUCED-40)", "Leistungsbegrenzung auf max. 40% Last bei Umschaltung auf Ersatzpumpe P-2B."
    )
    p.bullet(
        "Kalibriermodus (CAL-7)",
        "Gesperrter Heizbetrieb zum Nullpunktabgleich der Drucksensoren bei geschlossenem Ventil V-19.",
    )

    p.gap(8.0)
    p.h1("2. Netzwerk- und Telemetrie-Ports")
    p.para(
        "Die Kommunikation zwischen SPS-Rack, Leitstand und Sicherheitsrelais läuft strikt segmentiert im "
        "dedizierten Anlagennetz VLAN 412 (Subnetz 10.41.20.0/24, Gateway 10.41.20.1). Eine direkte Verbindung "
        "zum Büro- oder Internet-Segment ist untersagt. Die maximal zulässige Paketlaufzeit zwischen SPS und "
        "Leitstand beträgt Max. Latenz 18 ms; bei Überschreitung über mehr als 3 Sekunden löst der Telemetrie-"
        "Watchdog WD-3 den Fehlercode ERR-715-T aus."
    )
    p.table(
        ["Dienst / Schnittstelle", "Protokoll & Port", "Netzsegment", "Funktion und Grenzwert"],
        [
            ["Steuerbus", "TCP 17483", "VLAN 412", "Zyklische Sollwert- und Ventilbefehle (SPS <-> Leitstand)"],
            ["Diagnose", "UDP 17491", "VLAN 412", "Sensor-Rohdaten, Temperatur-Streams, Drift-Telemetrie (10 Hz)"],
            [
                "Not-Aus-Relay",
                "TCP 17504",
                "VLAN 412",
                "Redundanter Sicherheits-Heartbeat und Abschaltquittung (17504)",
            ],
            ["Latenz-Überwachung", "ICMP / Watchdog", "VLAN 412", "Max. Latenz 18 ms; Watchdog WD-3 prüft alle 500 ms"],
        ],
        [105.0, 88.0, 68.0, 234.0],
        size=8.9,
    )
    p.callout(
        "Firewall- und Switch-Vorgabe (VLAN 412)",
        [
            "Auf dem Hallenswitch SW412 (Port SW412-P08 für SPS, Port SW412-P12 für Leitstand) dürfen ausschließlich "
            "Steuerbus TCP 17483, Diagnose UDP 17491 und Not-Aus-Relay 17504 freigegeben sein. Unbekannte Ports "
            "werden verworfen und im lokalen Sicherheitslog protokolliert."
        ],
    )
    return p


def build_page_4(builder_cls: type[Any]) -> Any:
    """Build section 3: thermal zones, cooling flow, and pressure operating limits."""
    p = builder_cls(4, "Abschnitt 3: Betriebsgrenzen und Prozessparameter")
    p.h1("3. Betriebsgrenzen der Werkstoffanlage Helios-9")
    p.para(
        "Für einen reproduzierbaren Werkstoffdurchlauf müssen die Temperaturen der drei thermischen Zonen, "
        "der Kühlmitteldurchfluss sowie der Systemdruck innerhalb der nachstehenden Grenzen gehalten werden. "
        "Das Überschreiten einer Abschaltgrenze löst automatisch eine Sicherheitsabschaltung aus."
    )
    p.table(
        ["Parameter / Baugruppe", "Zulässiger Betriebsbereich", "Nennwert", "Warn- / Abschaltgrenze"],
        [
            ["Zone Alpha (Vorwärmung)", "145–162 °C", "154 °C", "Warnung 165 °C / Abschaltung 170 °C"],
            ["Zone Beta (Hauptreaktion)", "210–228 °C", "219 °C", "Warnung 232 °C / Abschaltung 238 °C"],
            ["Zone Gamma (Nachkühlung)", "88–94 °C", "91 °C", "Warnung 97 °C / Abschaltung 102 °C"],
            ["Kühlmitteldurchfluss", "min. 42,5 l/min", "51,0 l/min", "Alarm < 44,0 l/min / Abschaltung < 42,5 l/min"],
            ["Systemdruck Prozesskammer", "4,2–5,6 bar", "4,9 bar", "Druckabschaltung bei 6,8 bar (Sofortstopp)"],
            ["Prozess-Differenzdruck Filter", "0,10–0,45 bar", "0,22 bar", "Filterwechsel HEPA-H9-340 ab 0,55 bar"],
        ],
        [135.0, 115.0, 75.0, 170.0],
        size=8.9,
    )
    p.h2("3.1 Thermische Führung und Aufheizrampen")
    p.bullet(
        "Vorwärmphase",
        "Beim Kaltstart werden Zone Alpha (145–162 °C) und Zone Gamma (88–94 °C) zuerst stabilisiert; "
        "die Aufheizrampe beträgt maximal 6,0 °C/min (Dauer ca. 24 Minuten).",
    )
    p.bullet(
        "Hochtemperatur-Zone Beta",
        "Zone Beta (210–228 °C) darf erst zugeschaltet werden, wenn der Kühlmitteldurchfluss stabil über "
        "42,5 l/min liegt und Sensor S-Beta-99 keinen Drift meldet.",
    )
    p.bullet(
        "Drucküberwachung",
        "Die mechanische und elektronische Druckabschaltung greift zwingend bei 6,8 bar. "
        "Nach einer Druckabschaltung ist das Prüfprotokoll FORM-H9-NOT auszufüllen.",
    )
    p.bullet(
        "Abkühlrampe",
        "Im regulären Abschaltbetrieb darf Zone Beta mit höchstens 4,5 °C/min abgekühlt werden, "
        "um thermische Spannungen an den Flanschverbindungen (Drehmoment 48 Nm) zu vermeiden.",
    )
    p.gap(6.0)
    p.callout(
        "Hinweis zu Kühlmittel-Mindestdurchfluss und Notlauf",
        [
            "Fällt die Hauptpumpe P-2A aus oder sinkt der Kühlmitteldurchfluss unter 42,5 l/min, darf die Anlage "
            "nicht im Volllastbetrieb weitergeführt werden. Bei Ausfall von Kühlmittelpumpe B gilt das Verfahren "
            "unter Fehlercode ERR-608-M (Umschaltventil V-04, Ersatzpumpe P-2B, max. 40% Last)."
        ],
    )
    return p


def build_page_5(builder_cls: type[Any]) -> Any:
    """Build section 4 part 1: primary error codes and ERR-492-K procedure."""
    p = builder_cls(5, "Abschnitt 4: Fehlercodes und Störungsbehebung (Teil 1)")
    p.h1("4. Fehlercodes und Störungsbehebung")
    p.para(
        "Störungen der Werkstoffanlage Helios-9 werden am Leitstand und im lokalen Protokoll mit einem "
        "eindeutigen Fehlercode im Format ERR-NNN-X angezeigt. Der Endbuchstabe bezeichnet die betroffene "
        "Domäne: K = Kalibrierung/Sensorik, M = Mechanik/Hydraulik, T = Telemetrie/Netzwerk, A = Antrieb/Heizung."
    )
    p.table(
        ["Fehlercode", "Ursache / Fehlerbild", "Sofortmaßnahme & Behebung", "Betriebsgrenze / Frist"],
        [
            [
                "ERR-492-K",
                "Drucksensor-Drift in Zone Beta (Abweichung > 0,08 bar an Sensor S-Beta-99)",
                (
                    "Ventil V-19 schließen, Kalibrierzyklus CAL-7 am Leitstand starten, "
                    "Nullpunktabgleich abwarten und Ventil V-19 wieder öffnen."
                ),
                "Max. 12 Min Stillstand; bei Wiederholung Sensor S-Beta-99 (NW-88412) tauschen.",
            ],
            [
                "ERR-608-M",
                "Kühlmittelpumpe B Ausfall (Drehzahlverlust oder Motorschutzschalter ausgelöst)",
                (
                    "Umschaltventil V-04 auf Redundanzpfad stellen, Ersatzpumpe P-2B zuschalten, "
                    "Durchfluss >= 42,5 l/min prüfen."
                ),
                "Betrieb mit max. 40% Last zulässig bis Instandsetzung durch Rolle Wartung.",
            ],
            [
                "ERR-715-T",
                "Telemetrie-Timeout VLAN 412 (Paketverlust oder Latenz > 18 ms über 3 s)",
                (
                    "Watchdog WD-3 im Telemetrie-Rack resetten, Switch-Port SW412-P08 und "
                    "Ports TCP 17483 / UDP 17491 prüfen."
                ),
                "Quittierung innerhalb 5 Min; bei Dauerstörung geordneter Anlagenhalt.",
            ],
            [
                "ERR-219-A",
                "Heizkreis-Asymmetrie Zone Alpha (Phasenstrom-Abweichung > 12%)",
                "Halbleiterrelais H-A2 prüfen, Zone Alpha auf 145 °C abregeln, Wartungsticket erstellen.",
                "Kein Neustart ohne Isolationsmessung (min. 50 MOhm).",
            ],
        ],
        [72.0, 128.0, 180.0, 115.0],
        size=8.6,
    )
    p.h2("4.1 Detailanweisung zu ERR-492-K (Drucksensor-Drift in Zone Beta)")
    p.para(
        "Tritt ERR-492-K während eines laufenden Fertigungsloses auf, bleibt die Charge verwertbar, sofern der "
        "Stillstand der Druckregelung maximal 12 Minuten nicht überschreitet. Der Schichtleiter oder ein "
        "autorisierter Wartungstechniker führt folgende Schritte exakt in Reihenfolge aus:"
    )
    p.bullet(
        "Schritt A",
        "Heizleistung Zone Beta im Haltezustand (215 °C) belassen und Handrad des "
        "Absperrventils V-19 vollständig schließen.",
    )
    p.bullet(
        "Schritt B",
        "Am Leitstand das Menü Diagnose -> Sensorik öffnen und den Kalibrierzyklus CAL-7 "
        "starten (Laufzeit ca. 4 Minuten).",
    )
    p.bullet(
        "Schritt C",
        "Nach grünem Ergebnis 'CAL-7 OK' (Restabweichung <= 0,03 bar) Ventil V-19 langsam "
        "öffnen und Fehlercode ERR-492-K quittieren.",
    )
    p.bullet(
        "Schritt D",
        "Scheitert CAL-7 oder tritt ERR-492-K innerhalb von 24 Stunden erneut auf, ist "
        "Sensor S-Beta-99 (Artikel NW-88412) auszutauschen.",
    )
    return p


def build_first_half(builder_cls: type[Any]) -> list[Any]:
    """Return built PageBuilder instances for pages 1 through 5."""
    return [
        build_page_1(builder_cls),
        build_page_2(builder_cls),
        build_page_3(builder_cls),
        build_page_4(builder_cls),
        build_page_5(builder_cls),
    ]
