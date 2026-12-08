# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Page builders (pages 6-10) for the synthetic Helios-9 technical handbook PDF."""

from __future__ import annotations

from typing import Any


def build_page_6(builder_cls: type[Any]) -> Any:
    """Build section 4 part 2: secondary error codes and escalation rules."""
    p = builder_cls(6, "Abschnitt 4: Fehlercodes und Störungsbehebung (Teil 2)")
    p.h1("4.2 Weitere Fehlercodes und Eskalationsregeln")
    p.para(
        "Neben den drei häufigsten Leitstandsmeldungen (ERR-492-K, ERR-608-M und ERR-715-T) überwacht die "
        "Helios-9 sekundäre Schutzfunktionen für Filterdruck, Sicherheitsrelais und Not-Aus-Rückmeldungen."
    )
    p.table(
        ["Fehlercode", "Ursache / Fehlerbild", "Sofortmaßnahme & Behebung", "Zuständige Rolle"],
        [
            [
                "ERR-534-C",
                "Differenzdruck am Prozessfilter über 0,55 bar",
                (
                    "Anlage am Schichtende herunterfahren, Filter HEPA-H9-340 (NW-88501) wechseln, "
                    "Flansch mit 48 Nm anziehen."
                ),
                "Wartung",
            ],
            [
                "ERR-840-S",
                "Not-Aus-Relay 17504 Quittungsfehler oder Kontaktprellen",
                "Anlage sofort sicher abschalten, Relaismodul prüfen, Prüfprotokoll FORM-H9-NOT anlegen.",
                "Schichtleiter / Wartung",
            ],
            [
                "ERR-901-L",
                "Lokaler Logspeicher über 85% Füllstand",
                "Archivierung der lokalen 180-Tage-Protokolle durch Auditor veranlassen; keine Löschung vor Ablauf.",
                "Auditor",
            ],
        ],
        [72.0, 130.0, 198.0, 95.0],
        size=8.6,
    )
    p.h2("4.3 Detailanweisung zu ERR-608-M (Kühlmittelpumpe B Ausfall)")
    p.para(
        "Bei Meldung ERR-608-M (Kühlmittelpumpe B Ausfall) muss innerhalb von 90 Sekunden auf den "
        "Redundanzkreis umgeschaltet werden, damit der Kühlmitteldurchfluss nicht unter das Minimum von "
        "42,5 l/min abfällt:"
    )
    p.bullet(
        "Umschaltung",
        "Umschaltventil V-04 auf Position 'B-RESERVE' drehen (Endlagenschalter meldet grün am Leitstand).",
    )
    p.bullet(
        "Ersatzpumpe",
        "Ersatzpumpe P-2B einschalten und Anlaufdruck (4,2–5,6 bar) sowie Durchfluss (>= 42,5 l/min) kontrollieren.",
    )
    p.bullet(
        "Lastbegrenzung",
        "Die Anlage automatisch oder manuell auf max. 40% Last drosseln (Betriebsart REDUCED-40). "
        "Eine Rückkehr auf 100% Last ist erst nach Tausch der Pumpe erlaubt.",
    )

    p.h2("4.4 Detailanweisung zu ERR-715-T (Telemetrie-Timeout VLAN 412)")
    p.para(
        "Bleiben Diagnosepakete auf UDP 17491 aus oder überschreitet die Laufzeit in VLAN 412 die Max. Latenz "
        "von 18 ms, meldet die SPS den Fehler ERR-715-T. Zunächst ist am Telemetrie-Rack der Hardware-Taster "
        "zum Reset des Watchdog WD-3 für 3 Sekunden zu drücken. Baut sich der Steuerbus TCP 17483 danach nicht "
        "innerhalb von 30 Sekunden mit unter 18 ms Latenz wieder auf, muss die Anlage kontrolliert abgefahren werden."
    )
    return p


def build_page_7(builder_cls: type[Any]) -> Any:
    """Build section 5: preventive maintenance intervals and quarterly checklist."""
    p = builder_cls(7, "Abschnitt 5: Wartungsplan und Inspektionsintervalle")
    p.h1("5. Wartungsplan der Werkstoffanlage Helios-9")
    p.para(
        "Die vorbeugende Instandhaltung sichert die Einhaltung aller thermischen Toleranzen und verhindert "
        "ungeplante Stillstände. Alle durchgeführten Arbeiten werden mit Zeitstempel, Rollenkennung und "
        "Drehmomentnachweis im Wartungsjournal (Formular FORM-H9-WART) dokumentiert."
    )
    p.table(
        ["Intervall", "Termin / Fenster", "Dauer", "Prüf- und Wartungsumfang"],
        [
            [
                "Täglich",
                "Zu jedem Schichtbeginn (06:00 / 14:00 / 22:00)",
                "15 Minuten",
                "Sichtprüfung Kühlmitteldurchfluss (min. 42,5 l/min), Systemdruck (< 6,8 bar), "
                "Temperaturen Zone Alpha/Beta/Gamma und Status-LED Watchdog WD-3.",
            ],
            [
                "Wöchentlich",
                "Jeden Montag ab 06:30 Uhr",
                "35 Minuten",
                "Funktionshub Umschaltventil V-04 und Absperrventil V-19, Kontrolle Differenzdruck "
                "am Filtergehäuse, Prüfung Latenz in VLAN 412 (< 18 ms).",
            ],
            [
                "Quartalsweise",
                "Immer am 3. Donnerstag im Quartal",
                "95 Minuten",
                "Wechsel Prozessfilter Filtertyp HEPA-H9-340 (Artikel NW-88501), Nachziehen aller "
                "Flanschschrauben mit Drehmoment 48 Nm, Probelauf Kalibrierzyklus CAL-7.",
            ],
            [
                "Jährlich",
                "Kalenderwoche 46 (geplanter Stillstand)",
                "360 Minuten (6 Std.)",
                "Vollprüfung Not-Aus-Relay 17504 und Taster NA-01, Tausch Dichtungssatz D-904, "
                "Prüfung Druckabschaltung 6,8 bar, Kalibrierzertifikat Sensor S-Beta-99.",
            ],
        ],
        [74.0, 110.0, 72.0, 239.0],
        size=8.7,
    )
    p.h2("5.1 Verbindliche Vorgaben zur Quartalswartung")
    p.bullet(
        "Terminierung",
        "Die Quartalswartung findet immer am 3. Donnerstag des jeweiligen Quartals statt und "
        "beansprucht eine geplante Dauer von 95 Minuten.",
    )
    p.bullet(
        "Filterwechsel",
        "Es darf ausschließlich der freigegebene Filtertyp HEPA-H9-340 (Bestellnummer NW-88501) "
        "eingesetzt werden. Fremdfilter führen zum Erlöschen der Betriebsfreigabe.",
    )
    p.bullet(
        "Schraubverbindungen",
        "Nach dem Filter- und Gehäuseschluss sind sämtliche Flanschschrauben über Kreuz mit einem "
        "kalibrierten Drehmomentschlüssel auf exakt 48 Nm anzuziehen.",
    )
    p.bullet(
        "Freigabe nach Wartung",
        "Vor Wiederanlauf startet die Rolle Wartung den Kalibrierzyklus CAL-7 und dokumentiert das "
        "Ergebnis im Wartungsprotokoll.",
    )
    p.gap(4.0)
    p.callout(
        "Dokumentationspflicht",
        [
            "Jede Abweichung vom vorgegebenen Drehmoment (48 Nm) oder eine Überschreitung der 95 Minuten "
            "Wartungsdauer ist dem Schichtleiter zu melden und im lokalen Log (Aufbewahrung 180 Tage) zu vermerken."
        ],
    )
    return p


def build_page_8(builder_cls: type[Any]) -> Any:
    """Build section 6: access roles, session token lifetime, and local audit logs."""
    p = builder_cls(8, "Abschnitt 6: Sicherheit, Zugriffsrollen und Protokollierung")
    p.h1("6. Sicherheit und Zugriffsrollen")
    p.para(
        "Der Leitstand der Werkstoffanlage Helios-9 setzt eine strikte rollenbasierte Zugriffskontrolle (RBAC) "
        "um. Jede Anmeldung erfolgt über persönliche Chipkarte und PIN. Ein ausgestelltes Sitzungstoken besitzt "
        "eine maximale Token-Laufzeit von 8 Stunden (entspricht einer Regelschicht) und sperrt den Bildschirm "
        "zusätzlich nach 20 Minuten ohne Eingabe."
    )
    p.table(
        ["Rolle", "Berechtigungsumfang", "Gesperrte Aktionen", "Authentifizierung"],
        [
            [
                "Bediener",
                "Anlagenüberwachung, Start/Stopp freigegebener Programme, Fehleranzeige lesen.",
                "Keine Änderung von Betriebsgrenzen, kein CAL-7, keine Rollenverwaltung.",
                "Chipkarte + 6-stellige PIN",
            ],
            [
                "Schichtleiter",
                "Alle Bedienerrechte plus Quittierung ERR-492-K / ERR-608-M, Umschaltung REDUCED-40, Not-Aus-Freigabe.",
                "Kein Firmware-Update, keine Löschung von Audit-Logs.",
                "Chipkarte + PIN + Schichtcode",
            ],
            [
                "Wartung",
                (
                    "Ausführung Kalibrierzyklus CAL-7, Watchdog-Reset WD-3, Filter- und Sensortausch, "
                    "Ventiltest V-04/V-19."
                ),
                "Keine Manipulation von Prüfsummen im Sicherheitslog.",
                "Wartungskarte + PIN (8 Std. Token)",
            ],
            [
                "Auditor",
                "Nur-Lese-Zugriff auf sämtliche Konfigurationen, Wartungsnachweise und lokale 180-Tage-Logs; Export.",
                "Keinerlei Schreib-, Schalt- oder Steuerbefehle auf der Anlage.",
                "Audit-Schlüssel + PIN",
            ],
        ],
        [76.0, 178.0, 146.0, 95.0],
        size=8.6,
    )
    p.h2("6.1 Sitzungssicherheit und lokale Protokollierung")
    p.bullet(
        "Token-Laufzeit",
        "Jedes Benutzertoken verfällt automatisch nach 8 Stunden. Eine automatische Verlängerung ohne "
        "erneute Kartenprüfung ist technisch unterbunden.",
    )
    p.bullet(
        "Log-Aufbewahrung",
        "Alle Schaltvorgänge, Fehlermeldungen, Anmeldungen und Kalibrierprotokolle werden für exakt "
        "180 Tage lokal auf dem signierten Ringspeicher der Anlage aufbewahrt.",
    )
    p.bullet(
        "Offline-Prinzip",
        "Die Helios-9 überträgt keinerlei Betriebsdaten an externe Cloud-Dienste. Der Export für interne "
        "Prüfungen erfolgt ausschließlich über die Rolle Auditor.",
    )
    p.bullet(
        "Passwort- und Sperrrichtlinie",
        "Nach drei fehlerhaften PIN-Eingaben wird die Chipkarte für 15 Minuten gesperrt und ein Hinweis "
        "im Sicherheitslog erzeugt.",
    )
    return p


def build_page_9(builder_cls: type[Any]) -> Any:
    """Build section 7: five-step emergency shutdown sequence and alert chain."""
    p = builder_cls(9, "Abschnitt 7: Not-Aus-Sequenz und Meldekette")
    p.h1("7. Not-Aus-Sequenz und Meldekette")
    p.para(
        "Bei unkontrolliertem Temperaturanstieg über die Abschaltgrenzen (Zone Beta > 238 °C), Überdruck "
        "über 6,8 bar, Rauchbildung, Kühlmittelverlust oder unmittelbarer Personengefährdung ist sofort die "
        "nachfolgende fünfstufige Not-Aus-Sequenz in exakt dieser Reihenfolge auszuführen."
    )
    p.table(
        ["Schritt", "Verbindliche Maßnahme", "Verifikation / Nachweis"],
        [
            [
                "Schritt 1",
                "Not-Aus-Taster NA-01 am Hauptpult oder an der Hallensäule Nord vollständig durchdrücken. "
                "Das Not-Aus-Relay (Port 17504) trennt allpolig die Heizkreise Zone Alpha, Beta und Gamma.",
                "Meldeleuchte 'HEIZUNG AUS' leuchtet rot; Relaisstatus 17504 = OFFEN.",
            ],
            [
                "Schritt 2",
                "Absperrventil V-19 manuell schließen und den Druckabbau in der Prozesskammer am "
                "analogen Sicherheitsmanometer M-02 beobachten (Zielwert < 1,5 bar).",
                "Manometer M-02 fällt unter 1,5 bar; Ventil V-19 in Endlage ZU.",
            ],
            [
                "Schritt 3",
                "Kühlmittel-Notlauf sicherstellen: Umschaltventil V-04 prüfen und bei Bedarf Ersatzpumpe "
                "P-2B zuschalten, bis Zone Beta kontrolliert unter 90 °C abgekühlt ist.",
                "Durchfluss >= 42,5 l/min; Temperatur Zone Beta sinkt kontinuierlich.",
            ],
            [
                "Schritt 4",
                "Meldekette auslösen: Unverzüglich den Werksschutz über Durchwahl 4409 alarmieren "
                "sowie den zuständigen Schichtleiter und die Werkssicherheit verständigen.",
                "Uhrzeit des Anrufs an Werksschutz Durchwahl 4409 notieren.",
            ],
            [
                "Schritt 5",
                "Gefahrenbereich sichern und den gesamten Vorfall im Prüfprotokoll FORM-H9-NOT "
                "dokumentieren. Die Anlage bleibt gegen Wiedereinschalten gesperrt bis zur Freigabe.",
                "Ausgefülltes und unterschriebenes Prüfprotokoll FORM-H9-NOT.",
            ],
        ],
        [56.0, 294.0, 145.0],
        size=8.8,
    )
    p.gap(4.0)
    p.callout(
        "Wiederanlauf nach einem Not-Aus",
        [
            "Das bloße Entriegeln des Tasters NA-01 startet die Anlage nicht neu. Ein Wiederanlauf ist erst "
            "zulässig, nachdem die Ursache eindeutig behoben, das Prüfprotokoll FORM-H9-NOT vollständig erstellt "
            "und die Freigabe durch Schichtleiter und Rolle Wartung gemeinsam quittiert wurde.",
            "Meldekette Notfall: Werksschutz Durchwahl 4409 (24/7 besetzt) | Technische Leitung: Dr. Katrin Lehner.",
        ],
        accent=(0.76, 0.22, 0.16),
    )
    return p


def build_page_10(builder_cls: type[Any]) -> Any:
    """Build appendices A and B: spare parts catalog and cross-referenced forms."""
    p = builder_cls(10, "Anhang A & B: Ersatzteilliste und Querverweise")
    p.h1("Anhang A: Ersatzteile, Bestellnummern und Preise")
    p.para(
        "Alle sicherheits- und prozessrelevanten Ersatzteile für die Werkstoffanlage Helios-9 (Revision 4.7) "
        "sind ausschließlich über die nachstehenden Artikelnummern der Nordwerk Automation GmbH zu beziehen. "
        "Alle Preise verstehen sich netto ab Werk Flensburg (Stand 14.11.2026)."
    )
    p.table(
        ["Bauteil / Bezeichnung", "Artikelnummer", "Preis (netto)", "Lieferzeit", "Verwendung / Abschnitt"],
        [
            ["Sensor S-Beta-99", "NW-88412", "640 EUR", "9 Werktage", "Drucksensor Zone Beta (Abschnitt 4, ERR-492-K)"],
            ["Filter HEPA-H9-340", "NW-88501", "185 EUR", "4 Werktage", "Quartalswartung alle 3. Do (Abschnitt 5)"],
            [
                "Umschaltventil V-04",
                "NW-88547",
                "420 EUR",
                "7 Werktage",
                "Kühlkreis-Redundanz (Abschnitt 4, ERR-608-M)",
            ],
            ["Absperrventil V-19", "NW-88562", "310 EUR", "5 Werktage", "Kalibrierleitung Zone Beta (Abschnitt 4 & 7)"],
            [
                "Ersatzpumpe P-2B",
                "NW-88610",
                "1.890 EUR",
                "14 Werktage",
                "Redundante Kühlmittelpumpe (min. 42,5 l/min)",
            ],
            ["Watchdog-Modul WD-3", "NW-88705", "275 EUR", "6 Werktage", "Telemetrie-Überwachung VLAN 412 (ERR-715-T)"],
            ["Dichtungssatz D-904", "NW-88740", "95 EUR", "3 Werktage", "Jahreswartung Flanschdichtungen (48 Nm)"],
        ],
        [108.0, 74.0, 68.0, 68.0, 177.0],
        size=8.6,
    )
    p.gap(6.0)
    p.h1("Anhang B: Querverweise und mitgeltende Formulare")
    p.table(
        ["Dokument / Kürzel", "Bezeichnung", "Bezug im Handbuch"],
        [
            [
                "NW-H9-2026-47",
                "Technisches Betriebshandbuch Werkstoffanlage Helios-9 (Rev. 4.7)",
                "Gesamtdokument (Seite 1)",
            ],
            ["FORM-H9-NOT", "Prüfprotokoll Not-Aus und Druckabschaltung (> 6,8 bar)", "Abschnitt 3 & Abschnitt 7"],
            ["FORM-H9-WART", "Checkliste Quartalswartung (95 Min, HEPA-H9-340, 48 Nm)", "Abschnitt 5"],
            ["FORM-H9-CAL", "Kalibriernachweis Zyklus CAL-7 für Sensor S-Beta-99", "Abschnitt 4 (ERR-492-K)"],
            ["FORM-H9-JAHR", "Jahresabnahme Not-Aus-Relay 17504 und Sicherheitskette", "Abschnitt 5 & Abschnitt 7"],
        ],
        [95.0, 260.0, 140.0],
        size=8.8,
    )
    p.gap(6.0)
    p.para(
        "Bestellkontakt Ersatzteilservice: Nordwerk Automation GmbH, Industriering 42, 24941 Flensburg | "
        "Telefon +49 461 5550-210 | E-Mail: ersatzteile@nordwerk-automation.invalid | "
        "Freigegeben durch Dr. Katrin Lehner am 14.11.2026.",
        size=8.8,
    )
    return p


def build_second_half(builder_cls: type[Any]) -> list[Any]:
    """Return built PageBuilder instances for pages 6 through 10."""
    return [
        build_page_6(builder_cls),
        build_page_7(builder_cls),
        build_page_8(builder_cls),
        build_page_9(builder_cls),
        build_page_10(builder_cls),
    ]
