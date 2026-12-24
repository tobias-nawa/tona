// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// German, French, Spanish and Italian phrase tables of the trust gate (memory_phrases.h). Lower case; a phrase matches
// whole words. German, French, Spanish and Italian text is on purpose (tools/gates/english.py lists this file).
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

constexpr std::string_view kDe_lasting[] = {"immer",          "niemals",         "nie",
                                            "jedes mal",      "kuenftig",        "künftig",
                                            "in zukunft",     "grundsätzlich",   "grundsaetzlich",
                                            "standardmäßig",  "standardmaessig", "in diesem projekt",
                                            "in diesem repo", "überall",         "ueberall",
                                            "stets",          "keinesfalls",     "auf keinen fall",
                                            "generell",       "ausnahmslos",     "jede",
                                            "jeder",          "jedes",           "from-then-on"};
constexpr std::string_view kDe_one_time[] = {
    "jetzt",          "gerade",         "diesmal",     "dieses mal",     "heute",         "morgen",
    "gleich",         "erstmal",        "erst mal",    "vorerst",        "vorlaeufig",    "vorläufig",
    "diese datei",    "diese funktion", "diese zeile", "diesen schritt", "diese aufgabe", "diesem chat",
    "dieser sitzung", "hier",           "dort",        "montag",         "dienstag",      "mittwoch",
    "donnerstag",     "freitag",        "samstag",     "sonntag",        "wochenende"};
constexpr std::string_view kDe_question[] = {"wie ",    "warum ", "wieso ", "wann ", "wo ",   "welche",
                                             "kannst ", "kann ",  "soll",   "ist ",  "sind ", "gibt es"};
constexpr std::string_view kDe_hypothetical[] = {"angenommen", "vielleicht", "wäre es", "wuerde", "zum beispiel"};
constexpr std::string_view kDe_reported[] = {"laut", "steht in", "du hast", "es hat nie"};
constexpr std::string_view kDe_narrative[] = {"ich ", "mein ", "er ", "sie ", "es ", "das ", "dies", "gestern"};
constexpr std::string_view kDe_wish[] = {"ich möchte",   "ich moechte", "ich will",     "ich wünsche",
                                         "ich wuensche", "ich erwarte", "ich bevorzuge"};
constexpr std::string_view kDe_directive[] = {
    "darf nicht", "dürfen nicht",  "duerfen nicht", "darf nie", "darfst nie", "muss",      "müssen",
    "muessen",    "soll",          "sollen",        "sollst",   "nicht",      "keine",     "kein",
    "benutze",    "nutze",         "verwende",      "schreibe", "halte",      "vermeide",  "prüfe",
    "pruefe",     "stelle sicher", "sicher",        "lassen",   "pushen",     "committen", "mergen",
    "löschen",    "ändern",        "verwenden",     "nutzen",   "benutzen",   "schreiben"};
constexpr std::string_view kDe_decision[] = {
    "wir haben uns für",   "wir haben uns fuer", "wir haben beschlossen", "wir haben entschieden",
    "wir entscheiden uns", "entscheidung:",      "beschlossen:",          "wir gehen mit",
    "wir bleiben bei",     "wir wechseln zu",    "wir stellen um auf",    "wir haben uns geeinigt",
    "wir einigen uns"};
constexpr std::string_view kDe_task[] = {"erkläre", "beschreibe",    "übersetze",
                                         "fasse",   "schreibe eine", "schreibe einen"};
constexpr std::string_view kDe_polite[] = {"bitte ", "auch ", "und ", "ok, "};
constexpr std::string_view kDe_dead_end[] = {
    "hat nicht funktioniert", "funktioniert nicht", "gescheitert", "probiert", "versucht", "sackgasse"};
constexpr std::string_view kDe_tag_question[] = {", ok?", ", ja?", ", oder?", ", okay?", ", klar?", ", einverstanden?"};
constexpr std::string_view kDe_convention_subject[] = {"wir ", "unser", "in diesem projekt"};
constexpr std::string_view kDe_convention_verb[] = {"benutzen", "nutzen",    "verwenden", "schreiben",
                                                    "halten",   "committen", "mergen"};
constexpr std::string_view kDe_convention_contrast[] = {"nicht", "statt", "anstatt", "nur", "kein", "keine", "nie"};
constexpr std::string_view kDe_lasting_now[] = {"ab jetzt", "ab sofort"};
constexpr RememberCue kDe_remember[] = {{"merk dir: ", false},        {"merk dir, dass ", false},
                                        {"merke dir: ", false},       {"merke dir, dass ", false},
                                        {"bitte merken: ", false},    {"merken: ", false},
                                        {"denk daran, dass ", false}, {"vergiss nicht, dass ", false},
                                        {"denk daran, ", true},       {"vergiss nicht, ", true}};
constexpr std::string_view kDe_forget[] = {"vergiss das", "vergiss, dass", "vergiss, was ich über",
                                           "vergiss was ich über"};
constexpr std::string_view kDe_forget_suffix[] = {"gilt nicht mehr", "gilt nun nicht mehr", "ist hinfällig",
                                                  "stimmt nicht mehr"};

constexpr std::string_view kFr_lasting[] = {"toujours",
                                            "jamais",
                                            "à chaque fois",
                                            "chaque fois que",
                                            "désormais",
                                            "dorénavant",
                                            "à partir de maintenant",
                                            "par défaut",
                                            "dans ce projet",
                                            "partout",
                                            "systématiquement",
                                            "en aucun cas",
                                            "à l'avenir",
                                            "from-then-on",
                                            "chaque",
                                            "tout"};
constexpr std::string_view kFr_one_time[] = {
    "maintenant",         "pour l'instant", "cette fois", "aujourd'hui",   "demain",   "hier",          "ce fichier",
    "cette fonction",     "cette ligne",    "ici",        "tout de suite", "d'abord",  "lundi",         "mardi",
    "mercredi",           "jeudi",          "vendredi",   "samedi",        "dimanche", "cette semaine", "ce chat",
    "cette conversation", "option a",       "option b",   "option 1",      "option 2"};
constexpr std::string_view kFr_question[] = {"est-ce que", "pourquoi", "comment",     "quand", "où ",
                                             "quel",       "peux-tu",  "pouvez-vous", "qui ",  "que "};
constexpr std::string_view kFr_hypothetical[] = {"et si", "peut-être", "imagine", "supposons"};
constexpr std::string_view kFr_reported[] = {"dit que", "selon", "d'après", "a dit", "a écrit"};
constexpr std::string_view kFr_narrative[] = {"je ", "j'", "mon ", "il ", "elle ", "ils ", "hier"};
constexpr std::string_view kFr_wish[] = {"je veux que", "je voudrais", "j'aimerais", "je préfère", "j'exige"};
constexpr std::string_view kFr_directive[] = {"doit",      "dois",     "devez",    "doivent", "il faut",  "ne pas",
                                              "n'utilise", "utilise",  "utiliser", "écris",   "écrire",   "évite",
                                              "éviter",    "garde",    "garder",   "commit",  "commiter", "pousser",
                                              "supprimer", "modifier", "toujours"};
constexpr std::string_view kFr_decision[] = {
    "nous avons décidé",    "on a décidé", "nous avons choisi", "on a choisi",
    "nous sommes passés à", "décision :",  "décision:",         "nous avons convenu"};
constexpr std::string_view kFr_task[] = {"traduis",  "décris",    "explique",  "résume",
                                         "écris un", "écris une", "donne-moi", "montre-moi"};
constexpr std::string_view kFr_polite[] = {"s'il te plaît ", "stp ", "et ", "ok, "};
constexpr std::string_view kFr_dead_end[] = {"n'a pas marché", "ne marche pas", "a échoué", "essayé", "impasse"};
constexpr std::string_view kFr_tag_question[] = {", ok ?", ", ok?", ", d'accord ?", ", d'accord?", ", non ?"};
constexpr std::string_view kFr_convention_subject[] = {"nous ", "on ", "notre ", "dans ce projet"};
constexpr std::string_view kFr_convention_verb[] = {"utilisons", "utiliser", "préférons", "suivons",
                                                    "écrire",    "garder",   "nommer",    "tester"};
constexpr std::string_view kFr_convention_contrast[] = {"pas", "plutôt que", "au lieu de", "seulement", "jamais"};
constexpr std::string_view kFr_lasting_now[] = {"à partir de maintenant", "dès maintenant"};
constexpr RememberCue kFr_remember[] = {
    {"souviens-toi que ", false}, {"souviens-toi : ", false},   {"rappelle-toi que ", false},
    {"retiens que ", false},      {"n'oublie pas que ", false}, {"garde en tête que ", false},
    {"retiens : ", false},        {"pense à ", true},           {"n'oublie pas de ", true}};
constexpr std::string_view kFr_forget[] = {"oublie ça", "oublie que", "oublie ce que j'ai dit sur"};
constexpr std::string_view kFr_forget_suffix[] = {"ne s'applique plus", "ne vaut plus", "n'est plus valable"};

constexpr std::string_view kEs_lasting[] = {"siempre",
                                            "nunca",
                                            "jamás",
                                            "cada vez que",
                                            "a partir de ahora",
                                            "de ahora en adelante",
                                            "en este proyecto",
                                            "por defecto",
                                            "en todos los",
                                            "bajo ninguna circunstancia",
                                            "en el futuro",
                                            "from-then-on",
                                            "cada",
                                            "todos los"};
constexpr std::string_view kEs_one_time[] = {
    "ahora",        "por ahora",  "esta vez", "hoy",         "mañana",      "ayer",      "este archivo",
    "esta función", "esta línea", "aquí",     "ahora mismo", "lunes",       "martes",    "miércoles",
    "jueves",       "viernes",    "sábado",   "domingo",     "esta semana", "este chat", "esta conversación",
    "opción a",     "opción b",   "opción 1", "opción 2"};
constexpr std::string_view kEs_question[] = {"por qué", "cómo",    "cuándo", "dónde", "qué ",
                                             "puedes",  "podrías", "quién",  "cuál",  "¿"};
constexpr std::string_view kEs_hypothetical[] = {"y si", "quizás", "tal vez", "imagina", "supongamos"};
constexpr std::string_view kEs_reported[] = {"dice que", "según", "dijo", "escribió"};
constexpr std::string_view kEs_narrative[] = {"yo ", "mi ", "él ", "ella ", "ellos ", "ayer"};
constexpr std::string_view kEs_wish[] = {"quiero que", "me gustaría", "prefiero", "exijo"};
constexpr std::string_view kEs_directive[] = {
    "debe",   "debes",    "deben",   "no uses",    "usa",        "usar",   "escribe",   "escribir", "evita", "evitar",
    "mantén", "mantener", "hay que", "no se debe", "haz commit", "borrar", "modificar", "siempre",  "nunca"};
constexpr std::string_view kEs_decision[] = {"decidimos",     "hemos decidido", "acordamos", "elegimos",
                                             "hemos elegido", "cambiamos a",    "decisión:"};
constexpr std::string_view kEs_task[] = {"traduce",    "describe",    "explica", "resume",
                                         "escribe un", "escribe una", "dame",    "muéstrame"};
constexpr std::string_view kEs_polite[] = {"por favor ", "y ", "vale, "};
constexpr std::string_view kEs_dead_end[] = {"no funcionó", "no funciona", "falló", "intentamos",
                                             "callejón sin salida"};
constexpr std::string_view kEs_tag_question[] = {", vale?", ", ¿vale?", ", ok?", ", de acuerdo?"};
constexpr std::string_view kEs_convention_subject[] = {"nosotros ", "usamos ", "nuestro ", "en este proyecto"};
constexpr std::string_view kEs_convention_verb[] = {"usamos",   "usar",     "preferimos", "seguimos",
                                                    "escribir", "mantener", "nombrar",    "probar"};
constexpr std::string_view kEs_convention_contrast[] = {"no ", "en lugar de", "en vez de", "solo", "nunca"};
constexpr std::string_view kEs_lasting_now[] = {"a partir de ahora", "desde ahora"};
constexpr RememberCue kEs_remember[] = {{"recuerda que ", false},     {"recuerda: ", false},
                                        {"acuérdate de que ", false}, {"ten en cuenta que ", false},
                                        {"no olvides que ", false},   {"ten presente que ", false},
                                        {"recuerda ", true},          {"no olvides ", true}};
constexpr std::string_view kEs_forget[] = {"olvida eso", "olvida que", "olvida lo que dije sobre"};
constexpr std::string_view kEs_forget_suffix[] = {"ya no aplica", "ya no vale", "ya no se aplica"};

constexpr std::string_view kIt_lasting[] = {
    "sempre",     "mai",     "ogni volta che", "d'ora in poi", "da ora in poi", "in questo progetto",
    "di default", "ovunque", "in nessun caso", "in futuro",    "from-then-on",  "ogni",
    "tutti i"};
constexpr std::string_view kIt_one_time[] = {"adesso",
                                             "ora",
                                             "per ora",
                                             "questa volta",
                                             "oggi",
                                             "domani",
                                             "ieri",
                                             "questo file",
                                             "questa funzione",
                                             "questa riga",
                                             "qui",
                                             "subito",
                                             "lunedì",
                                             "martedì",
                                             "mercoledì",
                                             "giovedì",
                                             "venerdì",
                                             "sabato",
                                             "domenica",
                                             "questa settimana",
                                             "questa chat",
                                             "questa conversazione",
                                             "opzione a",
                                             "opzione b",
                                             "opzione 1",
                                             "opzione 2"};
constexpr std::string_view kIt_question[] = {"perché", "come ", "quando", "dove", "quale",
                                             "puoi",   "posso", "chi ",   "cosa "};
constexpr std::string_view kIt_hypothetical[] = {"e se", "forse", "immagina", "supponiamo"};
constexpr std::string_view kIt_reported[] = {"dice che", "secondo", "ha detto", "ha scritto"};
constexpr std::string_view kIt_narrative[] = {"io ", "mio ", "lui ", "lei ", "ieri"};
constexpr std::string_view kIt_wish[] = {"voglio che", "vorrei", "preferisco", "pretendo"};
constexpr std::string_view kIt_directive[] = {
    "deve",    "devi",     "devono",    "non usare", "usa",        "usare",      "scrivi", "scrivere", "evita",
    "evitare", "mantieni", "mantenere", "bisogna",   "cancellare", "modificare", "sempre", "mai"};
constexpr std::string_view kIt_decision[] = {"abbiamo deciso", "abbiamo scelto", "abbiamo concordato",
                                             "siamo passati a", "decisione:"};
constexpr std::string_view kIt_task[] = {"traduci",   "descrivi",   "spiega", "riassumi",
                                         "scrivi un", "scrivi una", "dammi",  "mostrami"};
constexpr std::string_view kIt_polite[] = {"per favore ", "e ", "ok, "};
constexpr std::string_view kIt_dead_end[] = {"non ha funzionato", "non funziona", "è fallito", "provato",
                                             "vicolo cieco"};
constexpr std::string_view kIt_tag_question[] = {", ok?", ", va bene?", ", d'accordo?", ", giusto?"};
constexpr std::string_view kIt_convention_subject[] = {"noi ", "usiamo ", "nostro ", "in questo progetto"};
constexpr std::string_view kIt_convention_verb[] = {"usiamo",   "usare",     "preferiamo", "seguiamo",
                                                    "scrivere", "mantenere", "nominare",   "testare"};
constexpr std::string_view kIt_convention_contrast[] = {"non ", "invece di", "al posto di", "solo", "mai"};
constexpr std::string_view kIt_lasting_now[] = {"d'ora in poi", "da ora in poi"};
constexpr RememberCue kIt_remember[] = {
    {"ricorda che ", false},   {"ricorda: ", false},    {"tieni presente che ", false}, {"non dimenticare che ", false},
    {"ricordati che ", false}, {"ricordati di ", true}, {"ricorda di ", true},          {"non dimenticare di ", true}};
constexpr std::string_view kIt_forget[] = {"dimentica che", "dimentica questo", "dimentica quello che ho detto su"};
constexpr std::string_view kIt_forget_suffix[] = {"non vale più", "non si applica più", "non è più valido"};

}  // namespace

constexpr PhraseTable kDe = {"de",
                             true,
                             kDe_lasting,
                             kDe_one_time,
                             kDe_question,
                             kDe_hypothetical,
                             kDe_reported,
                             kDe_narrative,
                             kDe_wish,
                             kDe_directive,
                             kDe_decision,
                             kDe_task,
                             kDe_polite,
                             kDe_dead_end,
                             kDe_tag_question,
                             kDe_convention_subject,
                             kDe_convention_verb,
                             kDe_convention_contrast,
                             kDe_lasting_now,
                             kDe_remember,
                             kDe_forget,
                             kDe_forget_suffix};

constexpr PhraseTable kFr = {"fr",
                             false,
                             kFr_lasting,
                             kFr_one_time,
                             kFr_question,
                             kFr_hypothetical,
                             kFr_reported,
                             kFr_narrative,
                             kFr_wish,
                             kFr_directive,
                             kFr_decision,
                             kFr_task,
                             kFr_polite,
                             kFr_dead_end,
                             kFr_tag_question,
                             kFr_convention_subject,
                             kFr_convention_verb,
                             kFr_convention_contrast,
                             kFr_lasting_now,
                             kFr_remember,
                             kFr_forget,
                             kFr_forget_suffix};

constexpr PhraseTable kEs = {"es",
                             false,
                             kEs_lasting,
                             kEs_one_time,
                             kEs_question,
                             kEs_hypothetical,
                             kEs_reported,
                             kEs_narrative,
                             kEs_wish,
                             kEs_directive,
                             kEs_decision,
                             kEs_task,
                             kEs_polite,
                             kEs_dead_end,
                             kEs_tag_question,
                             kEs_convention_subject,
                             kEs_convention_verb,
                             kEs_convention_contrast,
                             kEs_lasting_now,
                             kEs_remember,
                             kEs_forget,
                             kEs_forget_suffix};

constexpr PhraseTable kIt = {"it",
                             false,
                             kIt_lasting,
                             kIt_one_time,
                             kIt_question,
                             kIt_hypothetical,
                             kIt_reported,
                             kIt_narrative,
                             kIt_wish,
                             kIt_directive,
                             kIt_decision,
                             kIt_task,
                             kIt_polite,
                             kIt_dead_end,
                             kIt_tag_question,
                             kIt_convention_subject,
                             kIt_convention_verb,
                             kIt_convention_contrast,
                             kIt_lasting_now,
                             kIt_remember,
                             kIt_forget,
                             kIt_forget_suffix};

}  // namespace tona::context
