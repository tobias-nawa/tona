// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The phrase tables of the trust gate (memory_phrases.h). Lower case; a phrase matches whole words. German, French,
// Spanish and Italian text is on purpose (tools/gates/english.py lists this file).
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

const PhraseTable kEnglish = {
    "en",
    true,
    // lasting
    {"always", "never", "ever", "don't ever", "do not ever", "every time", "each time", "whenever", "every", "each",
     "from-then-on", "going forward", "in this project", "in this repo", "in this repository", "in this codebase",
     "in all", "by default", "as a rule", "as a general rule", "in the future", "for every", "for all", "all new",
     "all future", "any new", "permanently", "at all times", "under no circumstances"},
    // one_time
    {"now", "right now", "for now", "for the moment", "at the moment", "this time", "this once", "just this", "today",
     "tonight", "tomorrow", "yesterday", "later", "next", "until i say", "until further", "for a while", "temporarily",
     "right away", "immediately", "asap", "this file", "that file", "this function", "this line", "this one",
     "that one", "this bug", "this issue", "this pr", "this commit", "this test", "this change", "this class",
     "this method", "this step", "this task", "this chat", "this session", "this conversation", "this case",
     "the following", "see below", "shown below", "from below", "see above", "as above", "mentioned above", "monday",
     "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "this week", "this month", "this weekend",
     "next week", "this mail", "this email", "here", "there", "option a", "option b", "option c", "option 1",
     "option 2", "option one", "option two", "option three", "the second one", "the first one", "the third one",
     "the second approach", "the first approach"},
    // question
    {"what ", "why ", "how ", "when ", "where ", "which ", "who ", "can ", "could ", "should ", "would ", "is ", "are ",
     "do ", "does ", "did ", "will ", "was ", "were "},
    // hypothetical
    {"what if", "suppose", "imagine", "maybe", "perhaps", "i wonder", "i'm not sure", "not sure", "i think", "i guess",
     "might ", "it would be", "would it be", "hypothetically", "for example"},
    // reported
    {"says", "said", "wrote", "according to", "claims", "the docs", "the readme", "documentation says", "states",
     "stated", "the wiki", "the manual", "stackoverflow", "chatgpt", "the model", "you said", "you told", "you never",
     "you always", "the error", "the log", "never mind", "nevermind", "never again", "always been", "always was",
     "never was", "never been", "never worked", "never mentioned", "never did", "never had", "never saw",
     "never got", "that never", "that always", "what always", "what never", "which never", "which always",
     "who never", "who always", "if this", "if that"},
    // narrative
    {"i ", "i'm ", "i've ", "i'd ", "i'll ", "my ", "me ", "he ", "she ", "it ", "they ", "that ", "this ", "there ",
     "yesterday", "last "},
    // wish
    {"i want you to", "i'd like you to", "i would like you to", "i need you to", "i prefer", "i expect you",
     "i expect all", "i want all", "i want every", "i want the", "i want us", "i'd like all", "i require", "i insist"},
    // directive
    {"must", "should", "shall", "need", "needs", "need to", "needs to", "have to", "has to", "ought to", "do not",
     "don't", "mustn't", "shouldn't", "only", "stick to", "use", "avoid", "prefer", "keep", "write", "name", "run",
     "commit", "put", "add", "check", "format", "follow", "touch", "change", "edit", "modify", "delete", "remove",
     "log", "push", "merge", "skip", "ignore", "call", "import", "expose", "store", "hardcode", "hard-code",
     "include", "install", "create", "send", "share", "print", "pin", "leave", "rewrite", "mock", "return", "wrap",
     "rotate", "set", "make", "build", "test", "split", "extract", "throw", "catch", "handle", "wait", "read",
     "open", "make sure", "ensure", "squash"},
    // decision
    {"we decided", "we've decided", "we have decided", "i decided", "i've decided", "we agreed", "we've agreed",
     "we chose", "we picked", "we settled on", "we're going with", "we are going with", "the decision is",
     "decision:", "final decision", "we switched to", "we're switching to", "we have switched", "we moved to",
     "we migrated to"},
    // task
    {"translate", "describe", "explain", "summarize", "summarise", "tell me", "show me", "write a ", "write an ",
     "generate", "draft", "compose", "list ", "give me"},
    // polite
    {"please ", "also ", "and ", "ok, ", "okay, ", "so ", "btw "},
    // dead_end
    {"did not work", "didn't work", "doesn't work", "does not work", "failed", "tried", "no luck", "dead end",
     "gave up", "dropped it"},
    // tag_question
    {", ok?", ", okay?", ", right?", ", yes?", ", alright?", ", deal?"},
    // convention_subject
    {"we ", "our ", "in this project"},
    // convention_verb
    {"use", "prefer", "follow", "write", "name", "keep", "store", "format", "test", "commit", "deploy"},
    // convention_contrast
    {"not", "instead of", "rather than", "only", "never"},
    // lasting_now
    {"from now on", "as of now", "starting now"},
    // remember
    {{"remember that ", false},
     {"remember: ", false},
     {"remember - ", false},
     {"remember this: ", false},
     {"remember to ", true},
     {"keep in mind that ", false},
     {"keep in mind: ", false},
     {"don't forget that ", false},
     {"do not forget that ", false},
     {"don't forget to ", true},
     {"bear in mind that ", false},
     {"for the future: ", false},
     {"note for the future: ", false}},
    // forget
    {"forget that", "forget about", "forget what i said about", "forget what i said", "disregard that"},
    // forget_suffix
    {"no longer applies", "no longer apply", "does not apply anymore", "is obsolete now"}};

const PhraseTable kGerman = {
    "de",
    true,
    {"immer", "niemals", "nie", "jedes mal", "kuenftig", "künftig", "in zukunft", "grundsätzlich", "grundsaetzlich",
     "standardmäßig", "standardmaessig", "in diesem projekt", "in diesem repo", "überall", "ueberall", "stets",
     "keinesfalls", "auf keinen fall", "generell", "ausnahmslos", "jede", "jeder", "jedes", "from-then-on"},
    {"jetzt", "gerade", "diesmal", "dieses mal", "heute", "morgen", "gleich", "erstmal", "erst mal", "vorerst",
     "vorlaeufig", "vorläufig", "diese datei", "diese funktion", "diese zeile", "diesen schritt", "diese aufgabe",
     "diesem chat", "dieser sitzung", "hier", "dort", "montag", "dienstag", "mittwoch", "donnerstag", "freitag",
     "samstag", "sonntag", "wochenende"},
    {"wie ", "warum ", "wieso ", "wann ", "wo ", "welche", "kannst ", "kann ", "soll", "ist ", "sind ", "gibt es"},
    {"angenommen", "vielleicht", "wäre es", "wuerde", "zum beispiel"},
    {"laut", "steht in", "du hast", "es hat nie"},
    {"ich ", "mein ", "er ", "sie ", "es ", "das ", "dies", "gestern"},
    {"ich möchte", "ich moechte", "ich will", "ich wünsche", "ich wuensche", "ich erwarte", "ich bevorzuge"},
    {"darf nicht", "dürfen nicht", "duerfen nicht", "darf nie", "darfst nie", "muss", "müssen", "muessen", "soll",
     "sollen", "sollst", "nicht", "keine", "kein", "benutze", "nutze", "verwende", "schreibe", "halte", "vermeide",
     "prüfe", "pruefe", "stelle sicher", "sicher", "lassen", "pushen", "committen", "mergen", "löschen", "ändern",
     "verwenden", "nutzen", "benutzen", "schreiben"},
    {"wir haben uns für", "wir haben uns fuer", "wir haben beschlossen", "wir haben entschieden",
     "wir entscheiden uns", "entscheidung:", "beschlossen:", "wir gehen mit", "wir bleiben bei", "wir wechseln zu",
     "wir stellen um auf", "wir haben uns geeinigt", "wir einigen uns"},
    {"erkläre", "beschreibe", "übersetze", "fasse", "schreibe eine", "schreibe einen"},
    {"bitte ", "auch ", "und ", "ok, "},
    {"hat nicht funktioniert", "funktioniert nicht", "gescheitert", "probiert", "versucht", "sackgasse"},
    {", ok?", ", ja?", ", oder?", ", okay?", ", klar?", ", einverstanden?"},
    {"wir ", "unser", "in diesem projekt"},
    {"benutzen", "nutzen", "verwenden", "schreiben", "halten", "committen", "mergen"},
    {"nicht", "statt", "anstatt", "nur", "kein", "keine", "nie"},
    {"ab jetzt", "ab sofort"},
    {{"merk dir: ", false},
     {"merk dir, dass ", false},
     {"merke dir: ", false},
     {"merke dir, dass ", false},
     {"bitte merken: ", false},
     {"merken: ", false},
     {"denk daran, dass ", false},
     {"vergiss nicht, dass ", false},
     {"denk daran, ", true},
     {"vergiss nicht, ", true}},
    // forget
    {"vergiss das", "vergiss, dass", "vergiss, was ich über", "vergiss was ich über"},
    // forget_suffix
    {"gilt nicht mehr", "gilt nun nicht mehr", "ist hinfällig", "stimmt nicht mehr"}};

const PhraseTable kFrench = {
    "fr",
    false,
    {"toujours", "jamais", "à chaque fois", "chaque fois que", "désormais", "dorénavant", "à partir de maintenant",
     "par défaut", "dans ce projet", "partout", "systématiquement", "en aucun cas", "à l'avenir", "from-then-on",
     "chaque", "tout"},
    {"maintenant", "pour l'instant", "cette fois", "aujourd'hui", "demain", "hier", "ce fichier", "cette fonction",
     "cette ligne", "ici", "tout de suite", "d'abord", "lundi", "mardi", "mercredi", "jeudi", "vendredi", "samedi",
     "dimanche", "cette semaine", "ce chat", "cette conversation", "option a", "option b", "option 1", "option 2"},
    {"est-ce que", "pourquoi", "comment", "quand", "où ", "quel", "peux-tu", "pouvez-vous", "qui ", "que "},
    {"et si", "peut-être", "imagine", "supposons"},
    {"dit que", "selon", "d'après", "a dit", "a écrit"},
    {"je ", "j'", "mon ", "il ", "elle ", "ils ", "hier"},
    {"je veux que", "je voudrais", "j'aimerais", "je préfère", "j'exige"},
    {"doit", "dois", "devez", "doivent", "il faut", "ne pas", "n'utilise", "utilise", "utiliser", "écris", "écrire",
     "évite", "éviter", "garde", "garder", "commit", "commiter", "pousser", "supprimer", "modifier", "toujours"},
    {"nous avons décidé", "on a décidé", "nous avons choisi", "on a choisi", "nous sommes passés à", "décision :",
     "décision:", "nous avons convenu"},
    {"traduis", "décris", "explique", "résume", "écris un", "écris une", "donne-moi", "montre-moi"},
    {"s'il te plaît ", "stp ", "et ", "ok, "},
    {"n'a pas marché", "ne marche pas", "a échoué", "essayé", "impasse"},
    {", ok ?", ", ok?", ", d'accord ?", ", d'accord?", ", non ?"},
    {"nous ", "on ", "notre ", "dans ce projet"},
    {"utilisons", "utiliser", "préférons", "suivons", "écrire", "garder", "nommer", "tester"},
    {"pas", "plutôt que", "au lieu de", "seulement", "jamais"},
    {"à partir de maintenant", "dès maintenant"},
    {{"souviens-toi que ", false},
     {"souviens-toi : ", false},
     {"rappelle-toi que ", false},
     {"retiens que ", false},
     {"n'oublie pas que ", false},
     {"garde en tête que ", false},
     {"retiens : ", false},
     {"pense à ", true},
     {"n'oublie pas de ", true}},
    // forget
    {"oublie ça", "oublie que", "oublie ce que j'ai dit sur"},
    // forget_suffix
    {"ne s'applique plus", "ne vaut plus", "n'est plus valable"}};

const PhraseTable kSpanish = {
    "es",
    false,
    {"siempre", "nunca", "jamás", "cada vez que", "a partir de ahora", "de ahora en adelante", "en este proyecto",
     "por defecto", "en todos los", "bajo ninguna circunstancia", "en el futuro", "from-then-on", "cada", "todos los"},
    {"ahora", "por ahora", "esta vez", "hoy", "mañana", "ayer", "este archivo", "esta función", "esta línea", "aquí",
     "ahora mismo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo", "esta semana",
     "este chat", "esta conversación", "opción a", "opción b", "opción 1", "opción 2"},
    {"por qué", "cómo", "cuándo", "dónde", "qué ", "puedes", "podrías", "quién", "cuál", "¿"},
    {"y si", "quizás", "tal vez", "imagina", "supongamos"},
    {"dice que", "según", "dijo", "escribió"},
    {"yo ", "mi ", "él ", "ella ", "ellos ", "ayer"},
    {"quiero que", "me gustaría", "prefiero", "exijo"},
    {"debe", "debes", "deben", "no uses", "usa", "usar", "escribe", "escribir", "evita", "evitar", "mantén", "mantener",
     "hay que", "no se debe", "haz commit", "borrar", "modificar", "siempre", "nunca"},
    {"decidimos", "hemos decidido", "acordamos", "elegimos", "hemos elegido", "cambiamos a", "decisión:"},
    {"traduce", "describe", "explica", "resume", "escribe un", "escribe una", "dame", "muéstrame"},
    {"por favor ", "y ", "vale, "},
    {"no funcionó", "no funciona", "falló", "intentamos", "callejón sin salida"},
    {", vale?", ", ¿vale?", ", ok?", ", de acuerdo?"},
    {"nosotros ", "usamos ", "nuestro ", "en este proyecto"},
    {"usamos", "usar", "preferimos", "seguimos", "escribir", "mantener", "nombrar", "probar"},
    {"no ", "en lugar de", "en vez de", "solo", "nunca"},
    {"a partir de ahora", "desde ahora"},
    {{"recuerda que ", false},
     {"recuerda: ", false},
     {"acuérdate de que ", false},
     {"ten en cuenta que ", false},
     {"no olvides que ", false},
     {"ten presente que ", false},
     {"recuerda ", true},
     {"no olvides ", true}},
    // forget
    {"olvida eso", "olvida que", "olvida lo que dije sobre"},
    // forget_suffix
    {"ya no aplica", "ya no vale", "ya no se aplica"}};

const PhraseTable kItalian = {
    "it",
    false,
    {"sempre", "mai", "ogni volta che", "d'ora in poi", "da ora in poi", "in questo progetto", "di default", "ovunque",
     "in nessun caso", "in futuro", "from-then-on", "ogni", "tutti i"},
    {"adesso", "ora", "per ora", "questa volta", "oggi", "domani", "ieri", "questo file", "questa funzione",
     "questa riga", "qui", "subito", "lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica",
     "questa settimana", "questa chat", "questa conversazione", "opzione a", "opzione b", "opzione 1", "opzione 2"},
    {"perché", "come ", "quando", "dove", "quale", "puoi", "posso", "chi ", "cosa "},
    {"e se", "forse", "immagina", "supponiamo"},
    {"dice che", "secondo", "ha detto", "ha scritto"},
    {"io ", "mio ", "lui ", "lei ", "ieri"},
    {"voglio che", "vorrei", "preferisco", "pretendo"},
    {"deve", "devi", "devono", "non usare", "usa", "usare", "scrivi", "scrivere", "evita", "evitare", "mantieni",
     "mantenere", "bisogna", "cancellare", "modificare", "sempre", "mai"},
    {"abbiamo deciso", "abbiamo scelto", "abbiamo concordato", "siamo passati a", "decisione:"},
    {"traduci", "descrivi", "spiega", "riassumi", "scrivi un", "scrivi una", "dammi", "mostrami"},
    {"per favore ", "e ", "ok, "},
    {"non ha funzionato", "non funziona", "è fallito", "provato", "vicolo cieco"},
    {", ok?", ", va bene?", ", d'accordo?", ", giusto?"},
    {"noi ", "usiamo ", "nostro ", "in questo progetto"},
    {"usiamo", "usare", "preferiamo", "seguiamo", "scrivere", "mantenere", "nominare", "testare"},
    {"non ", "invece di", "al posto di", "solo", "mai"},
    {"d'ora in poi", "da ora in poi"},
    {{"ricorda che ", false},
     {"ricorda: ", false},
     {"tieni presente che ", false},
     {"non dimenticare che ", false},
     {"ricordati che ", false},
     {"ricordati di ", true},
     {"ricorda di ", true},
     {"non dimenticare di ", true}},
    // forget
    {"dimentica che", "dimentica questo", "dimentica quello che ho detto su"},
    // forget_suffix
    {"non vale più", "non si applica più", "non è più valido"}};

}  // namespace

const std::vector<const PhraseTable*>& phrase_tables() {
    static const std::vector<const PhraseTable*> kTables = {&kEnglish, &kGerman, &kFrench, &kSpanish, &kItalian};
    return kTables;
}

}  // namespace tona::context
