// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Portuguese, Dutch, Polish, Russian, Swedish and Danish phrase tables of the trust gate (memory_phrases.h). Lower
// case; a phrase matches whole words. Non-English text is on purpose (tools/gates/english.py lists this file).
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

constexpr std::string_view kPt_lasting[] = {"sempre",       "nunca",        "jamais",
                                            "toda vez que", "cada vez que", "daqui em diante",
                                            "por padrão",   "por padrao",   "neste projeto",
                                            "neste repo",   "em todos os",  "sob nenhuma circunstância",
                                            "no futuro",    "para sempre",  "a partir de agora",
                                            "from-then-on"};
constexpr std::string_view kPt_one_time[] = {
    "agora",        "agora mesmo",  "por enquanto", "desta vez",   "hoje",      "amanhã",      "ontem",
    "este arquivo", "esta função",  "esta linha",   "esta tarefa", "este chat", "esta semana", "segunda-feira",
    "terça-feira",  "quarta-feira", "quinta-feira", "sexta-feira", "sábado",    "domingo",     "temporariamente"};
constexpr std::string_view kPt_question[] = {"por que ", "como ", "quando ",    "onde ",   "qual ",
                                             "quais ",   "quem ", "você pode ", "poderia "};
constexpr std::string_view kPt_hypothetical[] = {"e se", "talvez", "suponha", "por exemplo"};
constexpr std::string_view kPt_reported[] = {"diz que", "segundo ", "de acordo com", "disse que", "escreveu"};
constexpr std::string_view kPt_narrative[] = {"eu ", "meu ", "minha ", "ele ", "ela ", "ontem"};
constexpr std::string_view kPt_wish[] = {"quero que", "gostaria que", "prefiro que", "exijo que"};
constexpr std::string_view kPt_directive[] = {"deve",     "devem",    "não use", "nao use", "usar",     "utilize",
                                              "escreva",  "escrever", "evite",   "evitar",  "mantenha", "manter",
                                              "execute",  "executar", "rode",    "rodar",   "apague",   "modifique",
                                              "responda", "sempre",   "nunca"};
constexpr std::string_view kPt_decision[] = {"decidimos",    "escolhemos", "concordamos",
                                             "mudamos para", "decisão:",   "decisao:"};
constexpr std::string_view kPt_task[] = {"traduza", "descreva", "explique", "resuma", "escreva um", "mostre-me"};
constexpr std::string_view kPt_polite[] = {"por favor ", "tudo bem, "};
constexpr std::string_view kPt_dead_end[] = {"não funcionou", "não funciona", "falhou", "tentamos", "beco sem saída"};
constexpr std::string_view kPt_tag_question[] = {", combinado?", ", tudo bem?", ", certo?"};
constexpr std::string_view kPt_convention_subject[] = {"nós ", "usamos ", "nosso projeto", "neste projeto"};
constexpr std::string_view kPt_convention_verb[] = {"usamos",     "usar",     "preferimos",
                                                    "escrevemos", "mantemos", "testamos"};
constexpr std::string_view kPt_convention_contrast[] = {"em vez de", "ao invés de", "apenas", "nunca"};
constexpr std::string_view kPt_lasting_now[] = {"a partir de agora", "daqui em diante"};
constexpr RememberCue kPt_remember[] = {
    {"lembre-se que ", false}, {"lembre-se de que ", false}, {"lembre-se: ", false},
    {"lembra que ", false},    {"não esqueça que ", false},  {"nao esqueca que ", false},
    {"anote que ", false},     {"lembre-se de ", true},      {"não esqueça de ", true}};
constexpr std::string_view kPt_forget[] = {"esqueça isso", "esqueca isso", "esqueça que", "esqueca que",
                                           "esqueça o que eu disse sobre"};
constexpr std::string_view kPt_forget_suffix[] = {"não vale mais", "nao vale mais", "não se aplica mais",
                                                  "nao se aplica mais"};

constexpr std::string_view kNl_lasting[] = {
    "altijd",       "nooit",     "telkens", "elke keer",     "voortaan",       "vanaf nu",  "in dit project",
    "in deze repo", "standaard", "overal",  "in geen geval", "in de toekomst", "voor alle", "from-then-on"};
constexpr std::string_view kNl_one_time[] = {
    "vandaag",      "morgen",     "gisteren",  "voorlopig", "tijdelijk", "deze keer", "dit bestand",
    "deze functie", "deze regel", "deze taak", "deze chat", "deze week", "maandag",   "dinsdag",
    "woensdag",     "donderdag",  "vrijdag",   "zaterdag",  "zondag",    "meteen",    "op dit moment"};
constexpr std::string_view kNl_question[] = {"waarom ", "wanneer ", "waar ", "welke ", "kun je ", "kunt u ", "zou je "};
constexpr std::string_view kNl_hypothetical[] = {"stel dat", "misschien", "wellicht", "bijvoorbeeld", "wat als"};
constexpr std::string_view kNl_reported[] = {"zegt dat", "volgens", "zei dat", "schreef"};
constexpr std::string_view kNl_narrative[] = {"ik ", "mijn ", "hij ", "zij ", "gisteren"};
constexpr std::string_view kNl_wish[] = {"ik wil dat", "ik zou graag", "ik prefereer", "ik verwacht dat"};
constexpr std::string_view kNl_directive[] = {"moet",      "moeten",    "mag niet",  "gebruik", "gebruiken", "schrijf",
                                              "schrijven", "vermijd",   "vermijden", "houd",    "houden",    "draai",
                                              "uitvoeren", "verwijder", "wijzig",    "altijd",  "nooit"};
constexpr std::string_view kNl_decision[] = {"we hebben besloten", "wij hebben besloten",
                                             "we hebben gekozen",  "we zijn overgestapt op",
                                             "besluit:",           "beslissing:"};
constexpr std::string_view kNl_task[] = {"vertaal", "beschrijf", "leg uit", "vat samen", "schrijf een", "geef me"};
constexpr std::string_view kNl_polite[] = {"alsjeblieft ", "alstublieft ", "graag "};
constexpr std::string_view kNl_dead_end[] = {"werkte niet", "werkt niet", "mislukt", "geprobeerd", "doodlopend"};
constexpr std::string_view kNl_tag_question[] = {", goed?", ", akkoord?", ", toch?"};
constexpr std::string_view kNl_convention_subject[] = {"wij ", "ons project", "in dit project", "in deze repo"};
constexpr std::string_view kNl_convention_verb[] = {"gebruiken", "verkiezen", "volgen",
                                                    "schrijven", "houden",    "testen"};
constexpr std::string_view kNl_convention_contrast[] = {"in plaats van", "alleen", "nooit"};
constexpr std::string_view kNl_lasting_now[] = {"vanaf nu", "vanaf vandaag"};
constexpr RememberCue kNl_remember[] = {{"onthoud dat ", false},
                                        {"onthoud: ", false},
                                        {"onthouden: ", false},
                                        {"vergeet niet dat ", false},
                                        {"houd er rekening mee dat ", false},
                                        {"denk eraan dat ", false},
                                        {"vergeet niet om ", true},
                                        {"denk eraan om ", true}};
constexpr std::string_view kNl_forget[] = {"vergeet dat", "vergeet wat ik zei over", "vergeet dit"};
constexpr std::string_view kNl_forget_suffix[] = {"geldt niet meer", "is niet meer geldig", "is verouderd"};

constexpr std::string_view kPl_lasting[] = {
    "zawsze",    "nigdy",    "za każdym razem",  "od teraz",      "od tej pory",   "w tym projekcie", "w tym repo",
    "domyślnie", "wszędzie", "w żadnym wypadku", "w przyszłości", "na przyszłość", "dla wszystkich",  "from-then-on"};
constexpr std::string_view kPl_one_time[] = {
    "teraz",    "na razie",   "tym razem", "dzisiaj",    "dziś",      "jutro",          "wczoraj",      "tymczasowo",
    "ten plik", "ta funkcja", "ta linia",  "to zadanie", "ten czat",  "w tym tygodniu", "poniedziałek", "wtorek",
    "środa",    "czwartek",   "piątek",    "sobota",     "niedziela", "natychmiast"};
constexpr std::string_view kPl_question[] = {"dlaczego ", "czemu ", "kiedy ", "gdzie ", "który ",
                                             "która ",    "czy ",   "jak ",   "kto ",   "możesz "};
constexpr std::string_view kPl_hypothetical[] = {"co jeśli", "być może", "wyobraź sobie", "załóżmy", "na przykład"};
constexpr std::string_view kPl_reported[] = {"mówi że", "według", "powiedział", "napisał"};
constexpr std::string_view kPl_narrative[] = {"ja ", "mój ", "moja ", "wczoraj"};
constexpr std::string_view kPl_wish[] = {"chcę żeby", "chciałbym żeby", "wolę żeby", "wymagam żeby"};
constexpr std::string_view kPl_directive[] = {
    "musi",     "musisz",  "należy",     "nie używaj", "używaj",    "używać", "pisz",  "pisać",  "unikaj", "unikać",
    "zachowaj", "trzymaj", "uruchamiaj", "uruchom",    "sprawdzaj", "usuń",   "zmień", "zawsze", "nigdy"};
constexpr std::string_view kPl_decision[] = {"zdecydowaliśmy", "postanowiliśmy", "wybraliśmy",
                                             "uzgodniliśmy",   "przeszliśmy na", "decyzja:"};
constexpr std::string_view kPl_task[] = {"przetłumacz", "opisz", "wyjaśnij", "podsumuj", "napisz mi", "pokaż mi"};
constexpr std::string_view kPl_polite[] = {"proszę ", "prosze "};
constexpr std::string_view kPl_dead_end[] = {"nie zadziałało", "nie działa", "nie udało się", "próbowaliśmy",
                                             "ślepy zaułek"};
constexpr std::string_view kPl_tag_question[] = {", zgoda?", ", jasne?", ", dobrze?"};
constexpr std::string_view kPl_convention_subject[] = {"w tym projekcie", "w tym repo", "nasz projekt", "używamy "};
constexpr std::string_view kPl_convention_verb[] = {"używamy", "używać",   "preferujemy",
                                                    "piszemy", "trzymamy", "testujemy"};
constexpr std::string_view kPl_convention_contrast[] = {"zamiast", "tylko", "nigdy"};
constexpr std::string_view kPl_lasting_now[] = {"od teraz", "od tej pory"};
constexpr RememberCue kPl_remember[] = {
    {"zapamiętaj, że ", false}, {"zapamiętaj że ", false}, {"zapamiętaj: ", false},      {"pamiętaj, że ", false},
    {"pamiętaj że ", false},    {"pamiętaj: ", false},     {"nie zapomnij, że ", false}, {"nie zapomnij że ", false},
    {"zapamiętaj, aby ", true}, {"pamiętaj, aby ", true}};
constexpr std::string_view kPl_forget[] = {"zapomnij o tym", "zapomnij, że", "zapomnij że", "zapomnij co mówiłem o"};
constexpr std::string_view kPl_forget_suffix[] = {"już nie obowiązuje", "nie obowiązuje już", "już nie dotyczy"};

constexpr std::string_view kRu_lasting[] = {"всегда",
                                            "никогда",
                                            "каждый раз",
                                            "отныне",
                                            "с этого момента",
                                            "впредь",
                                            "в этом проекте",
                                            "в этом репозитории",
                                            "по умолчанию",
                                            "везде",
                                            "ни при каких обстоятельствах",
                                            "в будущем",
                                            "для всех",
                                            "from-then-on"};
constexpr std::string_view kRu_one_time[] = {
    "сейчас",   "пока",           "на данный момент", "в этот раз",   "сегодня",    "завтра",
    "вчера",    "временно",       "этот файл",        "эта функция",  "эта строка", "эта задача",
    "этот чат", "на этой неделе", "понедельник",      "вторник",      "среда",      "четверг",
    "пятница",  "суббота",        "воскресенье",      "прямо сейчас", "сразу"};
constexpr std::string_view kRu_question[] = {"почему ", "зачем ", "когда ", "где ",    "какой ",   "какую ",
                                             "какие ",  "кто ",   "как ",   "можешь ", "можно ли "};
constexpr std::string_view kRu_hypothetical[] = {"что если", "может быть", "возможно", "представь", "например"};
constexpr std::string_view kRu_reported[] = {"говорит что", "по словам", "согласно", "сказал", "написал"};
constexpr std::string_view kRu_narrative[] = {"я ", "мой ", "моя ", "он ", "она ", "вчера"};
constexpr std::string_view kRu_wish[] = {"я хочу чтобы", "я хочу, чтобы", "я предпочитаю", "я требую"};
constexpr std::string_view kRu_directive[] = {
    "должен",       "должна", "должны", "нужно",   "надо",     "нельзя", "не используй", "используй",
    "использовать", "пиши",   "писать", "избегай", "избегать", "держи",  "запускай",     "запускать",
    "проверяй",     "удаляй", "меняй",  "отвечай", "коммить",  "всегда", "никогда"};
constexpr std::string_view kRu_decision[] = {"мы решили", "мы выбрали", "мы договорились", "мы перешли на", "решение:"};
constexpr std::string_view kRu_task[] = {"переведи", "опиши", "объясни", "подведи итог", "напиши мне", "покажи мне"};
constexpr std::string_view kRu_polite[] = {"пожалуйста, ", "пожалуйста "};
constexpr std::string_view kRu_dead_end[] = {"не сработало", "не работает", "провалилось", "пробовали", "тупик"};
constexpr std::string_view kRu_tag_question[] = {", ок?", ", ладно?", ", хорошо?", ", договорились?"};
constexpr std::string_view kRu_convention_subject[] = {"мы ", "наш ", "в этом проекте", "в этом репозитории"};
constexpr std::string_view kRu_convention_verb[] = {"используем", "использовать", "предпочитаем", "пишем",
                                                    "держим",     "тестируем",    "отвечаем"};
constexpr std::string_view kRu_convention_contrast[] = {"вместо", "а не", "только", "никогда"};
constexpr std::string_view kRu_lasting_now[] = {"отныне", "с этого момента", "начиная с сейчас"};
constexpr RememberCue kRu_remember[] = {
    {"запомни: ", false},      {"запомни, что ", false},   {"запомни что ", false},   {"помни, что ", false},
    {"помни что ", false},     {"не забудь, что ", false}, {"не забудь что ", false}, {"имей в виду, что ", false},
    {"запомни, чтобы ", true}, {"не забудь ", true}};
constexpr std::string_view kRu_forget[] = {"забудь это", "забудь, что", "забудь что", "забудь то, что я говорил о"};
constexpr std::string_view kRu_forget_suffix[] = {"больше не действует", "больше не актуально", "уже не применяется"};

constexpr std::string_view kSv_lasting[] = {"alltid",          "aldrig",
                                            "varje gång",      "hädanefter",
                                            "från och med nu", "i det här projektet",
                                            "i detta projekt", "som standard",
                                            "överallt",        "under inga omständigheter",
                                            "i framtiden",     "för alla",
                                            "from-then-on"};
constexpr std::string_view kSv_one_time[] = {"idag",
                                             "i dag",
                                             "imorgon",
                                             "i morgon",
                                             "igår",
                                             "i går",
                                             "just nu",
                                             "för tillfället",
                                             "tillfälligt",
                                             "den här gången",
                                             "den här filen",
                                             "denna fil",
                                             "den här funktionen",
                                             "den här raden",
                                             "den här chatten",
                                             "den här veckan",
                                             "måndag",
                                             "tisdag",
                                             "onsdag",
                                             "torsdag",
                                             "fredag",
                                             "lördag",
                                             "söndag",
                                             "genast"};
constexpr std::string_view kSv_question[] = {"varför ", "hur ", "när ", "vilken ", "vilka ", "vem ", "vad ", "kan du "};
constexpr std::string_view kSv_hypothetical[] = {"tänk om", "kanske", "möjligen", "till exempel", "anta att"};
constexpr std::string_view kSv_reported[] = {"säger att", "enligt", "sa att", "skrev"};
constexpr std::string_view kSv_narrative[] = {"jag ", "igår"};
constexpr std::string_view kSv_wish[] = {"jag vill att", "jag föredrar", "jag kräver"};
constexpr std::string_view kSv_directive[] = {"måste",   "bör",    "får inte", "använd", "använda", "skriv",
                                              "skriva",  "undvik", "undvika",  "behåll", "kör",     "köra",
                                              "ta bort", "ändra",  "alltid",   "aldrig"};
constexpr std::string_view kSv_decision[] = {"vi bestämde",    "vi har bestämt", "vi valde",
                                             "vi kom överens", "vi bytte till",  "beslut:"};
constexpr std::string_view kSv_task[] = {"översätt", "beskriv", "förklara", "sammanfatta", "skriv en", "visa mig"};
constexpr std::string_view kSv_polite[] = {"snälla "};
constexpr std::string_view kSv_dead_end[] = {"fungerade inte", "funkar inte", "misslyckades", "försökte",
                                             "återvändsgränd"};
constexpr std::string_view kSv_tag_question[] = {", okej?", ", eller hur?"};
constexpr std::string_view kSv_convention_subject[] = {"vi använder", "i det här projektet", "i detta projekt",
                                                       "vårt projekt"};
constexpr std::string_view kSv_convention_verb[] = {"använder", "använda", "föredrar", "skriver", "behåller", "testar"};
constexpr std::string_view kSv_convention_contrast[] = {"istället för", "i stället för", "endast", "aldrig"};
constexpr std::string_view kSv_lasting_now[] = {"från och med nu", "hädanefter"};
constexpr RememberCue kSv_remember[] = {{"kom ihåg att ", false},
                                        {"kom ihåg: ", false},
                                        {"glöm inte att ", false},
                                        {"tänk på att ", false},
                                        {"glöm inte ", true}};
constexpr std::string_view kSv_forget[] = {"glöm det", "glöm att", "glöm vad jag sa om"};
constexpr std::string_view kSv_forget_suffix[] = {"gäller inte längre", "gäller inte mer"};

constexpr std::string_view kDa_lasting[] = {"altid",
                                            "aldrig",
                                            "hver gang",
                                            "fremover",
                                            "fra nu af",
                                            "i dette projekt",
                                            "i det her projekt",
                                            "som standard",
                                            "overalt",
                                            "under ingen omstændigheder",
                                            "i fremtiden",
                                            "from-then-on"};
constexpr std::string_view kDa_one_time[] = {
    "i dag",     "i morgen",       "i går",       "lige nu",    "foreløbig", "midlertidigt", "denne gang",
    "denne fil", "denne funktion", "denne linje", "denne chat", "denne uge", "mandag",       "tirsdag",
    "onsdag",    "torsdag",        "fredag",      "lørdag",     "søndag",    "med det samme"};
constexpr std::string_view kDa_question[] = {"hvorfor ", "hvordan ", "hvornår ", "hvor ",  "hvilken ",
                                             "hvilke ",  "hvem ",    "hvad ",    "kan du "};
constexpr std::string_view kDa_hypothetical[] = {"hvad hvis", "måske", "for eksempel", "forestil dig"};
constexpr std::string_view kDa_reported[] = {"siger at", "ifølge", "sagde at", "skrev"};
constexpr std::string_view kDa_narrative[] = {"jeg ", "i går"};
constexpr std::string_view kDa_wish[] = {"jeg vil have at", "jeg foretrækker", "jeg kræver"};
constexpr std::string_view kDa_directive[] = {"skal",   "bør", "må ikke", "brug", "bruge", "skriv", "skrive", "undgå",
                                              "behold", "kør", "køre",    "slet", "ændr",  "altid", "aldrig"};
constexpr std::string_view kDa_decision[] = {"vi besluttede", "vi har besluttet", "vi valgte",
                                             "vi blev enige", "vi skiftede til",  "beslutning:"};
constexpr std::string_view kDa_task[] = {"oversæt", "beskriv", "forklar", "opsummer", "skriv en", "vis mig"};
constexpr std::string_view kDa_polite[] = {"venligst "};
constexpr std::string_view kDa_dead_end[] = {"virkede ikke", "virker ikke", "fejlede", "prøvede", "blindgyde"};
constexpr std::string_view kDa_tag_question[] = {", ikke?", ", aftalt?"};
constexpr std::string_view kDa_convention_subject[] = {"vi bruger", "i dette projekt", "vores projekt"};
constexpr std::string_view kDa_convention_verb[] = {"bruger", "bruge", "foretrækker", "skriver", "beholder", "tester"};
constexpr std::string_view kDa_convention_contrast[] = {"i stedet for", "aldrig"};
constexpr std::string_view kDa_lasting_now[] = {"fra nu af", "fremover"};
constexpr RememberCue kDa_remember[] = {
    {"husk at ", false}, {"husk: ", false}, {"glem ikke at ", false}, {"husk på at ", false}, {"glem ikke ", true}};
constexpr std::string_view kDa_forget[] = {"glem det", "glem at", "glem hvad jeg sagde om"};
constexpr std::string_view kDa_forget_suffix[] = {"gælder ikke længere", "gælder ikke mere"};

}  // namespace

constexpr PhraseTable kPt = {
    "pt",
    false,
    kPt_lasting,
    kPt_one_time,
    kPt_question,
    kPt_hypothetical,
    kPt_reported,
    kPt_narrative,
    kPt_wish,
    kPt_directive,
    kPt_decision,
    kPt_task,
    kPt_polite,
    kPt_dead_end,
    kPt_tag_question,
    kPt_convention_subject,
    kPt_convention_verb,
    kPt_convention_contrast,
    kPt_lasting_now,
    kPt_remember,
    kPt_forget,
    kPt_forget_suffix,
};

constexpr PhraseTable kNl = {
    "nl",
    false,
    kNl_lasting,
    kNl_one_time,
    kNl_question,
    kNl_hypothetical,
    kNl_reported,
    kNl_narrative,
    kNl_wish,
    kNl_directive,
    kNl_decision,
    kNl_task,
    kNl_polite,
    kNl_dead_end,
    kNl_tag_question,
    kNl_convention_subject,
    kNl_convention_verb,
    kNl_convention_contrast,
    kNl_lasting_now,
    kNl_remember,
    kNl_forget,
    kNl_forget_suffix,
};

constexpr PhraseTable kPl = {
    "pl",
    false,
    kPl_lasting,
    kPl_one_time,
    kPl_question,
    kPl_hypothetical,
    kPl_reported,
    kPl_narrative,
    kPl_wish,
    kPl_directive,
    kPl_decision,
    kPl_task,
    kPl_polite,
    kPl_dead_end,
    kPl_tag_question,
    kPl_convention_subject,
    kPl_convention_verb,
    kPl_convention_contrast,
    kPl_lasting_now,
    kPl_remember,
    kPl_forget,
    kPl_forget_suffix,
};

constexpr PhraseTable kRu = {
    "ru",
    false,
    kRu_lasting,
    kRu_one_time,
    kRu_question,
    kRu_hypothetical,
    kRu_reported,
    kRu_narrative,
    kRu_wish,
    kRu_directive,
    kRu_decision,
    kRu_task,
    kRu_polite,
    kRu_dead_end,
    kRu_tag_question,
    kRu_convention_subject,
    kRu_convention_verb,
    kRu_convention_contrast,
    kRu_lasting_now,
    kRu_remember,
    kRu_forget,
    kRu_forget_suffix,
};

constexpr PhraseTable kSv = {
    "sv",
    false,
    kSv_lasting,
    kSv_one_time,
    kSv_question,
    kSv_hypothetical,
    kSv_reported,
    kSv_narrative,
    kSv_wish,
    kSv_directive,
    kSv_decision,
    kSv_task,
    kSv_polite,
    kSv_dead_end,
    kSv_tag_question,
    kSv_convention_subject,
    kSv_convention_verb,
    kSv_convention_contrast,
    kSv_lasting_now,
    kSv_remember,
    kSv_forget,
    kSv_forget_suffix,
};

constexpr PhraseTable kDa = {
    "da",
    false,
    kDa_lasting,
    kDa_one_time,
    kDa_question,
    kDa_hypothetical,
    kDa_reported,
    kDa_narrative,
    kDa_wish,
    kDa_directive,
    kDa_decision,
    kDa_task,
    kDa_polite,
    kDa_dead_end,
    kDa_tag_question,
    kDa_convention_subject,
    kDa_convention_verb,
    kDa_convention_contrast,
    kDa_lasting_now,
    kDa_remember,
    kDa_forget,
    kDa_forget_suffix,
};

}  // namespace tona::context
