// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Norwegian, Turkish, Japanese, Chinese and Korean phrase tables of the trust gate (memory_phrases.h). Lower case;
// non-English text is on purpose (tools/gates/english.py lists this file).
#include "context/memory/memory_phrases.h"

namespace tona::context {

namespace {

constexpr std::string_view kNo_lasting[] = {"alltid",
                                            "aldri",
                                            "hver gang",
                                            "fremover",
                                            "framover",
                                            "fra nå av",
                                            "i dette prosjektet",
                                            "som standard",
                                            "overalt",
                                            "under ingen omstendigheter",
                                            "i fremtiden",
                                            "from-then-on"};
constexpr std::string_view kNo_one_time[] = {
    "i dag",       "i morgen",         "i går",        "akkurat nå",    "foreløpig",  "midlertidig", "denne gangen",
    "denne filen", "denne funksjonen", "denne linjen", "denne chatten", "denne uken", "mandag",      "tirsdag",
    "onsdag",      "torsdag",          "fredag",       "lørdag",        "søndag",     "med en gang"};
constexpr std::string_view kNo_question[] = {"hvorfor ", "hvordan ", "når ", "hvor ",  "hvilken ",
                                             "hvilke ",  "hvem ",    "hva ", "kan du "};
constexpr std::string_view kNo_hypothetical[] = {"hva om", "kanskje", "for eksempel", "tenk om"};
constexpr std::string_view kNo_reported[] = {"sier at", "ifølge", "sa at", "skrev"};
constexpr std::string_view kNo_narrative[] = {"jeg ", "i går"};
constexpr std::string_view kNo_wish[] = {"jeg vil at", "jeg foretrekker", "jeg krever"};
constexpr std::string_view kNo_directive[] = {"må",    "bør",    "må ikke", "bruk",   "bruke",
                                              "skriv", "skrive", "unngå",   "behold", "kjør",
                                              "kjøre", "slett",  "endre",   "alltid", "aldri"};
constexpr std::string_view kNo_decision[] = {"vi bestemte",  "vi har bestemt", "vi valgte",
                                             "vi ble enige", "vi byttet til",  "beslutning:"};
constexpr std::string_view kNo_task[] = {"oversett", "beskriv", "forklar", "oppsummer", "skriv en", "vis meg"};
constexpr std::string_view kNo_polite[] = {"vennligst "};
constexpr std::string_view kNo_dead_end[] = {"fungerte ikke", "fungerer ikke", "feilet", "prøvde", "blindvei"};
constexpr std::string_view kNo_tag_question[] = {", greit?", ", avtale?"};
constexpr std::string_view kNo_convention_subject[] = {"vi bruker", "i dette prosjektet", "vårt prosjekt"};
constexpr std::string_view kNo_convention_verb[] = {"bruker", "bruke", "foretrekker", "skriver", "beholder", "tester"};
constexpr std::string_view kNo_convention_contrast[] = {"i stedet for", "aldri"};
constexpr std::string_view kNo_lasting_now[] = {"fra nå av", "fremover", "framover"};
constexpr RememberCue kNo_remember[] = {{"husk at ", false},    {"husk: ", false},      {"ikke glem at ", false},
                                        {"husk på at ", false}, {"ikke glem å ", true}, {"husk å ", true}};
constexpr std::string_view kNo_forget[] = {"glem det", "glem at", "glem det jeg sa om"};
constexpr std::string_view kNo_forget_suffix[] = {"gjelder ikke lenger", "gjelder ikke mer"};

constexpr std::string_view kTr_lasting[] = {"her zaman",         "daima",        "asla",       "hiçbir zaman",
                                            "her seferinde",     "bundan sonra", "bu projede", "bu repoda",
                                            "varsayılan olarak", "her yerde",    "kesinlikle", "gelecekte",
                                            "from-then-on"};
constexpr std::string_view kTr_one_time[] = {
    "şimdi",         "şu an",    "şu anda",      "bu sefer", "bu kez",    "bugün",       "yarın",    "dün",
    "geçici olarak", "bu dosya", "bu fonksiyon", "bu satır", "bu görev",  "bu sohbette", "bu hafta", "pazartesi",
    "salı",          "çarşamba", "perşembe",     "cuma",     "cumartesi", "pazar",       "hemen"};
constexpr std::string_view kTr_question[] = {"neden ",    "niye ",   "niçin ", "nasıl ",
                                             "ne zaman ", "nerede ", "hangi ", "kim "};
constexpr std::string_view kTr_hypothetical[] = {"ya şöyle", "belki", "örneğin", "diyelim ki", "varsayalım"};
constexpr std::string_view kTr_reported[] = {"diyor ki", "göre", "dedi", "yazdı"};
constexpr std::string_view kTr_narrative[] = {"benim ", "dün"};
constexpr std::string_view kTr_wish[] = {"istiyorum ki", "tercih ederim", "bekliyorum"};
constexpr std::string_view kTr_directive[] = {
    "kullan",    "kullanma",   "kullanmalı", "kullanın", "kullanmayın", "yaz",   "yazma",      "yazın",
    "çalıştır",  "çalıştırın", "kaçın",      "kaçının",  "tut",         "silme", "değiştirme", "gerekir",
    "gerekiyor", "zorunlu",    "olmalı",     "olmamalı", "her zaman",   "asla"};
constexpr std::string_view kTr_decision[] = {"karar verdik", "seçtik", "anlaştık", "geçtik", "karar:"};
constexpr std::string_view kTr_task[] = {"çevir", "açıkla", "özetle", "anlat", "bana göster", "bana ver"};
constexpr std::string_view kTr_polite[] = {"lütfen ", "lutfen "};
constexpr std::string_view kTr_dead_end[] = {"çalışmadı", "işe yaramadı", "başarısız oldu", "denedik", "çıkmaz sokak"};
constexpr std::string_view kTr_tag_question[] = {", tamam mı?", ", anlaştık mı?"};
constexpr std::string_view kTr_convention_subject[] = {"bu projede", "bu repoda", "biz "};
constexpr std::string_view kTr_convention_verb[] = {"kullanıyoruz", "kullanırız", "tercih ediyoruz", "yazıyoruz",
                                                    "test ediyoruz"};
constexpr std::string_view kTr_convention_contrast[] = {"yerine", "sadece", "asla"};
constexpr std::string_view kTr_lasting_now[] = {"bundan sonra", "bundan böyle"};
constexpr RememberCue kTr_remember[] = {{"unutma: ", false},      {"unutma, ", false},      {"unutmayın: ", false},
                                        {"hatırla: ", false},     {"aklında tut: ", false}, {"şunu unutma: ", false},
                                        {"şunu unutma, ", false}, {"unutma ", true}};
constexpr std::string_view kTr_forget[] = {"bunu unut", "şunu unut", "unut bunu", "söylediğimi unut"};
constexpr std::string_view kTr_forget_suffix[] = {"artık geçerli değil", "artık uygulanmıyor"};

constexpr std::string_view kJa_lasting[] = {"いつも",
                                            "常に",
                                            "毎回",
                                            "決して",
                                            "絶対に",
                                            "今後は",
                                            "これから",
                                            "このプロジェクトでは",
                                            "このプロジェクト",
                                            "このリポジトリでは",
                                            "デフォルトで",
                                            "原則として",
                                            "今後",
                                            "from-then-on"};
constexpr std::string_view kJa_one_time[] = {
    "今だけ",     "今は",         "今回は",   "今回",   "今日",       "明日",         "昨日",  "一時的に",
    "とりあえず", "このファイル", "この関数", "この行", "このタスク", "このチャット", "今週",  "月曜日",
    "火曜日",     "水曜日",       "木曜日",   "金曜日", "土曜日",     "日曜日",       "今すぐ"};
constexpr std::string_view kJa_question[] = {"なぜ",   "どうして",   "いつから", "いつまで", "いつですか", "どこで",
                                             "どこに", "どこですか", "どれが",   "どの",     "誰が",       "何ですか"};
constexpr std::string_view kJa_hypothetical[] = {"もし", "たぶん", "おそらく", "例えば", "仮に"};
constexpr std::string_view kJa_reported[] = {"によると", "と書いてある", "と言っていた"};
constexpr std::string_view kJa_narrative[] = {"私は", "昨日"};
constexpr std::string_view kJa_wish[] = {"してほしい", "していただきたい", "を望む", "を優先して"};
constexpr std::string_view kJa_directive[] = {"すること", "してください", "して", "しないで", "しないこと", "禁止",
                                              "使う",     "使って",       "使用", "実行",     "書く",       "書いて",
                                              "避ける",   "避けて",       "保つ", "保って",   "確認",       "コミット",
                                              "プッシュ", "削除",         "変更", "答えて",   "必須",       "べき"};
constexpr std::string_view kJa_decision[] = {"決めました",   "決定しました", "選びました", "合意しました",
                                             "移行しました", "決定：",       "決定:"};
constexpr std::string_view kJa_task[] = {"翻訳して", "説明して", "要約して", "教えて", "見せて"};
constexpr std::string_view kJa_polite[] = {"お願い、", "すみませんが、"};
constexpr std::string_view kJa_dead_end[] = {"動かなかった", "うまくいかなかった", "失敗した", "試した", "行き詰まり"};
constexpr std::string_view kJa_tag_question[] = {"、いいですか？", "、いい？", "、ok？"};
constexpr std::string_view kJa_convention_subject[] = {"このプロジェクトでは", "このリポジトリでは", "私たちは"};
constexpr std::string_view kJa_convention_verb[] = {"使います", "使う", "書きます", "テストします", "保ちます"};
constexpr std::string_view kJa_convention_contrast[] = {"ではなく", "の代わりに", "のみ", "決して"};
constexpr std::string_view kJa_lasting_now[] = {"今後は", "これから", "今からは"};
constexpr RememberCue kJa_remember[] = {{"覚えておいて：", false}, {"覚えておいて:", false}, {"覚えておいて、", false},
                                        {"覚えておいて ", false},  {"覚えていて：", false},  {"覚えていて:", false},
                                        {"記憶して：", false},     {"記憶して:", false},     {"忘れないで：", false},
                                        {"忘れないで:", false},    {"忘れないで、", false},  {"メモして：", false},
                                        {"メモして:", false}};
constexpr std::string_view kJa_forget[] = {"忘れてください", "忘れて", "さっきのは忘れて"};
constexpr std::string_view kJa_forget_suffix[] = {"はもう不要", "はもう適用しない", "は廃止"};

constexpr std::string_view kZh_lasting[] = {
    "总是", "一直",         "始终",         "每次",         "永远", "绝不", "千万不要", "从现在起",    "以后",
    "今后", "在这个项目中", "在这个项目里", "在这个仓库中", "默认", "一律", "所有新",   "from-then-on"};
constexpr std::string_view kZh_one_time[] = {"现在",     "目前",   "暂时",     "临时",     "这次",   "今天",
                                             "明天",     "昨天",   "这个文件", "这个函数", "这一行", "这个任务",
                                             "这次对话", "这周",   "星期一",   "星期二",   "星期三", "星期四",
                                             "星期五",   "星期六", "星期日",   "马上",     "立刻"};
constexpr std::string_view kZh_question[] = {"为什么", "怎么", "什么时候", "哪里", "哪个", "哪些", "谁", "是否"};
constexpr std::string_view kZh_hypothetical[] = {"如果", "也许", "可能", "比如", "假设"};
constexpr std::string_view kZh_reported[] = {"文档说", "根据", "他说", "写道"};
constexpr std::string_view kZh_narrative[] = {"昨天"};
constexpr std::string_view kZh_wish[] = {"我希望你", "我想要", "我更喜欢"};
constexpr std::string_view kZh_directive[] = {"必须", "应该", "不要", "不能", "禁止",  "使用", "用",
                                              "运行", "执行", "写",   "避免", "保持",  "检查", "提交",
                                              "推送", "删除", "修改", "回答", "格式化"};
constexpr std::string_view kZh_decision[] = {"我们决定", "已决定", "我们选择", "我们同意",
                                             "我们改用", "决定：", "决定:"};
constexpr std::string_view kZh_task[] = {"翻译", "描述", "解释", "总结", "给我", "帮我写"};
constexpr std::string_view kZh_polite[] = {"请", "麻烦"};
constexpr std::string_view kZh_dead_end[] = {"没用", "行不通", "失败了", "试过了", "死胡同"};
constexpr std::string_view kZh_tag_question[] = {"，好吗？", "，行吗？", "，可以吗？"};
constexpr std::string_view kZh_convention_subject[] = {"在这个项目中", "在这个项目里", "我们"};
constexpr std::string_view kZh_convention_verb[] = {"使用", "偏好", "写", "保持", "测试"};
constexpr std::string_view kZh_convention_contrast[] = {"而不是", "不用", "只用", "绝不"};
constexpr std::string_view kZh_lasting_now[] = {"从现在起", "从现在开始"};
constexpr RememberCue kZh_remember[] = {{"记住：", false},   {"记住:", false},    {"记住，", false},
                                        {"记住 ", false},    {"请记住：", false}, {"请记住:", false},
                                        {"别忘了：", false}, {"别忘了:", false},  {"记下来：", false},
                                        {"记下来:", false},  {"牢记：", false},   {"牢记:", false}};
constexpr std::string_view kZh_forget[] = {"忘掉", "忘记", "忘了吧"};
constexpr std::string_view kZh_forget_suffix[] = {"不再适用", "已经过时", "不再有效"};

constexpr std::string_view kKo_lasting[] = {"항상",
                                            "절대",
                                            "절대로",
                                            "매번",
                                            "앞으로",
                                            "앞으로는",
                                            "지금부터",
                                            "이 프로젝트에서",
                                            "이 프로젝트에서는",
                                            "이 저장소에서",
                                            "기본적으로",
                                            "모든 새",
                                            "from-then-on"};
constexpr std::string_view kKo_one_time[] = {"지금",   "지금은",  "당장",    "이번만",  "이번에는", "오늘",
                                             "내일",   "어제",    "임시로",  "잠시",    "이 파일",  "이 함수",
                                             "이 줄",  "이 작업", "이 채팅", "이번 주", "월요일",   "화요일",
                                             "수요일", "목요일",  "금요일",  "토요일",  "일요일"};
constexpr std::string_view kKo_question[] = {"왜 ",     "어떻게 ", "언제 ", "어디 ", "어디서 ",
                                             "어디에 ", "어느 ",   "누가 ", "무엇"};
constexpr std::string_view kKo_hypothetical[] = {"만약", "아마", "예를 들어", "가정하면"};
constexpr std::string_view kKo_reported[] = {"문서에 따르면", "따르면", "말했다", "적혀"};
constexpr std::string_view kKo_narrative[] = {"나는 ", "저는 ", "어제"};
constexpr std::string_view kKo_wish[] = {"원합니다", "선호합니다", "바랍니다"};
constexpr std::string_view kKo_directive[] = {
    "사용하세요", "사용해", "사용할 것",  "실행하세요", "실행해",   "실행할 것", "작성하세요", "작성해",
    "유지하세요", "유지해", "피하세요",   "피해",       "마세요",   "말아",      "금지",       "해야 합니다",
    "해야 해요",  "하세요", "확인하세요", "커밋하세요", "푸시하지", "삭제하지"};
constexpr std::string_view kKo_decision[] = {"결정했습니다", "결정했어요",   "선택했습니다",
                                             "합의했습니다", "전환했습니다", "결정:"};
constexpr std::string_view kKo_task[] = {"번역해", "설명해", "요약해", "알려줘", "보여줘"};
constexpr std::string_view kKo_polite[] = {"제발 ", "부탁합니다 "};
constexpr std::string_view kKo_dead_end[] = {"작동하지 않았", "실패했", "시도했", "막혔"};
constexpr std::string_view kKo_tag_question[] = {", 알겠지?", ", 알겠죠?", ", 오케이?"};
constexpr std::string_view kKo_convention_subject[] = {"이 프로젝트에서", "이 프로젝트에서는", "우리는"};
constexpr std::string_view kKo_convention_verb[] = {"사용합니다", "사용해요", "작성합니다", "유지합니다",
                                                    "테스트합니다"};
constexpr std::string_view kKo_convention_contrast[] = {"대신", "아니라", "절대"};
constexpr std::string_view kKo_lasting_now[] = {"지금부터", "앞으로는"};
constexpr RememberCue kKo_remember[] = {
    {"기억해: ", false},     {"기억해:", false},  {"기억해줘: ", false}, {"기억해줘:", false}, {"기억하세요: ", false},
    {"기억하세요:", false},  {"기억해, ", false}, {"잊지 마: ", false},  {"잊지 마:", false},  {"잊지 마세요: ", false},
    {"잊지 마세요:", false}, {"메모해: ", false}, {"메모해:", false}};
constexpr std::string_view kKo_forget[] = {"잊어줘", "잊으세요", "잊어", "방금 말한 건 잊어"};
constexpr std::string_view kKo_forget_suffix[] = {"더 이상 적용되지 않", "더 이상 유효하지 않"};

}  // namespace

constexpr PhraseTable kNo = {
    "no",
    false,
    kNo_lasting,
    kNo_one_time,
    kNo_question,
    kNo_hypothetical,
    kNo_reported,
    kNo_narrative,
    kNo_wish,
    kNo_directive,
    kNo_decision,
    kNo_task,
    kNo_polite,
    kNo_dead_end,
    kNo_tag_question,
    kNo_convention_subject,
    kNo_convention_verb,
    kNo_convention_contrast,
    kNo_lasting_now,
    kNo_remember,
    kNo_forget,
    kNo_forget_suffix,
};

constexpr PhraseTable kTr = {
    "tr",
    false,
    kTr_lasting,
    kTr_one_time,
    kTr_question,
    kTr_hypothetical,
    kTr_reported,
    kTr_narrative,
    kTr_wish,
    kTr_directive,
    kTr_decision,
    kTr_task,
    kTr_polite,
    kTr_dead_end,
    kTr_tag_question,
    kTr_convention_subject,
    kTr_convention_verb,
    kTr_convention_contrast,
    kTr_lasting_now,
    kTr_remember,
    kTr_forget,
    kTr_forget_suffix,
};

constexpr PhraseTable kJa = {
    "ja",
    false,
    kJa_lasting,
    kJa_one_time,
    kJa_question,
    kJa_hypothetical,
    kJa_reported,
    kJa_narrative,
    kJa_wish,
    kJa_directive,
    kJa_decision,
    kJa_task,
    kJa_polite,
    kJa_dead_end,
    kJa_tag_question,
    kJa_convention_subject,
    kJa_convention_verb,
    kJa_convention_contrast,
    kJa_lasting_now,
    kJa_remember,
    kJa_forget,
    kJa_forget_suffix,
};

constexpr PhraseTable kZh = {
    "zh",
    false,
    kZh_lasting,
    kZh_one_time,
    kZh_question,
    kZh_hypothetical,
    kZh_reported,
    kZh_narrative,
    kZh_wish,
    kZh_directive,
    kZh_decision,
    kZh_task,
    kZh_polite,
    kZh_dead_end,
    kZh_tag_question,
    kZh_convention_subject,
    kZh_convention_verb,
    kZh_convention_contrast,
    kZh_lasting_now,
    kZh_remember,
    kZh_forget,
    kZh_forget_suffix,
};

constexpr PhraseTable kKo = {
    "ko",
    false,
    kKo_lasting,
    kKo_one_time,
    kKo_question,
    kKo_hypothetical,
    kKo_reported,
    kKo_narrative,
    kKo_wish,
    kKo_directive,
    kKo_decision,
    kKo_task,
    kKo_polite,
    kKo_dead_end,
    kKo_tag_question,
    kKo_convention_subject,
    kKo_convention_verb,
    kKo_convention_contrast,
    kKo_lasting_now,
    kKo_remember,
    kKo_forget,
    kKo_forget_suffix,
};

}  // namespace tona::context
