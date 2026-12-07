// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat_format.h"

#include <stdexcept>

#include "models/chat/chat_qwen3.h"
#include "models/chat/chat_qwen4.h"
#include "models/granite_docling/chat/chat_granite_docling.h"
#include "models/inkling/chat/chat_inkling.h"
#include "models/kolibri1/chat/chat_kolibri.h"
#include "models/ministral3/chat/chat_ministral3.h"
#include "models/nemotron_h/chat/chat_nemotron.h"

namespace tona::server {

std::string ChatFormat::forced_call(const std::string& name) const {
    return name.empty() ? "<tool_call>\n<function=" : "<tool_call>\n<function=" + name + ">\n";
}

const ChatFormat& chat_format(ChatFamily family) {
    static const Qwen3CoderFormat qwen3;
    static const NemotronFormat nemotron;
    static const Qwen3CoderFormat qwen35(false);
    static const Qwen4Format qwen4;
    static const InklingFormat inkling;
    static const KolibriFormat kolibri;
    static const Mistral3Format mistral3;
    static const GraniteDoclingFormat granite_docling;
    switch (family) {
        case ChatFamily::Qwen3Coder:
            return qwen3;
        case ChatFamily::Qwen35:
            return qwen35;
        case ChatFamily::Qwen4:
            return qwen4;
        case ChatFamily::Nemotron:
            return nemotron;
        case ChatFamily::Inkling:
            return inkling;
        case ChatFamily::Kolibri:
            return kolibri;
        case ChatFamily::Mistral3:
            return mistral3;
        case ChatFamily::GraniteDocling:
            return granite_docling;
    }
    throw std::logic_error("unhandled ChatFamily");
}

std::string render_chat(const ChatFormat& fmt, const std::vector<Message>& msgs, const json& tools, bool thinking,
                        const std::string& effort) {
    std::string s;
    for (const ChatPiece& p : fmt.render_pieces(msgs, tools, thinking, effort)) s += p.text;
    return s;
}

}  // namespace tona::server
