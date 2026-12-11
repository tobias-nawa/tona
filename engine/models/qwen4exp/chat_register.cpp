// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat_format.h"
#include "models/chat/chat_qwen3.h"
#include "models/chat/chat_qwen4.h"

namespace tona::server {

void register_chat_qwen4exp() {
    static const Qwen3CoderFormat qwen3;
    static const Qwen4Format qwen4;
    register_chat_format(ChatFamily::Qwen3Coder, &qwen3);
    register_chat_format(ChatFamily::Qwen4, &qwen4);
}

}  // namespace tona::server
