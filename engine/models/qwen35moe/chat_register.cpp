// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "models/chat/chat_format.h"
#include "models/chat/chat_qwen3.h"

namespace tona::server {

void register_chat_qwen35moe() {
    static const Qwen3CoderFormat qwen35(false);
    register_chat_format(ChatFamily::Qwen35, &qwen35);
}

}  // namespace tona::server
