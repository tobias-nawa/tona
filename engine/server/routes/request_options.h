// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Per-request options derived from the parsed request and the environment
#pragma once

#include <string>

#include "models/chat/chat_format.h"
#include "server/api.h"
#include "server/job.h"

namespace tona::server {

// TONA_ROLE_EFFORT="subagent=low,auxiliary=low" replaces the request's effort level for these roles (main, subagent,
// auxiliary); without an entry the request's level applies
std::string role_effort(const std::string& role, const std::string& effort);

// Copies max tokens, sampling, thinking, effort, thinking budget and stop sequences of the request into the job.
// When `chat` is non-null, its default_sampling(q.thinking) supplies defaults if the request omits temperature.
void configure_job(Job& job, const Request& q, const ChatFormat* chat = nullptr);

// Room for the answer: thinking ends at max_tokens - min(2048, max_tokens / 4) at the latest, otherwise high effort on
// hard tasks thinks past Claude Code's limit (8,192) and no code arrives (research/measurements/2026-10-26-effort.md:
// 8 of 23 tasks above 8,000 thinking tokens). On by default (TONA_THINK_RESERVE=0 switches it off) the same room is
// kept when thinking is off in the request, the client gave max_tokens, and the model opens thinking itself (Inkling,
// `model_opens_think`); the budget counts from the model's own opening token.
void cap_think_budget(Job& job, int max_tokens, bool model_opens_think);

}  // namespace tona::server
