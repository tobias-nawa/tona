// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The commands of commands_more.cpp, called by run_command
#pragma once

#include <string>
#include <vector>

#include "client/commands/commands.h"

namespace tona::client {

int run_use(std::vector<std::string> args, const Env& env, Services& svc, Io& io);
int run_config(std::vector<std::string> args, const Env& env, Services& svc, Io& io);
int run_models_get(std::vector<std::string> args, const Env& env, Services& svc, Io& io);
int run_doctor(std::vector<std::string> args, const Env& env, Services& svc, Io& io);
int run_api(std::vector<std::string> args, const Env& env, Services& svc, Io& io);
int run_completions(const std::vector<std::string>& args, Io& io);
int run_transcribe(const std::vector<std::string>& args, const Env& env, Io& io);
int run_ocr(const std::vector<std::string>& args, const Env& env, Io& io);
int run_cache(std::vector<std::string> args, Io& io);
int run_log(const std::vector<std::string>& args, const Env& env, Io& io);

// Model id from what the user typed: the id itself or the display name, any case ("" if no model matches)
std::string resolve_model(const Offer& offer, const std::string& typed);

}  // namespace tona::client
