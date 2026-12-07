// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
#include "server/drafter_factory.h"

#include <stdexcept>

namespace tona::server {

Drafters make_drafters(const ModelBase& model, const std::string& dflash_path, const std::string& mtp_path) {
    Drafters d;
    if (dflash_path.empty() && mtp_path.empty()) return d;
    if (!dflash_path.empty()) {
        switch (model.arch()) {
            case ArchId::Qwen4Exp:
            case ArchId::NemotronHMoe:
            case ArchId::Inkling2Loop:
                d.dflash_file = std::make_unique<Gguf>(dflash_path);
                d.dflash = std::make_unique<ref::DFlash>(*d.dflash_file, model);
                return d;
            default:
                break;
        }
        throw std::runtime_error(std::string("no DFlash drafter for ") + std::string(arch_name(model.arch())));
    }
    if (model.arch() != ArchId::Qwen4Exp)
        throw std::runtime_error(std::string("no MTP drafter for ") + std::string(arch_name(model.arch())));
    d.mtp = std::make_unique<MtpHead>(mtp_path, model_as<Qwen4ExpModel>(model).hp());
    return d;
}

}  // namespace tona::server
