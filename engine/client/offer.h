// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What Tona offers, as the client reads it: tasks and model cards. The numbers and verdicts come from the shared offer
// library (engine/offer/, data/modeldb/offer.json): `build_offer` copies them into these view types in the language of
// the user. Nothing is added here: a value the data does not know stays "open", never a guess.
#pragma once

#include <string>
#include <vector>

#include "offer/offer.h"

namespace tona::install {
struct Hardware;
}

namespace tona::client {

// How a number or verdict was found. Shown as a word, never as colour alone.
using offer::Basis;

struct Task {
    std::string id;     // "coding", "knowledge", ...
    std::string label;  // in the language of the user
    bool coming = false;
};

struct ModelCard {
    std::string id;                    // catalog id; empty for a model that is not built in yet
    std::string name;                  // display name with family and version ("Qwen3.8 Flash Next Coder")
    std::vector<std::string> aliases;  // older short names ("Coder") that still select the model when typed
    bool coming = false;               // "Bald in Tona": announced, not built in
    std::string note;                  // coming: what is known
    std::vector<std::string> tasks;    // task ids
    std::vector<std::string> recommended_for,
        alternative_for;              // task ids this model is the pick or the alternative for
    std::vector<std::string> strong;  // languages it is good at (labels of the offer data)
    std::vector<std::string> weak;    // languages it is weaker at
    std::vector<std::string> open;    // languages nobody measured yet: shown as "still open", never guessed
    std::string weak_note;            // what is open ("not measured yet")
    double decode_tok_s = 0;          // writing speed at speed_context, 0 = unknown
    double decode_tok_s_hi = 0;       // > 0: decode_tok_s .. decode_tok_s_hi is an estimate for this machine (a Mac)
    uint32_t speed_context = 0;       // prompt tokens before the measured pass (the card's rate)
    Basis speed_basis = Basis::None;
    double char_error_pct = -1;  // document readers: share of characters wrong on the test pages; < 0: not measured
    std::string source;          // file of the measurement or the model card
    double size_gb = 0;          // what the model downloads, its drafter included (decimal GB)
    std::string license;
    bool license_checked = false;                         // false: "licence text not checked yet"
    std::string license_name, license_url, license_note;  // shown before a download (install::LicenceInfo)
    std::string policy_name, policy_url;                  // the use policy beside the licence; empty: none
    std::string policy_sha256, policy_read;               // hash of the text a reviewer read, and the day
    bool policy_accepted = false;                         // recorded and still the accepted text (set by the program)
};

struct Offer {
    std::vector<Task> tasks;
    std::vector<ModelCard> cards;
    // The cards are the models of this machine's class (a Mac): they fit by the class, so the PC rule of thumb (RAM
    // plus graphics memory) that hides larger files does not apply. A Mac streams the experts from its SSD.
    bool fits_by_class = false;

    const ModelCard* find(const std::string& id) const;
    const ModelCard* find_by_name(const std::string& name) const;
};

// The offer data as this machine sees it: on a Mac only the models of its class (the same choice as `tona setup`,
// install::match_hw_class) with the range of the Mac estimate; elsewhere every card with the measured rates
Offer build_offer();
// The same for given hardware; nullptr: every card with the measured rates
Offer build_offer(const install::Hardware* h);

// The one way every screen and command names a model: "Qwen3.8 Flash Next Coder (coder-iq1_m)". An id the offer does
// not know stays as it is.
std::string model_label(const Offer& offer, const std::string& id);

bool card_strong_in(const ModelCard& c, const std::string& language);

}  // namespace tona::client
