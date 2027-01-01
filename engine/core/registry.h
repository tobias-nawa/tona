// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Unified backend registry across all modalities (Text, Embed, Vision, Audio; docs/backends/README.md#selection): every
// backend compiled into a program registers here explicitly from main through register_builtin() (no static
// initializers, so the linker drops nothing). "auto" takes, among the backends whose probe accepts this machine and
// which serve the model's architecture, the one with the best tier for that architecture, then the first in the auto
// order (data, set_auto_order); registration order never decides.
//
// A text backend declares which architectures it serves, with which ggml weight types (the types it has a kernel for)
// and at which tier (docs/backends/README.md#tiers). An unsupported pair stops at load with the reason, not at the
// first matvec (docs/architecture/model-architectures.md section 3.2).
#pragma once
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "core/backend.h"
#include "core/options.h"
#include "models/model_base.h"

namespace tona::mineru {
struct GpuParts;
struct ReaderBuild;
}  // namespace tona::mineru

namespace tona::qwen3_embed {
class Embedder;
class Model;
}  // namespace tona::qwen3_embed

namespace tona::vision {
class ImageEncoder;
class Mmproj;
}  // namespace tona::vision

namespace tona::models::audio {
class AudioModel;
}  // namespace tona::models::audio

namespace tona::backend::registry {

enum class Tier { One = 1, Two = 2, Three = 3 };

// The ggml types a backend has a kernel for, for one architecture
class QuantSet {
public:
    QuantSet(std::initializer_list<uint32_t> types) : types_(types) {}
    explicit QuantSet(std::set<uint32_t> types) : types_(std::move(types)) {}

    bool contains(uint32_t type) const { return types_.contains(type); }
    const std::set<uint32_t>& types() const { return types_; }

private:
    std::set<uint32_t> types_;
};

struct ArchSupport {
    ArchId arch;
    QuantSet types;
    Tier tier;
};

using ProbeFn = std::function<bool(std::string& why)>;

struct Entry {
    std::string name;                 // primary registry name, e.g. "hip", "cuda", "metal", "cpu"
    bool (*probe)(std::string& why);  // usable on this machine; otherwise why not
    std::vector<ArchSupport> archs;
    // Builds the backend; the downcast to the architecture's own model type lives here (model_as<M>), never in pass
    // code
    std::function<std::unique_ptr<Backend>(const ModelBase&, const CreateOptions&)> create;
    // false: "auto" never takes it, only its name (the cpu backend: a test and development path, not a user's default)
    bool auto_pick = true;
    // Backward-compatible selection aliases (e.g. "hip-gfx1200" -> "hip")
    std::vector<std::string> aliases = {};

    const ArchSupport* support(ArchId a) const;
    bool matches_name(std::string_view n) const;
};

struct EmbedEntry {
    std::string name;
    ProbeFn probe;
    std::function<std::unique_ptr<qwen3_embed::Embedder>(const qwen3_embed::Model&, int device)> create;
    bool auto_pick = true;
    std::vector<std::string> aliases = {};

    bool matches_name(std::string_view n) const;
};

struct VisionEntry {
    std::string name;
    ProbeFn probe;
    std::function<std::shared_ptr<vision::ImageEncoder>(const vision::Mmproj&, bool resident)> create;
    bool auto_pick = true;
    std::vector<std::string> aliases = {};

    bool matches_name(std::string_view n) const;
};

// The page reader's GPU path (models/mineru/gpu_reader.h): a backend that can run its tower and text model on the card
struct ReaderEntry {
    std::string name;
    ProbeFn probe;
    std::function<mineru::GpuParts(const mineru::ReaderBuild&)> build;
    // Bytes of one lent range that `build` needs for the placement of the build (leased use, see gpu_host.h)
    std::function<size_t(const mineru::ReaderBuild&)> bytes;
    // Bytes of device memory the reader may take now without touching the reserve of the desktop (free memory of the
    // card minus the reserve); 0 or less: none
    std::function<int64_t()> available;
    bool auto_pick = true;
    std::vector<std::string> aliases = {};

    bool matches_name(std::string_view n) const;
};

struct AudioEntry {
    std::string name;
    ProbeFn probe;
    std::function<std::unique_ptr<models::audio::AudioModel>(const std::string& gguf_path, int device)> create;
    bool auto_pick = true;
    std::vector<std::string> aliases = {};

    bool matches_name(std::string_view n) const;
};

// Text modality registration & selection
void add(Entry e);
const std::vector<Entry>& entries();

// The order "auto" falls back on between usable backends of the same tier (engine/backends/auto_order.txt, which
// register_builtin() passes); a usable backend missing from it is a std::logic_error at pick
void set_auto_order(std::vector<std::string> names);

// The entry for name ("auto" or empty: the best usable one that serves arch, see above); throws std::runtime_error
// naming every candidate and why it was not taken
const Entry& pick(std::string_view name, ArchId arch);

// Throws naming the first tensor of the model whose type the entry has no kernel for (for the model's architecture)
void check_weight_types(const Entry& e, const ModelBase& m);

// pick, then check_weight_types, then the entry's create
std::unique_ptr<Backend> create(std::string_view name, const ModelBase& m, const CreateOptions& o);

// The line for the log when TONA_KV_FORMAT asks for a row format that the model does not support on this backend
// ("hip", "cuda", "metal"; empty for the cpu or when the setting fits). `create` says it once, so every backend answers
// the setting in the same place instead of each model reading it or ignoring it.
std::string kv_format_notice(std::string_view backend, ArchId arch);

// Embed modality registration & selection (replaces models/qwen3_embed ad-hoc registry)
void add_embed(EmbedEntry e);
void remove_embed(std::string_view name);
const std::vector<EmbedEntry>& embed_entries();
bool has_embed(std::string_view name);
EmbedEntry pick_embed(std::string_view name);
std::unique_ptr<qwen3_embed::Embedder> create_embed(std::string_view name, const qwen3_embed::Model& m, int device = 0);

// Vision modality registration & selection (replaces media/image ad-hoc encoder factory)
void add_vision(VisionEntry e);
void remove_vision(std::string_view name);
const std::vector<VisionEntry>& vision_entries();
bool has_vision(std::string_view name = "auto");
std::shared_ptr<vision::ImageEncoder> create_vision(std::string_view name, const vision::Mmproj& tower, bool resident);

// Audio modality registration & selection (replaces models/audio ad-hoc registry)
// Reader modality: the builder of the usable backend (null: none, the reader stays on the CPU)
void add_reader(ReaderEntry e);
void remove_reader(std::string_view name);
// A copy of the usable entry; nullopt: none, the reader stays on the CPU
std::optional<ReaderEntry> pick_reader(std::string_view name = "auto");

void add_audio(AudioEntry e);
void remove_audio(std::string_view name);
const std::vector<AudioEntry>& audio_entries();
bool has_audio(std::string_view name);
AudioEntry pick_audio(std::string_view name);
std::unique_ptr<models::audio::AudioModel> create_audio(std::string_view name, const std::string& gguf_path,
                                                        int device = 0);

// The support matrix (backend x architecture x tier x types) as text, for tona-server --list-backends
std::string support_matrix();

}  // namespace tona::backend::registry
