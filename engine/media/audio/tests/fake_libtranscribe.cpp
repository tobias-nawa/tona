// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Fake libtranscribe shared library exporting the transcribe.cpp v0.6.0 C ABI (including diarize.h) for unit tests.
#include <cstring>
#include <string>

#include "media/audio/transcribe_abi.h"

#ifdef _WIN32
#define FAKE_API __declspec(dllexport)
#else
#define FAKE_API __attribute__((visibility("default")))
#endif

using namespace tona::audio::abi;

namespace {

struct FakeModel {
    std::string path;
    int backend = 0;
};

struct FakeSession {
    FakeModel* model = nullptr;
    int last_samples = 0;
};

struct FakeDiarizeSession {
    FakeModel* model = nullptr;
    bool ran = false;
};

}  // namespace

extern "C" {

FAKE_API const char* transcribe_version() { return "0.6.0-fake"; }

FAKE_API const char* transcribe_status_string(int status) { return status == 0 ? "ok" : "error"; }

FAKE_API Status transcribe_init_backends(const char* /*dir*/) { return kOk; }

FAKE_API void transcribe_model_load_params_init(ModelLoadParams* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->backend = kBackendAuto;
}

FAKE_API void transcribe_session_params_init(SessionParams* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API void transcribe_run_params_init(RunParams* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
    p->timestamps = kTimestampsAuto;
}

FAKE_API void transcribe_segment_init(Segment* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API void transcribe_word_init(Word* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API void transcribe_speaker_segment_init(SpeakerSegment* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API void transcribe_diarize_session_params_init(DiarizeSessionParams* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API void transcribe_diarize_params_init(DiarizeParams* p) {
    std::memset(p, 0, sizeof(*p));
    p->struct_size = sizeof(*p);
}

FAKE_API Status transcribe_model_load_file(const char* path, const ModelLoadParams* params, Model** out) {
    if (!path || !params || params->struct_size != sizeof(*params) || !out) return 1;
    const std::string p(path);
    if (p.contains("fail-load")) return 4;
    auto* m = new FakeModel{p, params->backend};
    *out = reinterpret_cast<Model*>(m);
    return kOk;
}

FAKE_API void transcribe_model_free(Model* model) { delete reinterpret_cast<FakeModel*>(model); }

FAKE_API Status transcribe_session_init(Model* model, const SessionParams* params, Session** out) {
    if (!model || !params || params->struct_size != sizeof(*params) || params->n_threads < 1 || !out) return 1;
    auto* m = reinterpret_cast<FakeModel*>(model);
    if (m->path.contains("fail-session")) return 8;
    auto* s = new FakeSession{m, 0};
    *out = reinterpret_cast<Session*>(s);
    return kOk;
}

FAKE_API void transcribe_session_free(Session* session) { delete reinterpret_cast<FakeSession*>(session); }

FAKE_API Status transcribe_run(Session* session, const float* pcm, int n_samples, const RunParams* params) {
    if (!session || !pcm || n_samples <= 0 || !params || params->struct_size != sizeof(*params)) return 1;
    auto* s = reinterpret_cast<FakeSession*>(session);
    if (s->model->path.contains("fail-run")) return 8;
    s->last_samples = n_samples;
    return kOk;
}

FAKE_API const char* transcribe_full_text(const Session* /*s*/) { return "Hello from fake lib"; }

FAKE_API const char* transcribe_detected_language(const Session* /*s*/) { return "en"; }

FAKE_API int transcribe_n_segments(const Session* /*s*/) { return 1; }

FAKE_API int transcribe_n_words(const Session* /*s*/) { return 2; }

FAKE_API int transcribe_n_speaker_segments(const Session* /*s*/) { return 0; }

FAKE_API Status transcribe_get_segment(const Session* /*s*/, int i, Segment* out) {
    if (i != 0 || !out) return 1;
    out->t0_ms = 0;
    out->t1_ms = 1000;
    out->text = "Hello from fake lib";
    return kOk;
}

FAKE_API Status transcribe_get_word(const Session* /*s*/, int i, Word* out) {
    if (!out || i < 0 || i > 1) return 1;
    out->t0_ms = i == 0 ? 0 : 500;
    out->t1_ms = i == 0 ? 450 : 1000;
    out->text = i == 0 ? "Hello" : "world";
    return kOk;
}

FAKE_API Status transcribe_get_speaker_segment(const Session* /*s*/, int /*i*/, SpeakerSegment* /*out*/) { return 1; }

// Standalone diarization role API (include/transcribe/diarize.h, v0.6.0+)
FAKE_API Status transcribe_diarize_session_init(Model* model, const DiarizeSessionParams* params,
                                                DiarizeSession** out) {
    if (!model || !params || params->struct_size != sizeof(*params) || params->n_threads != 1 || !out) return 1;
    auto* m = reinterpret_cast<FakeModel*>(model);
    if (m->path.contains("fail-diar-session")) return 8;
    auto* s = new FakeDiarizeSession{m, false};
    *out = reinterpret_cast<DiarizeSession*>(s);
    return kOk;
}

FAKE_API void transcribe_diarize_session_free(DiarizeSession* session) {
    delete reinterpret_cast<FakeDiarizeSession*>(session);
}

FAKE_API Status transcribe_diarize_run(DiarizeSession* session, const float* pcm, int n_samples,
                                       const DiarizeParams* params) {
    if (!session || !pcm || n_samples <= 0 || !params || params->struct_size != sizeof(*params)) return 1;
    auto* s = reinterpret_cast<FakeDiarizeSession*>(session);
    if (s->model->path.contains("fail-diar-run")) return 8;
    s->ran = true;
    return kOk;
}

FAKE_API int transcribe_diarize_n_segments(const DiarizeSession* session) {
    const auto* s = reinterpret_cast<const FakeDiarizeSession*>(session);
    return (s && s->ran) ? 2 : 0;
}

FAKE_API Status transcribe_diarize_get_segment(const DiarizeSession* session, int i, SpeakerSegment* out) {
    const auto* s = reinterpret_cast<const FakeDiarizeSession*>(session);
    if (!s || !s->ran || !out || i < 0 || i > 1) return 1;
    out->speaker_id = i + 1;
    out->t0_ms = i == 0 ? 0 : 500;
    out->t1_ms = i == 0 ? 480 : 1000;
    out->p = 0.95f;
    return kOk;
}

}  // extern "C"
