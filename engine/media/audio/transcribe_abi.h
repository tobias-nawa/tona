// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Dynamic C ABI declarations matching handy-computer/transcribe.cpp v0.6.0 (MIT, toolchain/transcribe.toml),
// including include/transcribe/diarize.h for standalone diarization models (Nemotron-3-Diarization).
// Loaded via dlopen / LoadLibraryA at runtime so Tona has zero build-time coupling to libtranscribe.
#pragma once

#include <cstddef>
#include <cstdint>

namespace tona::audio::abi {

using Status = int;
constexpr Status kOk = 0;

constexpr int kTaskTranscribe = 0;

constexpr int kTimestampsNone = 0;
constexpr int kTimestampsAuto = 1;
constexpr int kTimestampsSegment = 2;
constexpr int kTimestampsWord = 3;

constexpr int kKvTypeAuto = 0;
constexpr int kPncDefault = 0;
constexpr int kItnDefault = 0;
constexpr int kDiarizeDefault = 0;
constexpr int kDiarizeOff = 1;
constexpr int kDiarizeOn = 2;
constexpr int kTranscriptStyleDefault = 0;

constexpr int kBackendAuto = 0;
constexpr int kBackendCpu = 1;

struct Model;
struct Session;
struct DiarizeSession;
struct Device;
struct Ext;

struct ModelLoadParams {
    uint64_t struct_size;
    int backend;
    Device* device;
    bool no_mmap;
    bool metadata_only;
};

struct SessionParams {
    uint64_t struct_size;
    int n_threads;
    int kv_type;
    int32_t n_ctx;
};

struct RunParams {
    uint64_t struct_size;
    int task;
    int timestamps;
    int pnc;
    int itn;
    int diarize;
    const char* language;
    const char* target_language;
    bool keep_special_tags;
    const Ext* family;
    int32_t spec_k_drafts;
    const char* const* vocabulary;
    int32_t n_vocabulary;
    const char* prompt;
    const char* prefix;
    int transcript_style;
};

struct Segment {
    uint64_t struct_size;
    int64_t t0_ms;
    int64_t t1_ms;
    int first_word;
    int n_words;
    int first_token;
    int n_tokens;
    const char* text;
    int32_t speaker_id;
};

struct Word {
    uint64_t struct_size;
    int64_t t0_ms;
    int64_t t1_ms;
    int seg_index;
    int first_token;
    int n_tokens;
    const char* text;
};

struct SpeakerSegment {
    uint64_t struct_size;
    int64_t t0_ms;
    int64_t t1_ms;
    int32_t speaker_id;
    float p;
};

struct DiarizeSessionParams {
    uint64_t struct_size;
    int32_t n_threads;
};

struct DiarizeParams {
    uint64_t struct_size;
    const Ext* family;
};

using FnVersion = const char* (*)();
using FnStatusString = const char* (*)(int);
using FnInitBackends = Status (*)(const char*);
using FnModelLoadParamsInit = void (*)(ModelLoadParams*);
using FnSessionParamsInit = void (*)(SessionParams*);
using FnRunParamsInit = void (*)(RunParams*);
using FnSegmentInit = void (*)(Segment*);
using FnWordInit = void (*)(Word*);
using FnSpeakerSegmentInit = void (*)(SpeakerSegment*);
using FnModelLoadFile = Status (*)(const char*, const ModelLoadParams*, Model**);
using FnModelFree = void (*)(Model*);
using FnSessionInit = Status (*)(Model*, const SessionParams*, Session**);
using FnSessionFree = void (*)(Session*);
using FnRun = Status (*)(Session*, const float*, int, const RunParams*);
using FnFullText = const char* (*)(const Session*);
using FnDetectedLanguage = const char* (*)(const Session*);
using FnCount = int (*)(const Session*);
using FnGetSegment = Status (*)(const Session*, int, Segment*);
using FnGetWord = Status (*)(const Session*, int, Word*);
using FnGetSpeakerSegment = Status (*)(const Session*, int, SpeakerSegment*);

// Standalone diarization role API (include/transcribe/diarize.h, transcribe.cpp v0.6.0+).
using FnDiarizeSessionParamsInit = void (*)(DiarizeSessionParams*);
using FnDiarizeParamsInit = void (*)(DiarizeParams*);
using FnDiarizeSessionInit = Status (*)(Model*, const DiarizeSessionParams*, DiarizeSession**);
using FnDiarizeSessionFree = void (*)(DiarizeSession*);
using FnDiarizeRun = Status (*)(DiarizeSession*, const float*, int, const DiarizeParams*);
using FnDiarizeNSegments = int (*)(const DiarizeSession*);
using FnDiarizeGetSegment = Status (*)(const DiarizeSession*, int, SpeakerSegment*);

}  // namespace tona::audio::abi
