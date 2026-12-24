// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// The pipe protocol between the server and the AAC helper process (aac_isolate.cpp, aac_helper.cpp).
//   server -> helper (stdin): u32 asc_len, asc bytes, then per access unit u32 size + bytes, then u32 kEndOfUnits
//   helper -> server (stdout): per decoded block a FrameHeader and frames * channels int16 samples,
//                              then a FrameHeader with frames 0 whose channels field is the status (0 ok, 1 damaged)
// Integers are host-endian: both sides run on the same machine.
#pragma once

#include <cstdint>

namespace tona::audio::aac {

inline constexpr uint32_t kEndOfUnits = 0xFFFFFFFFU;
inline constexpr uint32_t kMaxAscBytes = 64;
inline constexpr uint32_t kMaxUnitBytes = 64U << 10;
inline constexpr int kMaxRecordFrames = 2048;
inline constexpr int kMaxRecordChannels = 8;

struct FrameHeader {
    int32_t frames;  // 0 ends the stream
    int32_t channels;
    int32_t rate;
};

// Exit statuses of the helper (also the contract with the server).
inline constexpr int kExitOk = 0;
inline constexpr int kExitLibraryMissing = 70;  // no usable library: the plain "not readable" sentence
inline constexpr int kExitCannotIsolate = 71;   // the protections could not be set: refuse, run nothing
inline constexpr int kExitBadInput = 72;

inline constexpr const char* kHelperArg = "--tona-aac-helper";

}  // namespace tona::audio::aac
