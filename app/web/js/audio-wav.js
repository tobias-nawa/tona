// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// In-browser 16 kHz mono 16-bit PCM WAV encoder and microphone recorder (strict CSP, zero external libraries).
import { t } from "./i18n.js";

const TARGET_RATE = 16000;

function stopMediaStream(stream) {
  if (!stream) return;
  for (const track of stream.getTracks()) {
    track.stop();
  }
}

export function canRecordAudio() {
  return Boolean(navigator.mediaDevices && typeof navigator.mediaDevices.getUserMedia === "function");
}

function writeAscii(view, offset, str) {
  for (let i = 0; i < str.length; i++) {
    view.setUint8(offset + i, str.charCodeAt(i));
  }
}

function resampleMono(input, srcRate, dstRate) {
  if (srcRate === dstRate || input.length === 0) {
    return input;
  }
  const ratio = srcRate / dstRate;
  const outLen = Math.max(1, Math.round(input.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const a = input[Math.min(idx, input.length - 1)];
    const b = input[Math.min(idx + 1, input.length - 1)];
    out[i] = a + (b - a) * frac;
  }
  return out;
}

// encodeWav16k encodes mono Float32 PCM samples into a 16 kHz 16-bit little-endian WAV Blob.
export function encodeWav16k(samples, sampleRate) {
  const mono = resampleMono(samples, sampleRate, TARGET_RATE);
  const dataBytes = mono.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);
  writeAscii(view, 0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeAscii(view, 8, "WAVE");
  writeAscii(view, 12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, TARGET_RATE, true);
  view.setUint32(28, TARGET_RATE * 2, true); // byte rate
  view.setUint16(32, 2, true); // block align
  view.setUint16(34, 16, true); // bits per sample
  writeAscii(view, 36, "data");
  view.setUint32(40, dataBytes, true);
  let off = 44;
  for (let i = 0; i < mono.length; i++) {
    const clamped = Math.max(-1, Math.min(1, mono[i]));
    view.setInt16(off, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    off += 2;
  }
  return new Blob([buf], { type: "audio/wav" });
}

function mixToMono(audioBuffer) {
  const len = audioBuffer.length;
  const ch = audioBuffer.numberOfChannels;
  if (ch <= 1) {
    return audioBuffer.getChannelData(0);
  }
  const out = new Float32Array(len);
  for (let c = 0; c < ch; c++) {
    const data = audioBuffer.getChannelData(c);
    for (let i = 0; i < len; i++) {
      out[i] += data[i] / ch;
    }
  }
  return out;
}

async function blobToWavFile(blob) {
  const AudioCtx = window.AudioContext || window.webkitAudioContext;
  if (AudioCtx) {
    const ctx = new AudioCtx();
    try {
      const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
      const wav = encodeWav16k(mixToMono(decoded), decoded.sampleRate);
      return new File([wav], "dictation.wav", { type: "audio/wav" });
    } catch {
      // Fall back to original recording container if decoding fails.
    } finally {
      await ctx.close().catch(() => null);
    }
  }
  const ext = (blob.type || "").includes("webm") ? "webm" : "wav";
  return new File([blob], `dictation.${ext}`, { type: blob.type || "audio/wav" });
}

export class MicRecorder {
  constructor() {
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
    this.startSeq = 0;
  }

  async start() {
    this.cleanup();
    const seq = ++this.startSeq;
    if (!canRecordAudio()) {
      throw new Error(t("audio.err_mic_unavailable"));
    }
    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (err) {
      if (err && (err.name === "NotAllowedError" || err.name === "PermissionDeniedError")) {
        throw new Error(t("audio.err_mic_permission"));
      }
      throw new Error(t("audio.err_mic_access"));
    }
    if (seq !== this.startSeq) {
      stopMediaStream(stream);
      return;
    }
    if (typeof MediaRecorder === "undefined") {
      stopMediaStream(stream);
      this.cleanup();
      throw new Error(t("audio.err_recorder_unsupported"));
    }
    this.cleanup();
    this.stream = stream;
    this.chunks = [];
    this.recorder = new MediaRecorder(this.stream);
    this.recorder.addEventListener("dataavailable", (ev) => {
      if (ev.data && ev.data.size > 0) {
        this.chunks.push(ev.data);
      }
    });
    this.recorder.start();
  }

  stop() {
    return new Promise((resolve, reject) => {
      if (!this.recorder) {
        this.cleanup();
        reject(new Error(t("audio.err_no_active_recording")));
        return;
      }
      const rec = this.recorder;
      const onStop = async () => {
        const mime = rec.mimeType || "audio/webm";
        const blob = new Blob(this.chunks, { type: mime });
        this.cleanup();
        if (blob.size === 0) {
          reject(new Error(t("audio.err_no_audio_recorded")));
          return;
        }
        resolve(await blobToWavFile(blob));
      };
      rec.addEventListener("stop", onStop, { once: true });
      rec.stop();
    });
  }

  cancel() {
    this.startSeq += 1;
    if (this.recorder && this.recorder.state !== "inactive") {
      try {
        this.recorder.stop();
      } catch {
        // Ignore stop errors on cancel.
      }
    }
    this.cleanup();
  }

  cleanup() {
    stopMediaStream(this.stream);
    this.stream = null;
    this.recorder = null;
    this.chunks = [];
  }
}
