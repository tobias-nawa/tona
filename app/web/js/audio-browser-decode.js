// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// Reads a recording the engine cannot decode (AAC on Linux) with the user's own browser and returns a 16 kHz mono
// 16-bit WAV file. WebCodecs decodes in pieces with bounded memory; without it, decodeAudioData holds the whole decoded
// file, so the length is estimated from the container first. Nothing is uploaded until the WAV exists (strict CSP).
import { t } from "./i18n.js";

const TARGET_RATE = 16000;
const MAX_OUTPUT_SECONDS = 2 * 3600; // same cap as the engine
const MAX_WHOLE_FILE_FLOAT_BYTES = 384 << 20; // decodeAudioData holds float32 for every channel
const MAX_MOOV_BYTES = 64 << 20;
const MAX_UNITS = 4_000_000;
const MAX_QUEUE = 32;
const ADTS_RATES = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

export class BrowserDecodeError extends Error {
  constructor(key, vars) {
    super(t(key, vars));
    this.name = "BrowserDecodeError";
  }
}

const u32 = (v, o) => v.getUint32(o);
const tag = (v, o) => String.fromCharCode(v.getUint8(o), v.getUint8(o + 1), v.getUint8(o + 2), v.getUint8(o + 3));

async function readBytes(file, start, end) {
  return new DataView(await file.slice(start, Math.min(end, file.size)).arrayBuffer());
}

// Top-level box walk through small slices; returns the boxes {type, start, size} (at most 64).
async function topBoxes(file) {
  const boxes = [];
  let pos = 0;
  while (pos + 8 <= file.size && boxes.length < 64) {
    const head = await readBytes(file, pos, pos + 16);
    let size = u32(head, 0);
    if (size === 1 && head.byteLength >= 16) size = Number(head.getBigUint64(8));
    if (size === 0) size = file.size - pos;
    if (size < 8 || pos + size > file.size) break;
    boxes.push({ type: tag(head, 4), start: pos, size });
    pos += size;
  }
  return boxes;
}

function childBox(view, start, end, type) {
  let pos = start;
  while (pos + 8 <= end) {
    const size = u32(view, pos);
    if (size < 8 || pos + size > end) return null;
    if (tag(view, pos + 4) === type) return { start: pos + 8, end: pos + size };
    pos += size;
  }
  return null;
}

function path(view, box, ...types) {
  let cur = box;
  for (const type of types) {
    cur = cur && childBox(view, cur.start, cur.end, type);
  }
  return cur;
}

// Length-prefixed descriptor of an esds payload: returns the AudioSpecificConfig bytes or null.
function ascFromEsds(view, start, end) {
  let pos = start + 4;
  const sizeAt = () => {
    let n = 0;
    for (let i = 0; i < 4 && pos < end; i++) {
      const b = view.getUint8(pos++);
      n = (n << 7) | (b & 0x7f);
      if ((b & 0x80) === 0) return n;
    }
    return -1;
  };
  const enter = (want) => {
    while (pos < end) {
      const id = view.getUint8(pos++);
      const len = sizeAt();
      if (len < 0 || pos + len > end) return null;
      if (id === want) return len;
      pos += len;
    }
    return null;
  };
  if (enter(0x03) === null) return null;
  const flags = view.getUint8(pos + 2);
  pos += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x20 ? 2 : 0);
  if (flags & 0x40) pos += 1 + view.getUint8(pos);
  if (enter(0x04) === null) return null;
  pos += 13;
  const len = enter(0x05);
  if (len === null || len < 2 || len > 64) return null;
  return new Uint8Array(view.buffer, view.byteOffset + pos, len).slice();
}

function sampleTable(view, stbl) {
  const stsz = path(view, stbl, "stsz");
  const stsc = path(view, stbl, "stsc");
  const co = path(view, stbl, "stco") || path(view, stbl, "co64");
  if (!stsz || !stsc || !co) return null;
  const fixed = u32(view, stsz.start + 4);
  const n = u32(view, stsz.start + 8);
  if (n > MAX_UNITS) return null;
  const sizes = (i) => (fixed ? fixed : u32(view, stsz.start + 12 + i * 4));
  const wide = tag(view, co.start - 4) === "co64";
  const chunks = u32(view, co.start + 4);
  const offset = (c) => (wide ? Number(view.getBigUint64(co.start + 8 + c * 8)) : u32(view, co.start + 8 + c * 4));
  const runs = u32(view, stsc.start + 4);
  const out = [];
  let sample = 0;
  for (let r = 0; r < runs && sample < n; r++) {
    const first = u32(view, stsc.start + 8 + r * 12) - 1;
    const per = u32(view, stsc.start + 12 + r * 12);
    const next = r + 1 < runs ? u32(view, stsc.start + 8 + (r + 1) * 12) - 1 : chunks;
    for (let c = first; c < next && c < chunks && sample < n; c++) {
      let off = offset(c);
      for (let k = 0; k < per && sample < n; k++, sample++) {
        const size = sizes(sample);
        out.push({ offset: off, size });
        off += size;
      }
    }
  }
  return out.length ? out : null;
}

// Parses the moov box of an MP4/M4A file: the AAC track's units and its configuration.
async function mp4Track(file) {
  const moov = (await topBoxes(file)).find((b) => b.type === "moov");
  if (!moov || moov.size > MAX_MOOV_BYTES) return null;
  const view = await readBytes(file, moov.start, moov.start + moov.size);
  let pos = 8;
  while (pos + 8 <= view.byteLength) {
    const size = u32(view, pos);
    if (size < 8 || pos + size > view.byteLength) return null;
    if (tag(view, pos + 4) === "trak") {
      const trak = { start: pos + 8, end: pos + size };
      const mdia = path(view, trak, "mdia");
      const hdlr = mdia && childBox(view, mdia.start, mdia.end, "hdlr");
      if (hdlr && tag(view, hdlr.start + 8) === "soun") return audioTrack(view, mdia);
    }
    pos += size;
  }
  return null;
}

function audioTrack(view, mdia) {
  const stbl = path(view, mdia, "minf", "stbl");
  const stsd = stbl && childBox(view, stbl.start, stbl.end, "stsd");
  if (!stsd || tag(view, stsd.start + 12) !== "mp4a") return null;
  const entry = stsd.start + 16; // sample entry: 28 bytes of audio fields, then child boxes
  const channels = view.getUint16(entry + 16);
  const rate = view.getUint16(entry + 24);
  const esds = childBox(view, entry + 28, stsd.end, "esds");
  const asc = esds && ascFromEsds(view, esds.start, esds.end);
  const units = stbl && sampleTable(view, stbl);
  if (!asc || !units) return null;
  return { asc, units, channels, rate, codec: `mp4a.40.${asc[0] >> 3}` };
}

// ADTS: frame table from the headers only (a few bytes per frame); null when the file is not ADTS.
async function adtsTrack(file) {
  const units = [];
  let pos = 0;
  let first = null;
  while (pos + 7 <= file.size && units.length < MAX_UNITS) {
    const h = await readBytes(file, pos, pos + 9);
    if (h.getUint8(0) !== 0xff || (h.getUint8(1) & 0xf6) !== 0xf0) {
      if (!first) return null;
      break;
    }
    const len = ((h.getUint8(3) & 3) << 11) | (h.getUint8(4) << 3) | (h.getUint8(5) >> 5);
    const head = h.getUint8(1) & 1 ? 7 : 9;
    if (len < head || pos + len > file.size) break;
    if (!first) first = h;
    units.push({ offset: pos + head, size: len - head });
    pos += len;
  }
  if (!first) return null;
  const aot = (first.getUint8(2) >> 6) + 1;
  const rate = ADTS_RATES[(first.getUint8(2) >> 2) & 15];
  const channels = ((first.getUint8(2) & 1) << 2) | (first.getUint8(3) >> 6);
  if (!rate || channels < 1) return null;
  const sfi = (first.getUint8(2) >> 2) & 15;
  const asc = new Uint8Array([(aot << 3) | (sfi >> 1), ((sfi & 1) << 7) | (channels << 3)]);
  return { asc, units, channels, rate, codec: `mp4a.40.${aot}` };
}

// Linear resampler over chunks (carries the fractional position between calls); speech quality is enough.
class Resampler {
  constructor(srcRate) {
    this.step = srcRate / TARGET_RATE;
    this.pos = 0;
    this.last = 0;
    this.out = [];
    this.total = 0;
  }

  push(mono) {
    const buf = new Int16Array(Math.ceil((mono.length + 1) / this.step) + 1);
    let n = 0;
    while (this.pos < mono.length) {
      const i = Math.floor(this.pos);
      const a = i < 0 ? this.last : mono[i];
      const b = i + 1 < mono.length ? mono[i + 1] : a;
      const v = Math.max(-1, Math.min(1, a + (b - a) * (this.pos - i)));
      buf[n++] = v < 0 ? v * 0x8000 : v * 0x7fff;
      this.pos += this.step;
    }
    this.pos -= mono.length;
    this.last = mono.length ? mono[mono.length - 1] : this.last;
    this.out.push(buf.subarray(0, n));
    this.total += n;
    if (this.total > MAX_OUTPUT_SECONDS * TARGET_RATE) throw new BrowserDecodeError("audio.browser_too_long", { minutes: 120 });
  }

  wav() {
    const bytes = this.total * 2;
    const head = new DataView(new ArrayBuffer(44));
    const ascii = (o, s) => [...s].forEach((c, i) => head.setUint8(o + i, c.charCodeAt(0)));
    ascii(0, "RIFF");
    head.setUint32(4, 36 + bytes, true);
    ascii(8, "WAVEfmt ");
    head.setUint32(16, 16, true);
    head.setUint16(20, 1, true);
    head.setUint16(22, 1, true);
    head.setUint32(24, TARGET_RATE, true);
    head.setUint32(28, TARGET_RATE * 2, true);
    head.setUint16(32, 2, true);
    head.setUint16(34, 16, true);
    ascii(36, "data");
    head.setUint32(40, bytes, true);
    return new Blob([head, ...this.out], { type: "audio/wav" });
  }
}

function downmix(data) {
  const ch = data.numberOfChannels;
  const mono = new Float32Array(data.numberOfFrames);
  const tmp = new Float32Array(data.numberOfFrames);
  for (let c = 0; c < ch; c++) {
    data.copyTo(tmp, { planeIndex: c, format: "f32-planar" });
    for (let i = 0; i < mono.length; i++) mono[i] += tmp[i] / ch;
  }
  return mono;
}

// Decodes unit by unit with WebCodecs: memory stays at a few chunks however long the recording is.
async function decodeWithWebCodecs(file, track, { signal, onProgress }) {
  const config = { codec: track.codec, sampleRate: track.rate, numberOfChannels: track.channels, description: track.asc };
  const support = await AudioDecoder.isConfigSupported(config);
  if (!support.supported) return null;
  const resampler = new Resampler(track.rate);
  let failure = null;
  const decoder = new AudioDecoder({
    output: (data) => {
      try {
        resampler.push(downmix(data));
      } catch (err) {
        failure = failure || err;
      } finally {
        data.close();
      }
    },
    error: (err) => {
      failure = failure || err;
    },
  });
  decoder.configure(config);
  const { units } = track;
  const frames = 1024;
  for (let i = 0; i < units.length; i += 256) {
    const slice = units.slice(i, i + 256);
    const base = slice[0].offset;
    const end = slice[slice.length - 1].offset + slice[slice.length - 1].size;
    const view = await file.slice(base, end).arrayBuffer();
    for (let k = 0; k < slice.length; k++) {
      if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
      if (failure) throw failure;
      const u = slice[k];
      decoder.decode(new EncodedAudioChunk({ type: "key", timestamp: Math.round(((i + k) * frames * 1e6) / track.rate), data: new Uint8Array(view, u.offset - base, u.size) }));
      while (decoder.decodeQueueSize > MAX_QUEUE) await new Promise((r) => setTimeout(r, 2));
    }
    onProgress?.((i + slice.length) / units.length);
  }
  await decoder.flush();
  decoder.close();
  if (failure) throw failure;
  return resampler.wav();
}

// Whole-file route: only when the decoded float data will fit.
async function decodeWhole(file, track, signal) {
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return null;
  const seconds = track ? (track.units.length * 1024) / track.rate : file.size / 4000; // 32 kbit/s is the floor guess
  const channels = track ? Math.max(track.channels, 1) : 2;
  if (seconds * 48000 * channels * 4 > MAX_WHOLE_FILE_FLOAT_BYTES) {
    throw new BrowserDecodeError("audio.browser_too_long", { minutes: Math.round(seconds / 60) });
  }
  const ctx = new Ctx();
  try {
    const decoded = await ctx.decodeAudioData(await file.arrayBuffer());
    if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
    const resampler = new Resampler(decoded.sampleRate);
    const mono = new Float32Array(decoded.length);
    for (let c = 0; c < decoded.numberOfChannels; c++) {
      const ch = decoded.getChannelData(c);
      for (let i = 0; i < mono.length; i++) mono[i] += ch[i] / decoded.numberOfChannels;
    }
    resampler.push(mono);
    return resampler.wav();
  } finally {
    await ctx.close().catch(() => null);
  }
}

// decodeToWav16k returns a WAV File for `file`, or throws BrowserDecodeError with one plain sentence.
export async function decodeToWav16k(file, { signal, onProgress } = {}) {
  const head = await readBytes(file, 0, 12);
  const isMp4 = head.byteLength >= 12 && tag(head, 4) === "ftyp";
  const track = isMp4 ? await mp4Track(file) : await adtsTrack(file);
  let wav = null;
  try {
    if (track && typeof AudioDecoder !== "undefined" && typeof EncodedAudioChunk !== "undefined") {
      wav = await decodeWithWebCodecs(file, track, { signal, onProgress });
    }
    if (!wav) wav = await decodeWhole(file, track, signal);
  } catch (err) {
    if (err instanceof BrowserDecodeError || err?.name === "AbortError") throw err;
    wav = null;
  }
  if (!wav) throw new BrowserDecodeError("audio.browser_unreadable");
  const stem = (file.name || "recording").replace(/\.[^.]+$/, "");
  return new File([wav], `${stem}.wav`, { type: "audio/wav" });
}
