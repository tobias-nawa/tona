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
const MAX_SLICE_BYTES = 16 << 20;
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
    if (head.byteLength < 8) break;
    let size = u32(head, 0);
    if (size === 1) {
      if (head.byteLength < 16) break;
      size = Number(head.getBigUint64(8));
    }
    if (size === 0) size = file.size - pos;
    if (!Number.isSafeInteger(size) || size < 8 || pos + size > file.size) break;
    boxes.push({ type: tag(head, 4), start: pos, size });
    pos += size;
  }
  return boxes;
}

function childBox(view, start, end, type) {
  if (start < 0 || end > view.byteLength) return null;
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

function enterDescriptor(view, state, end, want) {
  while (state.pos < end) {
    const id = view.getUint8(state.pos++);
    let len = -1;
    let n = 0;
    for (let i = 0; i < 4 && state.pos < end; i++) {
      const b = view.getUint8(state.pos++);
      n = (n << 7) | (b & 0x7f);
      if ((b & 0x80) === 0) {
        len = n;
        break;
      }
    }
    if (len < 0 || state.pos + len > end) return null;
    if (id === want) return len;
    state.pos += len;
  }
  return null;
}

function skipEsHeader(view, state, end) {
  if (enterDescriptor(view, state, end, 0x03) === null || state.pos + 3 > end) return false;
  const flags = view.getUint8(state.pos + 2);
  state.pos += 3 + (flags & 0x80 ? 2 : 0) + (flags & 0x20 ? 2 : 0);
  if (state.pos > end) return false;
  if (flags & 0x40) {
    if (state.pos + 1 > end) return false;
    state.pos += 1 + view.getUint8(state.pos);
  }
  return state.pos <= end;
}

// Length-prefixed descriptor of an esds payload: returns the AudioSpecificConfig bytes or null.
function ascFromEsds(view, start, end) {
  if (start < 0 || start + 4 > end || end > view.byteLength) return null;
  const state = { pos: start + 4 };
  if (!skipEsHeader(view, state, end)) return null;
  if (enterDescriptor(view, state, end, 0x04) === null || state.pos + 13 > end) return null;
  state.pos += 13;
  const len = enterDescriptor(view, state, end, 0x05);
  if (len === null || len < 2 || len > 64 || state.pos + len > end) return null;
  return new Uint8Array(view.buffer, view.byteOffset + state.pos, len).slice();
}

function readSampleTables(view, stbl) {
  const stsz = path(view, stbl, "stsz");
  const stsc = path(view, stbl, "stsc");
  const co = path(view, stbl, "stco") || path(view, stbl, "co64");
  if (!stsz || !stsc || !co) return null;
  if (stsz.start + 12 > stsz.end || stsc.start + 8 > stsc.end || co.start < 4 || co.start + 8 > co.end) return null;
  const fixed = u32(view, stsz.start + 4);
  const n = u32(view, stsz.start + 8);
  const wide = tag(view, co.start - 4) === "co64";
  const chunks = u32(view, co.start + 4);
  const runs = u32(view, stsc.start + 4);
  if (n > MAX_UNITS || (!fixed && stsz.start + 12 + n * 4 > stsz.end)) return null;
  if (co.start + 8 + chunks * (wide ? 8 : 4) > co.end || stsc.start + 8 + runs * 12 > stsc.end) return null;
  const sizeOf = (i) => (fixed ? fixed : u32(view, stsz.start + 12 + i * 4));
  const offsetOf = (c) => (wide ? Number(view.getBigUint64(co.start + 8 + c * 8)) : u32(view, co.start + 8 + c * 4));
  return { stsc, n, chunks, runs, sizeOf, offsetOf };
}

function appendChunkSamples(tbl, c, per, fileSize, out) {
  let off = tbl.offsetOf(c);
  for (let k = 0; k < per && out.length < tbl.n; k++) {
    const size = tbl.sizeOf(out.length);
    if (!Number.isSafeInteger(off) || off < 0 || size < 0 || off + size > fileSize) return false;
    out.push({ offset: off, size });
    off += size;
  }
  return true;
}

function sampleTable(view, stbl, fileSize) {
  const tbl = readSampleTables(view, stbl);
  if (!tbl) return null;
  const out = [];
  for (let r = 0; r < tbl.runs && out.length < tbl.n; r++) {
    const base = tbl.stsc.start + 8 + r * 12;
    const firstRaw = u32(view, base);
    const per = u32(view, base + 4);
    const nextRaw = r + 1 < tbl.runs ? u32(view, base + 12) : tbl.chunks + 1;
    if (firstRaw < 1 || per < 1 || nextRaw < 1) return null;
    const next = Math.min(nextRaw - 1, tbl.chunks);
    for (let c = firstRaw - 1; c < next && out.length < tbl.n; c++) {
      if (!appendChunkSamples(tbl, c, per, fileSize, out)) return null;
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
      if (hdlr && hdlr.start + 12 <= hdlr.end && tag(view, hdlr.start + 8) === "soun") {
        return audioTrack(view, mdia, file.size);
      }
    }
    pos += size;
  }
  return null;
}

function audioTrack(view, mdia, fileSize) {
  const stbl = path(view, mdia, "minf", "stbl");
  const stsd = stbl && childBox(view, stbl.start, stbl.end, "stsd");
  if (!stsd || stsd.start + 16 > stsd.end || tag(view, stsd.start + 12) !== "mp4a") return null;
  const entry = stsd.start + 16; // sample entry: 28 bytes of audio fields, then child boxes
  if (entry + 28 > stsd.end) return null;
  const channels = view.getUint16(entry + 16);
  const rate = view.getUint16(entry + 24);
  if (channels < 1 || rate < 1) return null;
  const esds = childBox(view, entry + 28, stsd.end, "esds");
  const asc = esds && ascFromEsds(view, esds.start, esds.end);
  const units = stbl && sampleTable(view, stbl, fileSize);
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
    if (h.byteLength < 7) break;
    if (h.getUint8(0) !== 0xff || (h.getUint8(1) & 0xf6) !== 0xf0) {
      if (!first) return null;
      break;
    }
    const len = ((h.getUint8(3) & 3) << 11) | (h.getUint8(4) << 3) | (h.getUint8(5) >> 5);
    const head = h.getUint8(1) & 1 ? 7 : 9;
    if (h.byteLength < head || len < head || pos + len > file.size) break;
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

function nextUnitBatch(units, start, fileSize) {
  const base = units[start].offset;
  let end = base;
  let count = 0;
  while (start + count < units.length && count < 256) {
    const u = units[start + count];
    if (u.offset < 0 || u.size < 0 || u.offset + u.size > fileSize) throw new BrowserDecodeError("audio.browser_unreadable");
    const nextEnd = u.offset + u.size;
    if (count > 0 && (u.offset < end || nextEnd - base > MAX_SLICE_BYTES)) break;
    if (nextEnd - base > MAX_SLICE_BYTES) throw new BrowserDecodeError("audio.browser_unreadable");
    end = Math.max(end, nextEnd);
    count++;
  }
  return { base, end, slice: units.slice(start, start + count) };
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
  try {
    decoder.configure(config);
    const { units } = track;
    const frames = 1024;
    for (let i = 0; i < units.length; ) {
      const { base, end, slice } = nextUnitBatch(units, i, file.size);
      const view = await file.slice(base, end).arrayBuffer();
      for (let k = 0; k < slice.length; k++) {
        if (signal?.aborted) throw new DOMException("Aborted", "AbortError");
        if (failure) throw failure;
        const u = slice[k];
        decoder.decode(new EncodedAudioChunk({ type: "key", timestamp: Math.round(((i + k) * frames * 1e6) / track.rate), data: new Uint8Array(view, u.offset - base, u.size) }));
        while (decoder.decodeQueueSize > MAX_QUEUE) await new Promise((r) => setTimeout(r, 2));
      }
      i += slice.length;
      onProgress?.(i / units.length);
    }
    await decoder.flush();
    if (failure) throw failure;
    return resampler.wav();
  } finally {
    if (decoder.state !== "closed") decoder.close();
  }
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
  let wav = null;
  try {
    const head = await readBytes(file, 0, 12);
    const isMp4 = head.byteLength >= 12 && tag(head, 4) === "ftyp";
    const track = isMp4 ? await mp4Track(file) : await adtsTrack(file);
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
