# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Builds a tiny deterministic Parakeet GGUF (<200 KB) for CPU full-stack audio E2E tests.

Matches the synthetic fixture in engine/models/audio/tests/mini_parakeet_fixture.h so tona-server's
built-in native Parakeet runner transcribes a short 16 kHz WAV clip into "hello" with zero external
libraries. Standard library only.
"""

import struct
from pathlib import Path

MELS = 16
SUB_C = 16
D_MODEL = 32
HEADS = 2
D_FF = 64
PRED_H = 32
VOCAB = 5
EXTRA = 5
VAD_H = 8


def _align32(n: int) -> int:
    return (n + 31) & ~31


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


class _MiniGguf:
    """Minimal GGUF v3 writer supporting F32, F16, and Q8_0 tensors."""

    def __init__(self) -> None:
        self._n_kv = 0
        self._kv = bytearray()
        self._tensors: list[tuple[str, list[int], int, bytes]] = []

    def kv_str(self, key: str, val: str) -> None:
        self._kv += _pack_str(key) + struct.pack("<I", 8) + _pack_str(val)
        self._n_kv += 1

    def kv_i32(self, key: str, val: int) -> None:
        self._kv += _pack_str(key) + struct.pack("<Ii", 5, val)
        self._n_kv += 1

    def kv_f32(self, key: str, val: float) -> None:
        self._kv += _pack_str(key) + struct.pack("<If", 6, val)
        self._n_kv += 1

    def kv_bool(self, key: str, val: bool) -> None:
        self._kv += _pack_str(key) + struct.pack("<IB", 7, 1 if val else 0)
        self._n_kv += 1

    def kv_i32_arr(self, key: str, vals: list[int]) -> None:
        self._kv += _pack_str(key) + struct.pack("<IIQ", 9, 5, len(vals))
        self._kv += struct.pack(f"<{len(vals)}i", *vals)
        self._n_kv += 1

    def kv_str_arr(self, key: str, vals: list[str]) -> None:
        self._kv += _pack_str(key) + struct.pack("<IIQ", 9, 8, len(vals))
        for item in vals:
            self._kv += _pack_str(item)
        self._n_kv += 1

    def tensor_f32(self, name: str, dims: list[int], vals: list[float]) -> None:
        self._tensors.append((name, dims, 0, struct.pack(f"<{len(vals)}f", *vals)))

    def tensor_f16(self, name: str, dims: list[int], vals: list[float]) -> None:
        self._tensors.append((name, dims, 1, struct.pack(f"<{len(vals)}e", *vals)))

    def tensor_q8(self, name: str, k: int, n: int, fill_val: float) -> None:
        d = abs(fill_val) / 127.0
        qv = 0 if fill_val == 0.0 else (127 if fill_val > 0.0 else -127)
        block = struct.pack("<e32b", d, *([qv] * 32))
        self._tensors.append((name, [k, n], 8, block * (n * (k // 32))))

    def write(self, out_path: Path) -> Path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        header = bytearray(b"GGUF")
        header += struct.pack("<IQQ", 3, len(self._tensors), self._n_kv)
        header += self._kv
        offset = 0
        for name, dims, gtype, raw in self._tensors:
            header += _pack_str(name) + struct.pack("<I", len(dims))
            header += struct.pack(f"<{len(dims)}Q", *dims)
            header += struct.pack("<IQ", gtype, offset)
            offset += _align32(len(raw))
        header += b"\x00" * (_align32(len(header)) - len(header))
        with out_path.open("wb") as fh:
            fh.write(header)
            for _, _, _, raw in self._tensors:
                fh.write(raw)
                pad = _align32(len(raw)) - len(raw)
                if pad:
                    fh.write(b"\x00" * pad)
        return out_path


def _add_hparams(g: _MiniGguf) -> None:
    g.kv_str("general.architecture", "parakeet")
    g.kv_i32("stt.frontend.sample_rate", 16000)
    g.kv_i32("stt.frontend.n_fft", 512)
    g.kv_i32("stt.frontend.win_length", 400)
    g.kv_i32("stt.frontend.hop_length", 160)
    g.kv_i32("stt.frontend.num_mels", MELS)
    g.kv_f32("stt.frontend.pre_emphasis", 0.97)
    g.kv_f32("stt.frontend.f_min", 0.0)
    g.kv_f32("stt.frontend.f_max", 8000.0)
    g.kv_i32("stt.parakeet.encoder.n_layers", 1)
    g.kv_i32("stt.parakeet.encoder.d_model", D_MODEL)
    g.kv_i32("stt.parakeet.encoder.n_heads", HEADS)
    g.kv_i32("stt.parakeet.encoder.d_ff", D_FF)
    g.kv_i32("stt.parakeet.encoder.conv_kernel", 5)
    g.kv_i32("stt.parakeet.encoder.subsampling_factor", 8)
    g.kv_i32("stt.parakeet.encoder.subsampling_channels", SUB_C)
    g.kv_bool("stt.parakeet.encoder.xscaling", False)
    g.kv_i32("stt.parakeet.predictor.hidden", PRED_H)
    g.kv_i32("stt.parakeet.predictor.n_layers", 2)
    g.kv_i32("stt.parakeet.predictor.vocab", VOCAB)
    g.kv_i32("tokenizer.ggml.blank_token_id", 4)
    g.kv_i32("tokenizer.ggml.unknown_token_id", 0)
    g.kv_i32("stt.parakeet.joint.hidden", PRED_H)
    g.kv_i32("stt.parakeet.joint.num_extra_outputs", EXTRA)
    g.kv_i32_arr("stt.parakeet.tdt.durations", [0, 1, 2, 3, 4])
    g.kv_i32("stt.parakeet.tdt.max_symbols", 4)
    g.kv_i32("stt.parakeet.vad.hidden", VAD_H)
    g.kv_i32("stt.parakeet.vad.context_kernel", 3)
    g.kv_f32("stt.parakeet.segmenter.max_segment_seconds", 30.0)
    g.kv_f32("stt.parakeet.segmenter.min_segment_seconds", 1.0)
    g.kv_f32("stt.parakeet.segmenter.min_pause_seconds", 0.2)
    g.kv_f32("stt.parakeet.segmenter.scan_block_seconds", 120.0)
    g.kv_str_arr("tokenizer.ggml.tokens", ["<unk>", "\u2581hello", "\u2581tona", "!", "<blank>"])


def _add_encoder(g: _MiniGguf) -> None:
    g.tensor_f32("enc.pre_encode.conv.0.weight", [3, 3, 1, SUB_C], [0.05] * (9 * SUB_C))
    g.tensor_f32("enc.pre_encode.conv.0.bias", [SUB_C], [0.01] * SUB_C)
    g.tensor_f32("enc.pre_encode.conv.2.weight", [3, 3, 1, SUB_C], [0.05] * (9 * SUB_C))
    g.tensor_f32("enc.pre_encode.conv.2.bias", [SUB_C], [0.0] * SUB_C)
    g.tensor_f32("enc.pre_encode.conv.3.weight", [1, 1, SUB_C, SUB_C], [0.02] * (SUB_C * SUB_C))
    g.tensor_f32("enc.pre_encode.conv.3.bias", [SUB_C], [0.0] * SUB_C)
    g.tensor_f32("enc.pre_encode.conv.5.weight", [3, 3, 1, SUB_C], [0.05] * (9 * SUB_C))
    g.tensor_f32("enc.pre_encode.conv.5.bias", [SUB_C], [0.0] * SUB_C)
    g.tensor_f32("enc.pre_encode.conv.6.weight", [1, 1, SUB_C, SUB_C], [0.02] * (SUB_C * SUB_C))
    g.tensor_f32("enc.pre_encode.conv.6.bias", [SUB_C], [0.0] * SUB_C)
    g.tensor_q8("enc.pre_encode.out.weight", SUB_C * 2, D_MODEL, 0.05)
    g.tensor_f32("enc.pre_encode.out.bias", [D_MODEL], [0.0] * D_MODEL)

    p = "enc.blocks.0."
    for norm in ("norm_ff1", "norm_attn", "norm_conv", "norm_ff2", "norm_out"):
        g.tensor_f32(f"{p}{norm}.weight", [D_MODEL], [1.0] * D_MODEL)
        g.tensor_f32(f"{p}{norm}.bias", [D_MODEL], [0.0] * D_MODEL)
    g.tensor_q8(f"{p}ff1.linear1.weight", D_MODEL, D_FF, 0.02)
    g.tensor_q8(f"{p}ff1.linear2.weight", D_FF, D_MODEL, 0.02)
    for proj in ("linear_q", "linear_k", "linear_v", "linear_out", "linear_pos"):
        g.tensor_q8(f"{p}attn.{proj}.weight", D_MODEL, D_MODEL, 0.02)
    g.tensor_f32(f"{p}attn.pos_bias_u", [D_MODEL // HEADS, HEADS], [0.01] * D_MODEL)
    g.tensor_f32(f"{p}attn.pos_bias_v", [D_MODEL // HEADS, HEADS], [0.01] * D_MODEL)
    g.tensor_f16(f"{p}conv.pointwise1.weight", [1, D_MODEL, 2 * D_MODEL], [0.02] * (2 * D_MODEL * D_MODEL))
    g.tensor_f32(f"{p}conv.depthwise.weight", [5, 1, D_MODEL], [0.05] * (5 * D_MODEL))
    g.tensor_f16(f"{p}conv.pointwise2.weight", [1, D_MODEL, D_MODEL], [0.02] * (D_MODEL * D_MODEL))
    g.tensor_f32(f"{p}conv.bn.weight", [D_MODEL], [1.0] * D_MODEL)
    g.tensor_f32(f"{p}conv.bn.bias", [D_MODEL], [0.0] * D_MODEL)
    g.tensor_f32(f"{p}conv.bn.running_mean", [D_MODEL], [0.0] * D_MODEL)
    g.tensor_f32(f"{p}conv.bn.running_var", [D_MODEL], [1.0] * D_MODEL)
    g.tensor_q8(f"{p}ff2.linear1.weight", D_MODEL, D_FF, 0.02)
    g.tensor_q8(f"{p}ff2.linear2.weight", D_FF, D_MODEL, 0.02)


def _add_head(g: _MiniGguf) -> None:
    g.tensor_q8("pred.embed.weight", PRED_H, VOCAB, 0.05)
    for layer in range(2):
        lp = f"pred.lstm.{layer}."
        g.tensor_q8(f"{lp}Wx", PRED_H, 4 * PRED_H, 0.02)
        g.tensor_q8(f"{lp}Wh", PRED_H, 4 * PRED_H, 0.02)
        g.tensor_f32(f"{lp}bias", [4 * PRED_H], [0.0] * (4 * PRED_H))
    g.tensor_q8("joint.enc.weight", D_MODEL, PRED_H, 0.01)
    g.tensor_f32("joint.enc.bias", [PRED_H], [0.0] * PRED_H)
    g.tensor_q8("joint.pred.weight", PRED_H, PRED_H, 0.01)
    g.tensor_f32("joint.pred.bias", [PRED_H], [0.0] * PRED_H)
    g.tensor_q8("joint.out.weight", PRED_H, VOCAB + EXTRA, 0.001)
    j_bias = [0.0] * (VOCAB + EXTRA)
    j_bias[1] = 5.0
    j_bias[VOCAB + 2] = 5.0
    g.tensor_f32("joint.out.bias", [VOCAB + EXTRA], j_bias)
    g.tensor_f32("vad.proj.weight", [1, D_MODEL, VAD_H], [0.02] * (D_MODEL * VAD_H))
    g.tensor_f32("vad.proj.bias", [VAD_H], [0.0] * VAD_H)
    g.tensor_f32("vad.ctx.weight", [3, VAD_H, VAD_H], [0.02] * (3 * VAD_H * VAD_H))
    g.tensor_f32("vad.ctx.bias", [VAD_H], [0.0] * VAD_H)
    g.tensor_f32("vad.out.weight", [1, VAD_H], [0.05] * VAD_H)
    g.tensor_f32("vad.out.bias", [1], [0.0])


def build_mini_parakeet_gguf(out_path: Path) -> Path:
    """Writes a tiny synthetic Parakeet GGUF to out_path and returns it."""
    g = _MiniGguf()
    _add_hparams(g)
    _add_encoder(g)
    _add_head(g)
    return g.write(out_path)
