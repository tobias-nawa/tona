"""tools/fit_gate.py on a synthetic dump: a true router that differs from the stale gate by a low-rank term is found,
and the sidecar file has the layout of engine/backend/cuda/gate_sidecar.h."""

import re
import struct

import pytest

np = pytest.importorskip("numpy")

import fit_gate  # noqa: E402

D, E, LAYERS, RANK = 48, 128, 5, 6


def write_dump(path, n_passes=120, tokens=3, seed=0):
    rng = np.random.default_rng(seed)
    w_stale = [rng.normal(size=(D, E)) for _ in range(LAYERS)]
    u = [rng.normal(size=(D, RANK)) * 0.9 for _ in range(LAYERS)]
    v = [rng.normal(size=(RANK, E)) for _ in range(LAYERS)]
    with open(path, "wb") as fh:
        fh.write(fit_gate.DUMP_MAGIC + struct.pack("<QIII", 0x1234, D, E, LAYERS))
        for _ in range(n_passes):
            xs = [rng.normal(size=(tokens, D)) for _ in range(LAYERS)]
            prev_true = None
            for layer in range(LAYERS - 1):
                stale = xs[layer] @ w_stale[layer]
                true_next = stale + xs[layer] @ u[layer] @ v[layer]
                # the true logits of layer l are those the previous pair produced (zero for layer 0)
                true_here = xs[layer] @ w_stale[layer] if layer == 0 else prev_true
                prev_true = true_next
                fh.write(struct.pack("<ii", layer, tokens))
                for a in (xs[layer], true_here, stale):
                    fh.write(a.astype(np.float16).tobytes())


def test_dump_is_parsed_into_passes(tmp_path):
    path = tmp_path / "dump.bin"
    write_dump(path, n_passes=10)
    dump = fit_gate.read_dump(path)
    assert (dump.d, dump.n_expert, dump.n_layer, dump.model_hash) == (D, E, LAYERS, 0x1234)
    assert len(dump.passes) == 10
    assert [r[1] for r in dump.passes[0]] == list(range(LAYERS - 1))


def test_fit_improves_recall_and_writes_the_sidecar_layout(tmp_path, capsys):
    path = tmp_path / "dump.bin"
    write_dump(path)
    out = tmp_path / "m.gguf.gate"
    args = type("A", (), {"dump": str(path), "out": str(out), "rank": RANK, "stride": 1})()
    fit_gate.cmd_fit(args)
    said = re.search(r"stale ([\d.]+) %, rank \d+ ([\d.]+) %", capsys.readouterr().out)
    assert said and float(said.group(2)) > float(said.group(1)) + 4.0
    data = out.read_bytes()
    assert data[:8] == fit_gate.GATE_MAGIC
    rank, d, e, pairs = struct.unpack("<IIII", data[8:24])
    assert (rank, d, e, pairs) == (RANK, D, E, LAYERS - 1)
    assert struct.unpack("<Q", data[24:32])[0] == 0x1234
    assert len(data) == 32 + 2 * pairs * (rank * d + e * rank)
