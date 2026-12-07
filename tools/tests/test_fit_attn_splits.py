# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/fit_attn_splits.py on a synthetic sweep whose times come from the model itself."""

import fit_attn_splits as F

TRUE = (5.0, 0.2, 0.6, 0.01, 4)
SMS, BANDWIDTH = 36, 448.0
COUNTS = (16, 32, 64, 128)


def sweep_rows():
    rows = []
    for kind, hd in (("dense256", 256), ("dense128", 128)):
        for n_kv in (2, 8):
            for ctx, nb in ((2048, 4), (16384, 1), (16384, 4)):
                for s in COUNTS:
                    row = (kind, n_kv * 4, n_kv, hd, ctx, nb, s, 0.0)
                    rows.append((*row[:7], F.predicted_us(TRUE, SMS, BANDWIDTH, row)))
    return rows


def write_csv(path, rows):
    lines = [f"# tona-attn-sweep sms={SMS} bandwidth_gbs={BANDWIDTH}", "kind,n_head,n_kv,head_dim,ctx,nb,splits,ms"]
    lines += [",".join(str(v) for v in r[:7]) + f",{r[7] / 1000.0}" for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_load_reads_header_and_rows(tmp_path):
    rows = sweep_rows()
    write_csv(tmp_path / "a.csv", rows)
    sms, bandwidth, loaded = F.load(str(tmp_path / "a.csv"))
    assert (sms, bandwidth, len(loaded)) == (SMS, BANDWIDTH, len(rows))
    assert abs(loaded[0][7] - rows[0][7]) < 1e-6


def test_true_coefficients_pick_the_best_count():
    rows = sweep_rows()
    mean, worst = F.cost(TRUE, SMS, BANDWIDTH, rows)
    assert mean == 1.0 and worst == 1.0
    assert F.layout_cost(TRUE, SMS, BANDWIDTH, rows) == 1.0


def test_fixed_count_is_never_better_than_the_best():
    rows = sweep_rows()
    assert all(F.fixed_cost(c, rows) >= 1.0 for c in (32, 64, 128))


def test_fit_is_seeded_and_close_to_the_best():
    rows = sweep_rows()
    a, b = F.fit(SMS, BANDWIDTH, rows, tries=200), F.fit(SMS, BANDWIDTH, rows, tries=200)
    assert a == b  # same seed, same numbers
    assert F.cost(a, SMS, BANDWIDTH, rows)[0] < 1.2


def test_main_prints_fit_and_check(tmp_path, monkeypatch, capsys):
    write_csv(tmp_path / "a.csv", sweep_rows())
    monkeypatch.setattr(F, "fit", lambda *_args, **_kw: TRUE)
    monkeypatch.setattr("sys.argv", ["fit_attn_splits.py", str(tmp_path / "a.csv")])
    assert F.main() == 0
    out = capsys.readouterr().out
    assert "fit on" in out and "model mean 1.000" in out


def test_main_without_arguments_prints_usage(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["fit_attn_splits.py"])
    assert F.main() == 2
    assert "Usage" in capsys.readouterr().out
