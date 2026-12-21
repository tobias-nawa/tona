# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Compares the engine's image preprocessing with transformers and PIL on real page images.

usage: compare_prep_pages.py <MinerU HF model dir> <mineru_prep_dump binary> <scratch dir> <page.png>...
For each page it checks the pixel tensor and grid of Qwen2VLImageProcessor on the page itself, and the 1036 x 1036
bicubic layout view of mineru_vl_utils (PIL) followed by the processor.
"""

import subprocess
import sys

import numpy as np
from PIL import Image
from transformers import AutoImageProcessor


def engine_prep(binary, scratch, rgb, tag):
    path = f"{scratch}/{tag}.rgb"
    out = f"{scratch}/{tag}.f32"
    rgb.tofile(path)
    h, w, _ = rgb.shape
    res = subprocess.run([binary, "prep", path, str(w), str(h), out], capture_output=True, text=True, check=True)
    grid = tuple(int(v) for v in res.stdout.split())
    return grid, np.fromfile(out, dtype=np.float32)


def report(name, ref, got):
    d = np.abs(ref - got)
    n_far = (d > 1e-6).sum()
    print(f"{name}: max abs diff {d.max():.3g}, mean {d.mean():.3g}, values over 1e-6 apart: {n_far} of {d.size}")
    return d.max()


def main():
    model_dir, binary, scratch, *pages = sys.argv[1:]
    proc = AutoImageProcessor.from_pretrained(model_dir, backend="torchvision")
    worst = 0.0
    for page in pages:
        tag = page.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        img = Image.open(page).convert("RGB")
        ref = proc(images=img, return_tensors="pt")
        gh, gw = ref["image_grid_thw"][0].tolist()[1:]
        grid, got = engine_prep(binary, scratch, np.ascontiguousarray(np.asarray(img)), tag + "-page")
        assert grid == (gh, gw), (grid, (gh, gw))
        worst = max(worst, report(f"{tag} page {img.size} grid {grid}", ref["pixel_values"].numpy().reshape(-1), got))

        layout = img.resize((1036, 1036), Image.Resampling.BICUBIC)
        rgb_in = np.ascontiguousarray(np.asarray(img))
        rgb_in.tofile(f"{scratch}/{tag}.in")
        subprocess.run(
            [
                binary,
                "pil",
                f"{scratch}/{tag}.in",
                str(img.width),
                str(img.height),
                "1036",
                "1036",
                f"{scratch}/{tag}.pil",
            ],
            check=True,
        )
        mine = np.fromfile(f"{scratch}/{tag}.pil", dtype=np.uint8).reshape(1036, 1036, 3)
        diff = np.abs(mine.astype(int) - np.asarray(layout).astype(int))
        print(f"{tag} PIL 1036x1036 resize: pixels differing {(diff > 0).mean():.3g}, max {diff.max()}")
        ref2 = proc(images=layout, return_tensors="pt")
        grid2, got2 = engine_prep(binary, scratch, mine, tag + "-layout")
        assert grid2 == tuple(ref2["image_grid_thw"][0].tolist()[1:])
        worst = max(worst, report(f"{tag} layout view grid {grid2}", ref2["pixel_values"].numpy().reshape(-1), got2))
    print("worst pixel tensor difference:", worst)


main()
