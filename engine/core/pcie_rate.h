// Copyright the Tona contributors.
// SPDX-License-Identifier: MIT
// What a PCIe link carries per direction, from the generation and width that the driver reports.
#pragma once

namespace tona {

// Bytes per second of a link of `gen` (1 to 6) and `width` lanes: the transfer rate per lane (2.5 GT/s for generation
// 1, doubling up to generation 2; 8 GT/s for generation 3, doubling after) times the line code (8b/10b up to generation
// 2, 128b/130b after) over eight bits. 0 when the link is not known.
inline double pcie_bytes_per_s(int gen, int width) {
    if (gen < 1 || width < 1) return 0.0;
    double gt = gen <= 2 ? 2.5 : 8.0;
    for (int g = gen <= 2 ? 1 : 3; g < gen; g++) gt *= 2.0;
    const double coding = gen <= 2 ? 8.0 / 10.0 : 128.0 / 130.0;
    return gt * 1e9 * coding / 8.0 * width;
}

}  // namespace tona
