# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Pairs the dumped request bodies of a run with the "Request [...]" rows of its server log.

A request refused with HTTP 400 (prompt longer than the window) has a dump and a POST line, and, in logs of older
servers, no Request row, so the counts differ. The server logs no file name, so the pairing uses what both sides
know: a dump exists before its request is served (start = end - prefill - generation, from the row), and its size in
characters follows the prompt tokens. Rows in order of service start take dumps in order of arrival, each with a
size and a time that fit. The pairing is used only when it is the only such alignment for every line (tokens =
ratio * characters + offset) of a grid, at the smallest tolerance that allows any alignment, and when the next
tolerance gives the same one. Otherwise it raises PairingError: no guess.
"""

import re

POST = re.compile(r"^\d\d:\d\d:\d\d POST /v1/messages \S+ (\d+)")
# prompt tokens = ratio * characters + offset: the fixed part of the prompt (tools, system) is denser than the history
FITS = [(0.25 + 0.005 * k, -10000 + 500 * m) for k in range(31) for m in range(41)]
TOLERANCES = [0.02 + 0.005 * k for k in range(8)]
SLACK_S = 3.0  # clock second truncation of the log and of the dump time


class PairingError(Exception):
    pass


def post_statuses(path):
    with open(path, errors="replace") as f:
        return [int(m[1]) for m in (POST.match(line) for line in f) if m]


def valid_pairs(rows, dumps, fit, tolerance):
    """valid[j] = the dumps row j could be: size within the tolerance and the dump there before service started."""
    valid = []
    for r in rows:
        start = r["end_s"] - r["ttft"] - r["gen_s"]  # a refused request: its end is its arrival
        valid.append(
            {
                i
                for i, d in enumerate(dumps)
                if abs(d["chars"] * fit[0] + fit[1] - r["prompt"]) <= tolerance * r["prompt"]
                and d["arrival_s"] <= start + SLACK_S
            }
        )
    return valid


def alignments(valid, n_dumps):
    """Ways (capped at 2) to give the rows, in order, increasing dump indexes that each allows, and one of them."""
    n = len(valid)
    ways = [[0] * (n_dumps + 1) for _ in range(n + 1)]  # ways[j][i]: rows j.. matched with dumps i..
    ways[n] = [1] * (n_dumps + 1)
    for j in range(n - 1, -1, -1):
        for i in range(n_dumps - 1, -1, -1):
            ways[j][i] = min(2, ways[j][i + 1] + (ways[j + 1][i + 1] if i in valid[j] else 0))
    if ways[0][0] == 0:
        return 0, None
    out, i = [], 0
    for j in range(n):
        while not (i in valid[j] and ways[j + 1][i + 1] > 0):
            i += 1
        out.append(i)
        i += 1
    return ways[0][0], out


def pair_at(rows, dumps, tolerance):
    """The set of alignments over the grid at one tolerance (empty: none); PairingError when one line has two."""
    found = set()
    for fit in FITS:
        count, assign = alignments(valid_pairs(rows, dumps, fit, tolerance), len(dumps))
        if count > 1:
            raise PairingError(f"the pairing of dumps and rows is not unique at tolerance {tolerance:.3f}")
        if count == 1:
            found.add(tuple(assign))
    return found


def pair(rows, dumps, refused, check=False):
    """Dump index of each row (rows in order of service start), or PairingError.

    `refused` is the number of requests that got no row. With no refusals the rows and dumps are taken in order
    unless `check` asks for the alignment to be verified."""
    if len(dumps) != len(rows) + refused:
        raise PairingError(f"{len(dumps)} dumps, {len(rows)} rows, {refused} refused: the counts do not agree")
    if refused == 0 and not check:
        return list(range(len(rows)))
    for k, tolerance in enumerate(TOLERANCES):
        found = pair_at(rows, dumps, tolerance)
        if not found:
            continue
        if len(found) > 1:
            raise PairingError(f"two different pairings of dumps and rows at tolerance {tolerance:.3f}")
        again = pair_at(rows, dumps, TOLERANCES[k + 1]) if k + 1 < len(TOLERANCES) else found
        if again != found:
            raise PairingError("the pairing of dumps and rows changes with the next tolerance: not safe")
        return list(next(iter(found)))
    raise PairingError("no pairing of dumps and rows fits their sizes and times")
