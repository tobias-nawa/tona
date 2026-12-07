# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""tools/logits_compare.py: a dump padded beyond the tokenizer vocabulary is cut to the common width."""

import logits_compare
import numpy as np
import pytest


def test_padding_of_neg_inf_is_cut():
    ref = np.random.default_rng(1).normal(size=(3, 10))
    padded = np.concatenate([ref, np.full((3, 4), -np.inf)], axis=1)
    r, o = logits_compare.crop_to_common(ref, padded)
    assert r.shape == o.shape == (3, 10)
    assert logits_compare.compare(r, o)["mean KL"] == 0.0
    r, o = logits_compare.crop_to_common(padded, ref)
    assert r.shape == o.shape == (3, 10)


def test_finite_extra_columns_are_refused():
    ref = np.zeros((2, 5))
    wide = np.zeros((2, 8))
    with pytest.raises(ValueError):
        logits_compare.crop_to_common(ref, wide)


def test_shared_padding_is_dropped():
    ref = np.random.default_rng(2).normal(size=(3, 6))
    padded = np.concatenate([ref, np.full((3, 2), -np.inf)], axis=1)
    r, o = logits_compare.crop_to_common(padded, padded)
    assert r.shape == (3, 6)
    assert logits_compare.compare(r, o)["mean KL"] == 0.0
