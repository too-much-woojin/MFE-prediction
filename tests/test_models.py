"""Smoke test: every architecture builds, runs a forward pass and has the expected parameter count."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tensorflow as tf
from mfe.models import build_model, input_dtype
from mfe.data import encode_onehot

EXPECTED = {"conformer": 976_625, "conformer_inception": 1_049_777, "bilstm_transformer": 853_505}


def test_build_and_forward():
    X = encode_onehot(["ACGT" * 30, "GATTACA" * 20], 250)
    for arch, n in EXPECTED.items():
        m = build_model(arch, 250)
        assert m.count_params() == n, (arch, m.count_params(), n)
        p = m.predict(tf.constant(X, dtype=input_dtype(arch)), verbose=0)
        assert p.shape == (2, 1) and np.all(np.isfinite(p))


if __name__ == "__main__":
    test_build_and_forward(); print("ok")
