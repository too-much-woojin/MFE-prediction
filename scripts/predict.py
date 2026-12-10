"""Predict MFE for strands in a text file (one strand per line).

    python scripts/predict.py --model runs/conformer_inception_s0/best_val_r2.h5 --input strands.txt --output pred.csv
"""
import argparse, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--input", required=True); ap.add_argument("--output", default="pred.csv")
    ap.add_argument("--batch", type=int, default=1024); ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from mfe.models import load_model
    from mfe.data import encode_onehot
    model = load_model(a.model); seq_len = model.input_shape[1]; dtype = model.inputs[0].dtype
    seqs = [l.strip() for l in open(a.input) if l.strip()]
    assert max(len(s) for s in seqs) <= seq_len, f"strands longer than the model input ({seq_len} nt)"
    p = model.predict(tf.constant(encode_onehot(seqs, seq_len), dtype=dtype), batch_size=a.batch, verbose=0).reshape(-1)
    pd.DataFrame({"seq": seqs, "length": [len(s) for s in seqs], "mfe_pred": p}).to_csv(a.output, index=False)
    print(f"{len(seqs)} strands -> {a.output}")


if __name__ == "__main__":
    main()
