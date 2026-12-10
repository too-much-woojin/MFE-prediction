"""Score a checkpoint on the test split (overall and per length).

    python scripts/evaluate.py --model runs/conformer_inception_s0/best_val_r2.h5 --data data --split data/split_seed0.npz
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", default="data"); ap.add_argument("--split", default="data/split_seed0.npz")
    ap.add_argument("--subset", default="test", choices=["train", "val", "test"]); ap.add_argument("--out", default=None); ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from mfe.models import load_model
    from mfe.data import encode_onehot
    from mfe.metrics import all_metrics
    seqs, y, lengths = load_dataset(a.data); idx = np.load(a.split)[a.subset]
    model = load_model(a.model); seq_len = model.input_shape[1]
    p = model.predict(tf.constant(encode_onehot(seqs[idx], seq_len), dtype=model.inputs[0].dtype), batch_size=1024, verbose=0).reshape(-1)
    overall = all_metrics(y[idx], p)
    per_len = pd.DataFrame([{"length": int(L), **all_metrics(y[idx][lengths[idx] == L], p[lengths[idx] == L])} for L in np.unique(lengths[idx])])
    overall["r2_mean_per_length"] = float(per_len.r2.mean()); overall["mre_mean_per_length"] = float(per_len.mre.mean())
    print(json.dumps(overall, indent=1))
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"seq": seqs[idx], "length": lengths[idx], "y_true": y[idx], "y_pred": p}).to_csv(Path(a.out) / f"pred_{a.subset}.csv", index=False)
        per_len.to_csv(Path(a.out) / f"per_length_{a.subset}.csv", index=False); json.dump(overall, open(Path(a.out) / f"metrics_{a.subset}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
