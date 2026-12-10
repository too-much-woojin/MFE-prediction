"""Length-stratified train / val / test split.

    python scripts/make_split.py --data data --out data/split_seed0.npz --train 8000 --val 1000 --test 1000

Within every length the strands are shuffled (seeded) and the first --train go to training, the next --val to
validation and the next --test to test. Indices refer to the concatenation of all lengths in ascending order.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.train import load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data"); ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train", type=int, default=8000); ap.add_argument("--val", type=int, default=1000); ap.add_argument("--test", type=int, default=1000)
    a = ap.parse_args(); out = Path(a.out or Path(a.data) / f"split_seed{a.seed}.npz")
    seqs, y, lengths = load_dataset(a.data); rng = np.random.default_rng(a.seed); tr, va, te = [], [], []
    for L in np.unique(lengths):
        idx = np.where(lengths == L)[0]; rng.shuffle(idx)
        assert len(idx) >= a.train + a.val + a.test, f"length {L}: only {len(idx)} strands"
        tr.append(idx[:a.train]); va.append(idx[a.train:a.train + a.val]); te.append(idx[a.train + a.val:a.train + a.val + a.test])
    tr, va, te = (np.sort(np.concatenate(x)) for x in (tr, va, te))
    np.savez_compressed(out, train=tr, val=va, test=te)
    print(json.dumps({"file": str(out), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)), "lengths": int(len(np.unique(lengths)))}))


if __name__ == "__main__":
    main()
