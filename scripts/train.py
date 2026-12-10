"""Train one model.

    python scripts/train.py --arch conformer_inception --data data --split data/split_seed0.npz --epochs 150 --out runs/conformer_inception

Recipe used for the reported results: Adam, constant learning rate 1e-4, batch 128, 150 epochs, input padded to 250 nt,
checkpoint selected on validation R^2. The script resumes from <out>/last.h5 if it exists.
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def load_dataset(data_dir):
    """All lengths in ascending order -> (seqs, y, lengths)."""
    seq_dir, mfe_dir = Path(data_dir) / "seq", Path(data_dir) / "mfe"; seqs, y, lengths = [], [], []
    for f in sorted(seq_dir.glob("*.csv"), key=lambda p: int(p.stem)):
        s = [l.strip() for l in open(f) if l.strip()]; e = [float(l) for l in open(mfe_dir / f.name) if l.strip()]
        assert len(s) == len(e), f.name
        seqs += s; y += e; lengths += [int(f.stem)] * len(s)
    return np.array(seqs), np.array(y, dtype=np.float32), np.array(lengths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["conformer", "conformer_inception", "bilstm_transformer"])
    ap.add_argument("--data", default="data"); ap.add_argument("--split", default="data/split_seed0.npz"); ap.add_argument("--out", default=None)
    ap.add_argument("--seq-len", type=int, default=250); ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--gpu", default=None)
    a = ap.parse_args()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    from mfe.models import build_model, load_model, input_dtype
    from mfe.losses import custom_loss, r2, mre
    from mfe.data import encode_onehot
    from mfe.metrics import all_metrics
    np.random.seed(a.seed); tf.random.set_seed(a.seed)
    out = Path(a.out or f"runs/{a.arch}_s{a.seed}"); out.mkdir(parents=True, exist_ok=True)
    seqs, y, lengths = load_dataset(a.data); sp = np.load(a.split); tr, va, te = sp["train"], sp["val"], sp["test"]
    assert lengths.max() <= a.seq_len
    X = encode_onehot(seqs, a.seq_len); dtype = input_dtype(a.arch)

    def ds(idx, batch, shuffle):
        Xi, yi = tf.constant(X[idx]), tf.constant(y[idx]); d = tf.data.Dataset.range(len(idx))
        if shuffle:
            d = d.shuffle(len(idx), seed=a.seed, reshuffle_each_iteration=True)
        return d.batch(batch).map(lambda i: (tf.cast(tf.gather(Xi, i), dtype), tf.gather(yi, i)), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    last, hist = out / "last.h5", out / "history.csv"; initial_epoch, best = 0, None
    if last.exists() and hist.exists():
        model = load_model(last, compile=True); h = pd.read_csv(hist).drop_duplicates("epoch", keep="last")
        initial_epoch, best = int(h.epoch.max()) + 1, float(h.val_r2.max()); print(f"resumed at epoch {initial_epoch}")
    else:
        model = build_model(a.arch, a.seq_len)
        model.compile(optimizer=tf.keras.optimizers.Adam(a.lr), loss=custom_loss, metrics=[r2, mre])
    json.dump({**vars(a), "params": int(model.count_params()), "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te))}, open(out / "config.json", "w"), indent=1)
    print(f"{a.arch}: {model.count_params():,} parameters, train {len(tr):,} val {len(va):,} test {len(te):,}", flush=True)

    class TestEveryEpoch(tf.keras.callbacks.Callback):
        def __init__(self):
            super().__init__(); self.Xt = tf.constant(X[te], dtype=dtype); self.csv = out / "test_history.csv"
        def on_epoch_end(self, epoch, logs=None):
            p = self.model.predict(self.Xt, batch_size=1024, verbose=0).reshape(-1); m = all_metrics(y[te], p)
            pd.DataFrame([{"epoch": epoch, **m, "val_r2": (logs or {}).get("val_r2")}]).to_csv(self.csv, mode="a", header=not self.csv.exists(), index=False)
            print(f"[test] epoch {epoch}: R2 {m['r2']:.4f}  MRE {m['mre']:.4f}  MAE {m['mae']:.3f}", flush=True)

    class SaveLast(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            self.model.save(str(last)); (out / "epochs").mkdir(exist_ok=True); self.model.save_weights(str(out / "epochs" / f"epoch_{epoch:03d}.h5"))

    cbs = [tf.keras.callbacks.CSVLogger(str(hist), append=True), TestEveryEpoch(),
           tf.keras.callbacks.ModelCheckpoint(str(out / "best_val_r2.h5"), monitor="val_r2", mode="max", save_best_only=True, initial_value_threshold=best),
           SaveLast(), tf.keras.callbacks.TerminateOnNaN()]
    model.fit(ds(tr, a.batch, True), validation_data=ds(va, 1024, False), epochs=a.epochs, initial_epoch=initial_epoch, callbacks=cbs, verbose=2)
    model.save(str(out / "final.h5"))


if __name__ == "__main__":
    main()
