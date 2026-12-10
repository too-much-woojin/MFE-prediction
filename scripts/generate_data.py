"""Build the synthetic dataset: random strands per length + NUPACK MFE labels.

    python scripts/generate_data.py --out data --min-len 50 --max-len 250 --n 10000 --procs 32

Writes data/seq/{L}.csv and data/mfe/{L}.csv for every length; lengths whose files already hold --n rows are skipped,
so the script can be interrupted and re-run.
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mfe.data import generate_sequences, nupack_mfe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data"); ap.add_argument("--min-len", type=int, default=50); ap.add_argument("--max-len", type=int, default=250)
    ap.add_argument("--n", type=int, default=10000); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    seq_dir, mfe_dir = Path(a.out) / "seq", Path(a.out) / "mfe"; seq_dir.mkdir(parents=True, exist_ok=True); mfe_dir.mkdir(parents=True, exist_ok=True)
    for L in range(a.min_len, a.max_len + 1):
        fs, fm = seq_dir / f"{L}.csv", mfe_dir / f"{L}.csv"
        if fs.exists() and fm.exists() and sum(1 for _ in open(fs)) == a.n and sum(1 for _ in open(fm)) == a.n:
            continue
        t = time.time(); seqs = generate_sequences(a.n, L, seed=a.seed); y = nupack_mfe(seqs, procs=a.procs)
        fs.write_text("\n".join(seqs) + "\n"); fm.write_text("\n".join(f"{v:.6f}" for v in y) + "\n")
        print(f"L={L}: {a.n} strands, mean MFE {sum(y)/len(y):.2f} kcal/mol, {time.time()-t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
