"""Sequence encoding, synthetic data generation and NUPACK labels.

Dataset layout (one pair of files per strand length L):
    data/seq/{L}.csv   one strand per line, no header
    data/mfe/{L}.csv   one energy per line (kcal/mol, NUPACK sign: more negative = more stable), no header
"""
import itertools
import multiprocessing as mp
import numpy as np

ONEHOT_MAP = {"A": 0, "C": 1, "G": 2, "T": 3}
NUPACK_SETTINGS = dict(material="dna04", ensemble="stacking", celsius=37.0, sodium=1.0, magnesium=0.0)
BASES = np.array(list("ACGT"))


def encode_onehot(seqs, max_len=250):
    """List of strands -> (N, max_len, 4) uint8 one-hot; positions beyond the strand length are all-zero rows."""
    n = len(seqs)
    buf = "".join(str(s).upper()[:max_len].ljust(max_len, "N") for s in seqs).encode("ascii", "replace")
    codes = np.frombuffer(buf, dtype=np.uint8).reshape(n, max_len)
    lut = np.full(256, 4, dtype=np.uint8)
    for ch, j in ONEHOT_MAP.items():
        lut[ord(ch)] = j
    idx = lut[codes]
    out = np.zeros((n, max_len, 4), dtype=np.uint8)
    rows, cols = np.nonzero(idx < 4)
    out[rows, cols, idx[rows, cols]] = 1
    return out


# --------------------------------------------------------------------------- random strands
def _sample_no_homopolymer(n, L, rng, max_run=3):
    """n strands of length L (integer codes); at every position a uniform draw among the bases that keep runs <= max_run."""
    s = np.empty((n, L), dtype=np.int8)
    s[:, :max_run] = rng.integers(0, 4, size=(n, max_run))
    for i in range(max_run, L):
        last = s[:, i - 1]
        blocked = np.all(s[:, i - max_run:i] == last[:, None], axis=1)
        free = rng.integers(0, 4, size=n); r3 = rng.integers(0, 3, size=n)
        s[:, i] = np.where(blocked, r3 + (r3 >= last), free)
    return s


def generate_sequences(n, L, seed=0, gc_min=0.45, gc_max=0.55, max_run=3):
    """n distinct random strands of length L with homopolymer runs <= max_run and GC fraction in [gc_min, gc_max]."""
    rng = np.random.default_rng([seed, L]); out, seen = [], set()
    while len(out) < n:
        s = _sample_no_homopolymer(max(n - len(out), 2000), L, rng, max_run)
        gc = ((s == 1) | (s == 2)).sum(1) / L
        for row in s[(gc >= gc_min) & (gc <= gc_max)]:
            seq = "".join(BASES[row])
            if seq not in seen:
                seen.add(seq); out.append(seq)
                if len(out) == n:
                    break
    return out


def max_homopolymer(seq):
    return max(len(list(g)) for _, g in itertools.groupby(seq))


def gc_fraction(seq):
    return (seq.count("G") + seq.count("C")) / len(seq)


# --------------------------------------------------------------------------- NUPACK labels
_model = None


def _init_worker():
    global _model
    import nupack
    nupack.config.threads = 1; nupack.config.parallelism = False
    _model = nupack.Model(**NUPACK_SETTINGS)


def _mfe_one(seq):
    from nupack import mfe
    return float(mfe(strands=[seq], model=_model)[0].energy)


def nupack_mfe(seqs, procs=1, chunksize=16):
    """Minimum free energy (kcal/mol) of each strand with NUPACK 4 (dna04, stacking, 37 C, 1 M Na+).
    With procs > 1 the work is spread over single-threaded worker processes."""
    if procs <= 1:
        _init_worker(); return [_mfe_one(s) for s in seqs]
    with mp.get_context("spawn").Pool(procs, initializer=_init_worker) as pool:
        return pool.map(_mfe_one, seqs, chunksize=chunksize)
