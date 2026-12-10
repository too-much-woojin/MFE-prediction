# Fast MFE prediction for DNA data storage oligos

Deep-learning regressors that predict the minimum free energy (MFE, kcal/mol) of a single DNA strand directly from
its sequence. They are trained on NUPACK labels and are meant to replace the thermodynamic calculation inside
encoding pipelines, where tens of thousands of candidate oligos have to be screened for secondary structure.
A trained model scores 10,000 strands of 150–250 nt in about two seconds on one GPU; NUPACK needs well over a
minute on one CPU core for the same set.

This repository contains everything needed to rebuild the models, the synthetic training data and the numbers
reported in the paper: model definitions, the loss, the data generator, the training / evaluation scripts and the
trained checkpoints.

> **Status.** The manuscript describing this work is currently under review at *Scientific Reports*
> (submitted 2026). The code and checkpoints are released ahead of publication so that reviewers and readers can
> reproduce the results. If you build on this work before the paper appears, please cite this repository
> (see [Citation](#citation)) and let me know; the reference will be updated once the article is published.

## Models

| name | input | architecture | parameters |
|---|---|---|---|
| `conformer` | one-hot, padded to 250 nt | token embedding (A/C/G/T/PAD) → 3 Conformer blocks, convolution module with one depthwise kernel of width 127 → masked attention pooling → MLP head | 976,625 |
| `conformer_inception` | same | as above, but the convolution module runs four depthwise kernels (15 / 31 / 63 / 127) in parallel and merges them with a pointwise convolution | 1,049,777 |
| `bilstm_transformer` | one-hot, padded to 250 nt | BiLSTM(64) → Transformer block → attention pooling → MLP head (the layout of Lin et al. 2023, re-implemented as a baseline) | 853,505 |

Conformer block: `x + ½·FFN(x)` → `x + MHSA(LN(x))` → `x + Conv(x)` → `x + ½·FFN(x)` → `LN`.
The self-attention carries a learned relative-position term, so the block has no absolute positional encoding.
Padding is handled explicitly: the embedding has a fifth PAD token and the final pooling masks padded positions.
Without this a padded position looks like an `A` to the model, which hurts short strands when the pad length is 250.

The code for all three lives in [`mfe/models.py`](mfe/models.py). `build_model(arch, seq_len)` returns a compiled-free
Keras model; `load_model(path)` reloads a saved `.h5` with the custom layers registered.

## Installation

```bash
git clone <this repository>
cd mfe-prediction
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

TensorFlow 2.15 with CUDA is what the models were trained with. NUPACK 4 is only needed to generate labels; it is
not on PyPI and has to be installed from [nupack.org](https://www.nupack.org) (academic licence).

Quick check that everything builds:

```bash
python tests/test_models.py
```

## Data

Training strands are random sequences under the constraints that encoders usually impose: no homopolymer longer
than 3 nt and a GC content between 45 and 55 %. For every length from 50 to 250 nt the generator draws 10,000 distinct
strands and labels them with NUPACK 4 (`dna04` parameters, stacking ensemble, 37 °C, 1 M Na⁺, 0 Mg²⁺).
Energies keep the NUPACK sign: more negative means more stable.

```bash
python scripts/generate_data.py --out data --min-len 50 --max-len 250 --n 10000 --procs 32
python scripts/make_split.py --data data --train 8000 --val 1000 --test 1000
```

`generate_data.py` writes `data/seq/{L}.csv` and `data/mfe/{L}.csv` (one strand / one energy per line) and can be
re-run after an interruption. `make_split.py` splits every length 8,000 / 1,000 / 1,000 into train / validation / test
and stores the indices in `data/split_seed0.npz`. With 192 single-threaded NUPACK workers the full 2,010,000-strand
set takes a few hours; the time is dominated by the longest strands.

If you already have your own strands and labels, put them in the same two-folder layout and skip the generator.

## Training

```bash
python scripts/train.py --arch conformer_inception --data data --split data/split_seed0.npz --epochs 150 --out runs/conformer_inception_s0
python scripts/train.py --arch conformer           --epochs 150 --out runs/conformer_s0
python scripts/train.py --arch bilstm_transformer  --epochs 150 --out runs/bilstm_transformer_s0
```

Recipe (identical for all three): Adam with a constant learning rate of 1e-4, batch 128, 150 epochs, input padded to
250 nt, loss `3·(1−R²) + 3·Huber(δ=1) + 3·RMSE(asinh)` ([`mfe/losses.py`](mfe/losses.py)). The checkpoint with the best
validation R² is kept as `best_val_r2.h5`; every epoch's weights are stored under `epochs/` and the test split is
scored after every epoch (`test_history.csv`). Re-running the same command resumes from `last.h5`.
One epoch on the full set takes about 45 min (Conformer), 50 min (Conformer-inception) or 30 min (BiLSTM-Transformer)
on a single A100-class GPU.

## Pretrained checkpoints

The three models used in the paper are included under `checkpoints/` (Keras `.h5`, 3.5–4.4 MB each). They were trained
on the 50–250 nt dataset described above and selected on validation R²; `checkpoints/README.json` records the
epoch and the test metrics of each file.

| file | epoch | test R² | MRE | MAE (kcal/mol) |
|---|---|---|---|---|
| `checkpoints/conformer_inception.h5` | 138 | 0.973 | 0.076 | 1.01 |
| `checkpoints/conformer.h5` | 122 | 0.963 | 0.089 | 1.17 |
| `checkpoints/bilstm_transformer.h5` | 141 | 0.953 | 0.101 | 1.35 |

```bash
python scripts/predict.py --model checkpoints/conformer_inception.h5 --input my_strands.txt --output pred.csv
```

or from Python:

```python
import tensorflow as tf
from mfe import load_model, encode_onehot

model = load_model("checkpoints/conformer_inception.h5")
X = encode_onehot(["ACGTTGCA...", "GGATCC..."], 250)          # any length up to 250 nt
mfe = model.predict(tf.constant(X, dtype=tf.int32)).reshape(-1)   # kcal/mol; use tf.float32 for bilstm_transformer
```

## Evaluation and prediction

```bash
python scripts/evaluate.py --model checkpoints/conformer_inception.h5 --data data --split data/split_seed0.npz --out results/conformer_inception
python scripts/predict.py  --model runs/conformer_inception_s0/best_val_r2.h5 --input my_strands.txt --output pred.csv
```

`evaluate.py` prints R², MRE, MAE, RMSE, Pearson and Spearman on the test split, both pooled over all strands and
averaged per length. `predict.py` takes a plain text file with one strand per line (any length up to the model's
padded length) and writes a CSV with the predicted MFE.

Results on the 201,000-strand test split (seed 0, validation-selected epoch):

| model | epoch | R² (all strands) | R² (mean per length) | MRE | MAE (kcal/mol) |
|---|---|---|---|---|---|
| Conformer-inception | 138 | 0.973 | 0.863 | 0.076 | 1.01 |
| Conformer | 122 | 0.963 | 0.818 | 0.089 | 1.17 |
| BiLSTM-Transformer | 141 | 0.953 | 0.754 | 0.101 | 1.35 |

The pooled R² is inflated by the length dependence of the MFE; the per-length mean is the fairer number.

## Using the models for screening

The intended use is to rank candidate oligos by predicted MFE and discard the most structured tail (for example the
bottom 1 % of a pool), instead of running NUPACK on every candidate. The threshold should be set per pool and per
length, not as a fixed energy: an MFE of −30 kcal/mol is a 1 % tail for 150-nt strands and the median for 270-nt
amplicons. When the construct that is synthesised contains primers, score the full construct; the structures that
cause dropout in sequencing data involve the primer regions.

## Repository layout

```
mfe/
  models.py      layers and model builders (Conformer, Conformer-inception, BiLSTM-Transformer)
  losses.py      training loss and the R² / MRE metrics used during training
  metrics.py     evaluation metrics (NumPy)
  data.py        one-hot encoding, random strand generator, NUPACK labelling
scripts/
  generate_data.py, make_split.py, train.py, evaluate.py, predict.py
checkpoints/
  conformer.h5, conformer_inception.h5, bilstm_transformer.h5, README.json
tests/
  test_models.py smoke test (build, forward pass, parameter counts)
```

## Citation

The paper is under review at *Scientific Reports*. Until it is published, please cite the repository:

```
[Author name]. Fast MFE prediction for DNA data storage oligos (Conformer-inception). GitHub repository,
https://github.com/<user>/mfe-prediction, 2026. Manuscript under review at Scientific Reports.
```

The entry will be replaced by the journal reference on publication.

## License

The code and the trained checkpoints are released under the MIT License (see [LICENSE](LICENSE)).
The license covers the software only; the manuscript, its figures and the text describing the method remain under
the authors' copyright until publication. If you use the models or the training recipe in your own work, cite the
paper as described above.
