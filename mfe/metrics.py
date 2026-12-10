"""Evaluation metrics (NumPy)."""
import numpy as np
from scipy import stats


def r2(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)


def mre(y, yhat):
    """mean(|yhat - y| / |y|) over strands with y != 0."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float); m = y != 0
    return float(np.mean(np.abs(yhat[m] - y[m]) / np.abs(y[m])))


def all_metrics(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return {"n": int(len(y)), "r2": float(r2(y, yhat)), "mre": mre(y, yhat), "mae": float(np.mean(np.abs(y - yhat))),
            "rmse": float(np.sqrt(np.mean((y - yhat) ** 2))), "pearson": float(stats.pearsonr(y, yhat)[0]), "spearman": float(stats.spearmanr(y, yhat)[0])}
