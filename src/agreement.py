"""Agreement between samples as a confidence signal: majority vote, AUROC, accuracy by level."""

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score


def vote(P, G):
    """P: (cases, samples, labels), G: (cases, labels).
    Returns per-call arrays: majority call, confidence (share agreeing), correctness."""
    s = P.shape[1]
    k = P.sum(1)  # samples reporting the finding
    maj = (k > s / 2).astype(int)
    agree = np.maximum(k, s - k)  # 3, 4 or 5 of 5
    correct = (maj == G).astype(int)
    return maj, agree, correct


def wilson(k, n, alpha=0.05):
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def accuracy_by_agreement(P, G, n_boot=1000, seed=0):
    """Accuracy at each agreement level, with Wilson CIs (calls independent) and
    image-level bootstrap CIs (resample cases, keeps calls from one image together)."""
    _, agree, correct = vote(P, G)
    s, n = P.shape[1], P.shape[0]

    rng = np.random.default_rng(seed)
    boot_idx = [rng.choice(n, n) for _ in range(n_boot)]
    rows = []
    for a in range(s, s // 2, -1):
        m = agree == a
        k, tot = int(correct[m].sum()), int(m.sum())
        wl, wh = wilson(k, tot)
        bs = [correct[i][m[i]].mean() for i in boot_idx if m[i].any()]
        bl, bh = np.percentile(bs, [2.5, 97.5])
        rows.append(
            dict(
                agreement=f"{a}/{s}",
                n_calls=tot,
                share=tot / m.size,
                accuracy=k / tot if tot else np.nan,
                wrong=tot - k,
                wilson_lo=wl,
                wilson_hi=wh,
                boot_lo=bl,
                boot_hi=bh,
            )
        )
    return pd.DataFrame(rows)


def agreement_auroc(P, G):
    """AUROC of agreement level for predicting a correct majority call."""

    _, agree, correct = vote(P, G)
    return roc_auc_score(correct.ravel(), agree.ravel())
