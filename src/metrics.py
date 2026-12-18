"""Per-label metrics with case-level bootstrap, and micro/macro F1-14 / F1-5."""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from .common import EVAL, F5, IDX

MODEL_CARD_F1 = {
    "Atelectasis": 0.490,
    "Cardiomegaly": 0.627,
    "Consolidation": 0.314,
    "Edema": 0.443,
    "Pleural Effusion": 0.595,
}


def binary_metrics(g, p):
    tp = int(((g == 1) & (p == 1)).sum())
    fn = int(((g == 1) & (p == 0)).sum())
    tn = int(((g == 0) & (p == 0)).sum())
    fp = int(((g == 0) & (p == 1)).sum())
    d = lambda a, b: a / b if b else np.nan
    return dict(
        gt_pos_rate=d(tp + fn, len(g)),
        pred_pos_rate=d(tp + fp, len(g)),
        sensitivity=d(tp, tp + fn),
        specificity=d(tn, tn + fp),
        precision=d(tp, tp + fp),
        f1=d(2 * tp, 2 * tp + fp + fn),
        accuracy=d(tp + tn, len(g)),
    )


def per_label_table(P, G, labels=EVAL, n_boot=1000, seed=0):
    """Every sample scored against its case's ground truth. CIs: bootstrap over cases.
    P: (cases, samples, labels), G: (cases, labels)."""
    rng = np.random.default_rng(seed)
    n, s = P.shape[:2]
    rows = []
    for j, l in enumerate(labels):
        m = binary_metrics(np.repeat(G[:, j], s), P[:, :, j].ravel())
        boots = []
        for _ in range(n_boot):
            ci = rng.choice(n, n)
            boots.append(binary_metrics(np.repeat(G[ci, j], s), P[ci, :, j].ravel()))

        for k in ("sensitivity", "specificity", "f1"):
            lo, hi = np.nanpercentile([b[k] for b in boots], [2.5, 97.5])
            m[f"{k}_lo"], m[f"{k}_hi"] = lo, hi
        rows.append(
            {
                "label": l,
                "cases_pos": int(G[:, j].sum()),
                **m,
                "model_card_f1": MODEL_CARD_F1.get(l, np.nan),
            }
        )
    return pd.DataFrame(rows).set_index("label")


def summary_f1(pred, gt, keys):
    """Micro/macro F1-14 and F1-5, per sample and by majority of samples."""
    T = np.array([gt[k] for k in keys])  # (cases, 14)
    A = np.array([pred[k] for k in keys])  # (cases, samples, 14)
    s = A.shape[1]
    rows = []
    for mode, g_, p_ in (
        ("every sample", np.repeat(T, s, 0), A.reshape(-1, 14)),
        ("majority", T, (A.sum(1) > s / 2).astype(int)),
    ):

        for name, cols in (("F1-14", list(range(14))), ("F1-5", [IDX[l] for l in F5])):
            rows.append(
                dict(
                    mode=mode,
                    set=name,
                    micro=f1_score(
                        g_[:, cols], p_[:, cols], average="micro", zero_division=0
                    ),
                    macro=f1_score(
                        g_[:, cols], p_[:, cols], average="macro", zero_division=0
                    ),
                )
            )
    return pd.DataFrame(rows)
