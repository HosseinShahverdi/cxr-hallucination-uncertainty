"""Evaluation metrics.

Two things are computed, on purpose kept separate:

1. `per_label_metrics`  - does the generated report agree with the CheXpert
   ground-truth label? (accuracy / sensitivity / specificity / precision per
   label). This is what exposes "report everything" behaviour: a model that
   lists every finding gets high sensitivity but very low specificity.
2. `uncertainty_vs_error` - the paper's core claim: semantic self-consistency
   uncertainty (BioLORD embeddings over N samples) vs. factual error,
   summarised by Spearman r.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics.pairwise import cosine_similarity

from labels import LABELS, clean_markdown, extract_labels


def per_label_metrics(results: dict, gt: pd.DataFrame, labels=LABELS) -> pd.DataFrame:
    """Confusion-matrix metrics per label, one prediction per generated report.

    results : {case_key: {"reports": [str, ...]}}
    gt      : DataFrame indexed by case_key, one column per label with values
              1.0 (positive), 0.0 (negative) or NaN (not mentioned -> negative);
              -1.0 (uncertain) is excluded from that label's counts.
    """
    counts = {l: dict(tp=0, fp=0, tn=0, fn=0) for l in labels}
    for key, data in results.items():
        if key not in gt.index:
            continue
        for report in data["reports"]:
            pred = extract_labels(clean_markdown(report))
            for l in labels:
                g = gt.at[key, l]
                if g == -1.0:
                    continue
                g = 1.0 if g == 1.0 else 0.0
                p = pred.get(l, 0.0)
                if g == 1 and p == 1:
                    counts[l]["tp"] += 1
                elif g == 0 and p == 1:
                    counts[l]["fp"] += 1
                elif g == 0 and p == 0:
                    counts[l]["tn"] += 1
                else:
                    counts[l]["fn"] += 1

    rows = []
    for l, c in counts.items():
        tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
        n = tp + fp + tn + fn
        sens = tp / (tp + fn) if (tp + fn) else np.nan
        spec = tn / (tn + fp) if (tn + fp) else np.nan
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        f1 = 2 * prec * sens / (prec + sens) if prec and sens else np.nan
        rows.append(dict(
            label=l, n_pos=tp + fn, n_neg=tn + fp,
            accuracy=(tp + tn) / n if n else np.nan,
            sensitivity=sens, specificity=spec, precision=prec, f1=f1,
            balanced_accuracy=np.nanmean([sens, spec]),
        ))
    return pd.DataFrame(rows).set_index("label")


def semantic_uncertainty(reports: list[str], embedder) -> float:
    """1 - mean pairwise cosine similarity of report embeddings."""
    emb = embedder.encode([clean_markdown(r) for r in reports])
    sim = cosine_similarity(emb)
    n = len(reports)
    pairs = [sim[i, j] for i in range(n) for j in range(i + 1, n)]
    return float(1 - np.mean(pairs))


def uncertainty_vs_error(results: dict, target: dict, embedder):
    """Spearman r between per-case uncertainty and per-case factual error.

    target : {case_key: label_name}  (the single positive CheXpert label)
    error  = fraction of the N reports that miss the target label.
    """
    unc, err = [], []
    for key, data in results.items():
        reports = data["reports"]
        t = target[key]
        misses = sum(
            extract_labels(clean_markdown(r)).get(t, 0.0) != 1.0 for r in reports
        )
        unc.append(semantic_uncertainty(reports, embedder))
        err.append(misses / len(reports))
    r, p = spearmanr(unc, err)
    return dict(r=r, p=p, mean_error=float(np.mean(err)), n=len(err))


def over_assertion(results: dict, target: dict, labels=LABELS) -> float:
    """Mean fraction of non-target labels asserted per report (checklist spam detector)."""
    scores = []
    for key, data in results.items():
        non_target = [l for l in labels if l != target[key]]
        for r in data["reports"]:
            ext = extract_labels(clean_markdown(r))
            scores.append(sum(ext.get(l, 0.0) == 1.0 for l in non_target) / len(non_target))
    return float(np.mean(scores))
