"""Selective prediction: keep a call only if its error rate is controlled, else reject it.

For each finding we look for the largest share of calls we can keep while the error rate
among the kept calls is <= alpha, with probability >= 1 - delta over the calibration images
(Learn-then-Test: exact binomial test per candidate threshold, Bonferroni over thresholds).
One call per image per finding, so the calls tested together are independent.
The guarantee is per finding, and holds for new images from the same population.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta, binom
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from .finding_level import COMBINED, _auc, _boot_gain, _oof

KEEP_GRID = np.round(np.arange(0.1, 1.01, 0.1), 1)      # candidate shares of calls to keep


def features(calls, cols):
    """Scores + finding x direction (e.g. 'Edema called absent') indicators."""
    kind = calls["label"] + "_" + calls["majority"].astype(str)
    return np.column_stack([calls[cols].values.astype(float),
                            pd.get_dummies(kind).values.astype(float)])


def direction_check(calls, n_boot=1000, seed=0):
    """Does the finding-level gain survive when the baseline also knows present/absent?"""
    rng = np.random.default_rng(seed)
    rows = []

    for name, sub in (("all calls", calls), ("mentioned by >= 2 samples", calls[calls.n_mention >= 2])):
        sub = sub.reset_index(drop=True)
        y, g = sub["correct"].values, sub["case"].values
        base, full = _oof(features(sub, ["agree"]), y, g), _oof(features(sub, COMBINED), y, g)
        lo, hi = _boot_gain(sub, y, base, full, n_boot, rng)
        rows.append({"subset": name, "voting + finding x direction": _auc(y, base),
                     "all scores + finding x direction": _auc(y, full),
                     "gain": _auc(y, full) - _auc(y, base), "gain_lo": lo, "gain_hi": hi})
    return pd.DataFrame(rows).set_index("subset").T


def pick_threshold(score_train, score_cal, wrong_cal, alpha, delta):
    """Lowest threshold certified on calibration data, or inf (reject everything)."""
    best = np.inf
    for keep in KEEP_GRID:
        t = -np.inf if keep == 1 else np.quantile(score_train, 1 - keep)

        kept = score_cal >= t
        n, k = int(kept.sum()), int(wrong_cal[kept].sum())
        if n and binom.cdf(k, n, alpha) <= delta / len(KEEP_GRID):
            best = min(best, t)
    return best


def run_selective(calls, alphas=(0.05, 0.10, 0.15, 0.20), delta=0.1, cols=COMBINED, n_splits=200, seed=0):
    """Repeated image-level splits: 1/3 fit score, 1/3 calibrate, 1/3 test."""
    calls = calls.reset_index(drop=True)
    X, y = features(calls, list(cols)), calls["correct"].values
    case, label = calls["case"].values, calls["label"].values
    ids, labels, rng = np.unique(case), sorted(set(label)), np.random.default_rng(seed)
    rows = []
    for split in range(n_splits):
        tr, cal, te = (np.isin(case, p) for p in np.array_split(rng.permutation(ids), 3))

        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X[tr], y[tr])
        s = model.predict_proba(X)[:, 1]
        for a in alphas:
            for l in labels:
                m = label == l
                t = pick_threshold(s[tr & m], s[cal & m], 1 - y[cal & m], a, delta)
                kept = te & m & (s >= t)
                rows.append((split, a, l, int((te & m).sum()), int(kept.sum()), int((1 - y[kept]).sum()),
                             t < np.inf))
    return pd.DataFrame(rows, columns=["split", "alpha", "label", "n", "kept", "wrong", "certified"])


def summarize(runs):
    """Per finding and overall: share kept, error among kept, how often a threshold was certified."""
    def agg(d):
        return pd.Series({"kept": d.kept.sum() / d.n.sum(),

                          "error_kept": d.wrong.sum() / d.kept.sum() if d.kept.sum() else np.nan,
                          "certified": d.certified.mean()})
    keys = ["alpha", "label"]
    per = runs.groupby(keys)[["n", "kept", "wrong", "certified"]].apply(agg)
    tot = runs.assign(label="ALL").groupby(keys)[["n", "kept", "wrong", "certified"]].apply(agg)
    return pd.concat([per, tot]).sort_index()


def confident_errors(calls, alpha=0.05):
    """Stable errors: all samples agree and are wrong. Exact CIs, by finding and direction."""
    c = calls[np.isclose(calls["agree"], 1.0)]
    rows = []
    for (l, maj), d in c.groupby(["label", "majority"]):
        n, k = len(d), int((d.correct == 0).sum())
        rows.append({"label": l, "call": "present" if maj else "absent", "n": n, "wrong": k, "error_rate": k / n,
                     "lo": beta.ppf(alpha / 2, k, n - k + 1) if k else 0.0,

                     "hi": beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0})
    return pd.DataFrame(rows).sort_values("error_rate", ascending=False).reset_index(drop=True)
