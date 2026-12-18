"""Finding-level self-consistency: compare the N samples finding by finding, not whole reports."""

import json
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .agreement import vote
from .common import EVAL, IDX, cut_tail

STS_MODEL = "cross-encoder/stsb-roberta-large"
NLI_MODEL = (
    "cross-encoder/nli-deberta-v3-base"  # outputs: contradiction, entailment, neutral
)
_SPLIT = re.compile(r"(?<=[.;!?])\s+")


# ---------- 1. sentence-level labels ----------
def split_sentences(report):
    return [
        s.strip() for s in _SPLIT.split(cut_tail(report)) if len(s.strip().split()) >= 2
    ]


def sentence_status(cb, sentence):
    """Per label: 1 positive/uncertain, 0 negative, None not mentioned."""
    raw = cb.get_label(sentence, mode="classification")
    return [None if v in ("", None) else (0 if v == 0 else 1) for v in raw]


def check_classification_mode(cb):
    v = sentence_status(cb, "No pneumothorax.")
    assert (
        v[IDX["Pneumothorax"]] == 0 and v[IDX["Cardiomegaly"]] is None
    ), f"unexpected CheXbert classification output: {v}"


def label_sentences(cb, results, keys, cache=None):
    """{key: [[{"text", "status"} per sentence] per sample]}. Cached to json (slow step)."""
    out = json.load(open(cache)) if cache and os.path.exists(cache) else {}
    for i, k in enumerate(keys):
        if k in out:
            continue
        out[k] = [
            [{"text": s, "status": sentence_status(cb, s)} for s in split_sentences(r)]
            for r in results[k]["reports"]
        ]
        if cache and (i % 50 == 0 or i == len(keys) - 1):

            with open(cache, "w") as f:
                json.dump(out, f)
    return out


# ---------- 2. one row per image x finding ----------
def build_calls(sent, pred, gt, keys, labels=EVAL):
    P = np.array([[[s[IDX[l]] for l in labels] for s in pred[k]] for k in keys])
    G = np.array([[gt[k][IDX[l]] for l in labels] for k in keys])
    maj, agree, correct = vote(P, G)
    n_s = P.shape[1]
    rows = []
    for i, k in enumerate(keys):
        for j, l in enumerate(labels):
            texts, polarity = [], []
            for sample in sent[k]:

                hits = [x for x in sample if x["status"][IDX[l]] is not None]
                if hits:
                    texts.append(" ".join(x["text"] for x in hits))
                    polarity.append(int(any(x["status"][IDX[l]] == 1 for x in hits)))
            m = len(texts)
            rows.append(
                dict(
                    case=k,
                    label=l,
                    gt=int(G[i, j]),
                    votes=int(P[i, :, j].sum()),
                    majority=int(maj[i, j]),
                    correct=int(correct[i, j]),
                    agree=agree[i, j] / n_s,
                    n_mention=m,
                    mention_consistency=max(m, n_s - m) / n_s,
                    polarity_agree=(
                        (max(sum(polarity), m - sum(polarity)) / m) if m else 1.0
                    ),
                    texts=texts,
                )
            )
    return pd.DataFrame(rows)


# ---------- 3. semantic consistency between finding sentences ----------
def score_consistency(calls, batch_size=64):
    """STS mean over sample pairs, and NLI max contradiction (both directions).
    Calls with < 2 mentions get sts=1, contra=0 (no text disagreement observed)."""
    from sentence_transformers import CrossEncoder

    pairs, owner = [], []
    for r, texts in calls["texts"].items():
        for a, b in combinations(texts, 2):
            pairs.append((a, b))
            owner.append(r)
    owner = np.array(owner)
    calls = calls.copy()
    calls["sts"], calls["contra"] = 1.0, 0.0
    if not pairs:
        return calls
    sts = CrossEncoder(STS_MODEL).predict(
        pairs, batch_size=batch_size, show_progress_bar=True
    )
    nli = CrossEncoder(NLI_MODEL)
    lo = np.vstack(
        [
            nli.predict(pairs, batch_size=batch_size, show_progress_bar=True),
            nli.predict(
                [(b, a) for a, b in pairs],
                batch_size=batch_size,
                show_progress_bar=True,
            ),
        ]
    )

    pr = np.exp(lo) / np.exp(lo).sum(1, keepdims=True)
    contra = np.maximum(pr[: len(pairs), 0], pr[len(pairs) :, 0])
    for r in np.unique(owner):
        m = owner == r
        calls.at[r, "sts"] = float(sts[m].mean())
        calls.at[r, "contra"] = float(contra[m].max())
    return calls


# ---------- 4. does it predict errors better than voting? ----------
SCORES = {
    "agreement (baseline)": ("agree", 1),
    "mention consistency": ("mention_consistency", 1),
    "polarity agreement": ("polarity_agree", 1),
    "STS similarity": ("sts", 1),
    "NLI contradiction": ("contra", -1),
}
COMBINED = ["agree", "mention_consistency", "polarity_agree", "sts", "contra"]


def _auc(y, s):
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def _oof(X, y, groups, n_splits=5):
    """Out-of-fold probabilities; folds grouped by image."""
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(
            X[tr], y[tr]
        )
        p[te] = m.predict_proba(X[te])[:, 1]
    return p


def _subsets(calls):
    return (
        ("all calls", calls),
        ("mentioned by >= 2 samples", calls[calls.n_mention >= 2]),
    )


def _prep(sub):
    sub = sub.reset_index(drop=True)
    L = pd.get_dummies(sub["label"]).astype(float).values  # label identity
    X = lambda cols: np.column_stack([sub[cols].values, L])
    return sub, sub["correct"].values, sub["case"].values, X


def _boot_gain(sub, y, base, comb, n_boot, rng):
    """95% CI of AUROC(comb) - AUROC(base), resampling images."""
    idx = sub.groupby("case").indices
    cases = np.array(list(idx))
    d = []
    for _ in range(n_boot):
        ii = np.concatenate([idx[c] for c in rng.choice(cases, len(cases))])
        d.append(_auc(y[ii], comb[ii]) - _auc(y[ii], base[ii]))

    return np.nanpercentile(d, [2.5, 97.5])


def evaluate(calls, n_boot=1000, seed=0):
    """Main table. Honest baseline = voting + label identity (some findings are simply
    more error-prone); the claim is the gain of finding-level scores over it."""
    rng = np.random.default_rng(seed)
    out = []
    for name, sub in _subsets(calls):
        sub, y, g, X = _prep(sub)
        row = {"subset": name, "n_calls": len(sub), "error_rate": 1 - y.mean()}
        for label, (col, sign) in SCORES.items():
            row[label] = _auc(y, sign * sub[col].values)
        base_l = _oof(X(["agree"]), y, g)
        comb_l = _oof(X(COMBINED), y, g)
        row["voting"] = _auc(y, sub["agree"].values.astype(float))

        row["combined, no label (CV)"] = _auc(y, _oof(sub[COMBINED].values, y, g))
        row["voting + label (CV)"] = _auc(y, base_l)
        row["combined + label (CV)"] = _auc(y, comb_l)
        row["gain"] = row["combined + label (CV)"] - row["voting + label (CV)"]
        row["gain_lo"], row["gain_hi"] = _boot_gain(sub, y, base_l, comb_l, n_boot, rng)
        out.append(row)
    return pd.DataFrame(out).set_index("subset").T


def ablation(calls):
    """Which scores carry the gain: add one to voting + label, or drop one from the full model."""
    rows = []
    for name, sub in _subsets(calls):
        sub, y, g, X = _prep(sub)
        row = {"subset": name, "voting + label": _auc(y, _oof(X(["agree"]), y, g))}
        for f in COMBINED[1:]:

            row[f"voting + label + {f}"] = _auc(y, _oof(X(["agree", f]), y, g))
        row["all + label"] = _auc(y, _oof(X(COMBINED), y, g))
        for f in COMBINED[1:]:
            row[f"all + label - {f}"] = _auc(
                y, _oof(X([c for c in COMBINED if c != f]), y, g)
            )
        rows.append(row)
    return pd.DataFrame(rows).set_index("subset").T


def run_finding_level(
    results, pred, gt, keys, cb, sent_cache="/kaggle/working/sentence_labels.json"
):
    check_classification_mode(cb)
    sent = label_sentences(cb, results, keys, cache=sent_cache)
    calls = score_consistency(build_calls(sent, pred, gt, keys))
    return evaluate(calls), calls
