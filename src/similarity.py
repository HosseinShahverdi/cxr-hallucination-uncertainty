"""Similarity between generated reports and the radiologist findings, and its relation to errors."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr, t as t_dist

from .common import cut_tail, squash

EMBEDDERS = {"BioLORD": "FremyCompany/BioLORD-2023", "BGE": "BAAI/bge-large-en-v1.5"}
STS_MODEL = "cross-encoder/stsb-roberta-large"
NLI_MODEL = (
    "cross-encoder/nli-deberta-v3-base"  # outputs: contradiction, entailment, neutral
)


def _gen(results, k):
    return [cut_tail(r) or "empty" for r in results[k]["reports"]]


def lexical_scores(results, refs, keys):
    """Mean over samples of BLEU, ROUGE-L F and chrF against the reference."""
    import sacrebleu
    from rouge_score import rouge_scorer

    rs = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    out = {"BLEU": [], "ROUGE-L": [], "chrF": []}
    for k in keys:
        ref, gens = squash(refs[k]), _gen(results, k)
        out["BLEU"].append(
            np.mean([sacrebleu.sentence_bleu(g, [ref]).score / 100 for g in gens])
        )
        out["ROUGE-L"].append(
            np.mean([rs.score(ref, g)["rougeL"].fmeasure for g in gens])
        )
        out["chrF"].append(
            np.mean([sacrebleu.sentence_chrf(g, [ref]).score / 100 for g in gens])
        )
    return pd.DataFrame(out, index=keys)


def embedding_scores(results, refs, keys, models=EMBEDDERS):
    """Mean cosine similarity of each sample to the reference."""

    from sentence_transformers import SentenceTransformer

    out = {}
    for name, mid in models.items():
        m = SentenceTransformer(mid)
        sims = []
        for k in keys:
            e_ref = m.encode([squash(refs[k])], normalize_embeddings=True)
            e_gen = m.encode(_gen(results, k), normalize_embeddings=True)
            sims.append(float((e_gen @ e_ref.T).mean()))
        out[name] = sims
        del m
    return pd.DataFrame(out, index=keys)


def cross_encoder_scores(results, refs, keys):
    """STS score, and NLI entailment / contradiction probabilities (both directions averaged)."""

    from sentence_transformers import CrossEncoder

    sts, nli = CrossEncoder(STS_MODEL), CrossEncoder(NLI_MODEL)
    out = {"STS": [], "NLI_entail": [], "NLI_contra": []}
    for k in keys:
        ref, gens = squash(refs[k]), _gen(results, k)
        out["STS"].append(float(np.mean(sts.predict([(g, ref) for g in gens]))))
        pairs = [(g, ref) for g in gens] + [(ref, g) for g in gens]
        logits = nli.predict(pairs)
        prob = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        out["NLI_contra"].append(float(prob[:, 0].mean()))
        out["NLI_entail"].append(float(prob[:, 1].mean()))
    return pd.DataFrame(out, index=keys)


def partial_spearman(x, y, covariates):
    """Spearman correlation of x and y after removing the (rank) effect of covariates."""

    rx, ry = rankdata(x), rankdata(y)
    Z = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in covariates])
    res = lambda v: v - Z @ np.linalg.lstsq(Z, v, rcond=None)[0]
    r = np.corrcoef(res(rx), res(ry))[0, 1]
    df = len(rx) - 2 - len(covariates)
    tstat = r * np.sqrt(df / (1 - r**2))
    return r, 2 * t_dist.sf(abs(tstat), df)


def correlate_with_errors(scores, errors, covariates):
    """scores: DataFrame (cases x measures); errors: Series; covariates: DataFrame (cases x covs)."""
    rows = []
    for col in scores.columns:
        r, p = spearmanr(scores[col], errors)
        pr, pp = partial_spearman(
            scores[col].values,
            errors.values,
            [covariates[c].values for c in covariates.columns],
        )

        rows.append(
            dict(
                measure=col,
                mean=scores[col].mean(),
                spearman_r=r,
                p=p,
                adjusted_r=pr,
                adjusted_p=pp,
            )
        )
    return pd.DataFrame(rows).set_index("measure").sort_values("adjusted_r")


def run_similarity_analysis(results, pred, meta, keys, cb, min_words=5):
    """Full Section 8 analysis: similarity to radiologist findings vs number of errors.
    Returns (correlation table, per-case scores DataFrame)."""
    from .common import EVAL, IDX
    from .data import findings_text
    from .labels import label_text

    refs = {k: findings_text(meta, k) for k in keys}
    sample = [k for k in keys if refs[k] and len(refs[k].split()) >= min_words]
    gt_f = {k: label_text(cb, refs[k]) for k in sample}  # GT from findings only
    n_s = len(pred[sample[0]])
    errors = pd.Series(
        {
            k: np.mean(
                [
                    sum(pred[k][s][IDX[l]] != gt_f[k][IDX[l]] for l in EVAL)
                    for s in range(n_s)
                ]
            )
            for k in sample
        }
    )
    cov = pd.DataFrame(
        {
            "n_findings": [sum(gt_f[k][IDX[l]] for l in EVAL) for k in sample],
            "ref_length": [len(refs[k].split()) for k in sample],
        },
        index=sample,
    )
    scores = pd.concat(
        [
            lexical_scores(results, refs, sample),
            embedding_scores(results, refs, sample),
            cross_encoder_scores(results, refs, sample),
        ],
        axis=1,
    )
    scores["errors"] = errors
    table = correlate_with_errors(scores.drop(columns="errors"), errors, cov)
    print(f"cases with a findings section: {len(sample)}")
    return table, scores
