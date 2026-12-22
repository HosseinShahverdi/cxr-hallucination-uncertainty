"""Are unanimous 'present' calls contradicted by the radiologist, or just not mentioned?

'Wrong' against the reference mixes two cases: the radiologist explicitly rules the finding
out (contradicted), or never mentions it (unsupported). Only the first is a clear hallucination.
"""
import numpy as np
import pandas as pd
from scipy.stats import beta

from .common import IDX
from .data import gt_text
from .finding_level import sentence_status


def reference_status(cb, meta, cases):
    """{case: per-label 1 stated present (or uncertain), 0 ruled out, None not mentioned}."""
    return {k: sentence_status(cb, gt_text(meta, k)) for k in cases}


def unanimous_present(calls, status, alpha=0.05):
    """Per finding: unanimous 'present' calls split by what the radiologist wrote."""
    c = calls[np.isclose(calls["agree"].to_numpy(), 1.0) & (calls["majority"].to_numpy() == 1)]
    rows = []
    for label, d in c.groupby("label"):
        s = [status[k][IDX[label]] for k in d["case"]]
        n, no = len(s), sum(v == 0 for v in s)
        rows.append({"label": label, "calls": n, "stated_present": sum(v == 1 for v in s),
                     "ruled_out": no, "not_mentioned": sum(v is None for v in s),
                     "ruled_out_rate": no / n,
                     "lo": beta.ppf(alpha / 2, no, n - no + 1) if no else 0.0,
                     "hi": beta.ppf(1 - alpha / 2, no + 1, n - no) if no < n else 1.0})

    return pd.DataFrame(rows).sort_values("ruled_out_rate", ascending=False).reset_index(drop=True)
