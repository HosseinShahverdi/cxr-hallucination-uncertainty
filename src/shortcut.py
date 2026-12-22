"""Does a chest tube make the model say 'pneumothorax' when the radiologist rules it out?

Only cases whose report explicitly rules pneumothorax out are used, so every positive is a
contradiction. Compares cases with a chest tube in the report, other devices, and no devices.
"""
import re

import pandas as pd
from scipy.stats import beta, fisher_exact

from .common import IDX
from .data import gt_text

TUBE = re.compile(r"chest tube|pleural tube|pleural catheter|pigtail|thoracostomy|pleural drain|chest drain", re.I)
GONE = re.compile(r"(remov\w*|pulled|without|no)\b[^.]{0,40}(chest tube|pleural tube|pleural catheter|pigtail)"
                  r"|(chest tubes?|pleural tubes?|pleural catheters?|pigtails?)[^.]{0,40}(remov|pulled)", re.I)


def device_group(text, has_device):
    if TUBE.search(text):
        return "chest tube removed" if GONE.search(text) else "chest tube"
    return "other device" if has_device else "no device"


def tube_effect(calls, status, meta, label="Pneumothorax"):
    """Returns (summary table, odds ratio, p) with Fisher's test: chest tube vs other device."""
    c = calls[calls["label"] == label]
    rows = []
    for k, votes in zip(c["case"], c["votes"]):
        if status[k][IDX[label]] == 0:
            rows.append({"group": device_group(gt_text(meta, k), status[k][IDX["Support Devices"]] == 1),
                         "any": votes >= 1, "majority": votes >= 3, "unanimous": votes == 5})
    d = pd.DataFrame(rows)
    t = d.groupby("group").agg(cases=("any", "size"), any_sample=("any", "sum"),
                               majority=("majority", "sum"), unanimous=("unanimous", "sum"))
    t["majority_rate"] = t["majority"] / t["cases"]
    t["lo"] = [beta.ppf(.025, k, n - k + 1) if k else 0.0 for k, n in zip(t["majority"], t["cases"])]
    t["hi"] = [beta.ppf(.975, k + 1, n - k) if k < n else 1.0 for k, n in zip(t["majority"], t["cases"])]
    cell = [[int(t["majority"].get(g, 0)), int((t["cases"] - t["majority"]).get(g, 0))]
            for g in ("chest tube", "other device")]
    odds, p = fisher_exact(cell)
    return t, odds, p
