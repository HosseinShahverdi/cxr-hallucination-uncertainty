"""Audit: do CheXpert Plus 'Enlarged Cardiomediastinum' = 1 labels have textual
support in the radiology report they were derived from?

Input  : DataFrame with columns `report` and `Enlarged Cardiomediastinum`
         (CheXpert Plus metadata merged with report_fixed.json labels).
Output : per-case audit category. Finding on the full set (6,989 positives,
         deduplicated per patient): ~0.4% have report text supporting the label.

Run inside the Redivis/Kaggle environment; the data itself is NOT in this repo.
"""
import re

import pandas as pd

SUPPORT = [
    "enlarged cardiomediastinum", "mediastinal widening", "widened mediastinum",
    "cardiomediastinal silhouette is widened", "mediastinum is widened",
    "cardiomediastinal enlargement", "widening of the mediastinum",
]

CONTRADICT = [
    "cardiomediastinal silhouette is within normal limits", "cardiac silhouette is within normal limits",
    "normal cardiomediastinal", "cardiomediastinal silhouette is normal",
    "cardiomediastinal silhouette is unremarkable", "cardiomediastinal silhouette is otherwise unremarkable",
    "stable appearance of the cardiomediastinal", "stable appearance to the cardiomediastinal",
    "cardiomediastinal silhouette is stable", "stable cardiac silhouette", "cardiac silhouette is stable",
    "cardiac silhouette is normal", "unremarkable cardiomediastinal", "mediastinum is normal",
    "mediastinum is unremarkable", "cardiomediastinal contours are normal",
    "cardiomediastinal contours are unremarkable", "silhouette remains within normal limits",
    "remains within normal limits", "stable cardiomediastinal silhouette",
]


def impression_section(text: str) -> str:
    """Drop clinical history / indication so 'assess for widened mediastinum'
    (the reason for the exam) is not counted as a finding."""
    m = re.search(r"(IMPRESSION|FINDINGS)\s*:?", text, re.IGNORECASE)
    return text[m.start():] if m else text


def audit_label(report_text) -> str:
    if pd.isna(report_text):
        return "no_report_text"
    t = impression_section(report_text).lower()
    if any(k in t for k in SUPPORT):
        return "supported"
    if any(k in t for k in CONTRADICT):
        return "contradicted"
    if "cardiomediastinal" in t or "cardiac silhouette" in t or "mediastin" in t:
        return "mentions_but_unclear_polarity"
    return "no_mention_at_all"


if __name__ == "__main__":
    import sys

    df = pd.read_csv(sys.argv[1])  # CSV with `report` column; keep it OUT of git
    df["audit"] = df["report"].apply(audit_label)
    print(df["audit"].value_counts())
    print(f"supported: {(df['audit'] == 'supported').mean() * 100:.2f}%")
