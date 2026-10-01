"""Keyword-based label extraction for generated chest X-ray reports.

This is the extractor used in Phases 1-3 (kept verbatim so results stay
comparable). Known limitations are listed in the README.
"""
import re

LABELS = [
    "Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion",
    "Edema", "Consolidation", "Pneumonia", "Atelectasis", "Pneumothorax",
    "Pleural Effusion", "Pleural Other", "Fracture", "Support Devices", "No Finding",
]

LABEL_KEYWORDS = {
    "No Finding": ["no acute", "no radiographic evidence", "unremarkable",
                   "within normal limits", "no evidence of acute", "no focal"],
    "Enlarged Cardiomediastinum": ["enlarged cardiomediastinum", "mediastinal widening",
                                   "widened mediastinum", "superior mediastinum",
                                   "mediastinal silhouette is widened"],
    "Cardiomegaly": ["cardiomegaly", "enlarged cardiac", "cardiac silhouette is enlarged",
                     "enlarged heart", "cardiac silhouette is upper limits",
                     "mild enlargement of the cardiac"],
    "Lung Opacity": ["opacity", "opacification", "infiltrate"],
    "Lung Lesion": ["nodule", "mass", "lesion", "lung nodule", "lung mass"],
    "Edema": ["edema", "vascular congestion", "interstitial edema", "pulmonary edema"],
    "Consolidation": ["consolidation", "air bronchograms"],
    "Pneumonia": ["pneumonia", "infectious", "aspiration"],
    "Atelectasis": ["atelectasis"],
    "Pneumothorax": ["pneumothorax"],
    "Pleural Effusion": ["pleural effusion"],
    "Pleural Other": ["pleural thickening", "pleural plaque", "pleural-based",
                      "loculated", "fibrothorax", "scarring", "fibrosis",
                      "pleural scarring", "postoperative changes", "volume loss"],
    "Fracture": ["fracture"],
    "Support Devices": ["catheter", "picc", "pacemaker", "icd", "tube", "drain", "sheath"],
}

NEGATION_PATTERNS = [
    r"no\s+\w*\s*{}", r"without\s+\w*\s*{}", r"no evidence of\s+\w*\s*{}",
    r"no definite\s+\w*\s*{}", r"no visible\s+\w*\s*{}",
]

NEGATIVE_MODIFIERS = ["healed", "old", "chronic", "calcified", "prior", "previous"]


def clean_markdown(report: str) -> str:
    """Strip markdown so the 30-char modifier window behaves as on plain text."""
    cleaned = re.sub(r"\*\*|\*|_{1,2}", "", report)
    cleaned = re.sub(r"^#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{2,}", " ", cleaned)
    return cleaned.strip()


def extract_labels(report: str) -> dict:
    """Return {label: 1.0/0.0} for one report (keyword match + negation/modifier checks)."""
    report_lower = report.lower()
    detected = {}
    for label, keywords in LABEL_KEYWORDS.items():
        found = False
        for kw in keywords:
            if kw in report_lower:
                idx = report_lower.find(kw)
                negated = any(
                    re.search(pat.format(re.escape(kw)), report_lower)
                    for pat in NEGATION_PATTERNS
                )
                window = report_lower[max(0, idx - 30):idx]
                modified = any(mod in window for mod in NEGATIVE_MODIFIERS)
                if not negated and not modified:
                    found = True
                    break
        detected[label] = 1.0 if found else 0.0
    return detected
