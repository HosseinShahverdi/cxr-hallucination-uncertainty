"Shared Constansts, config loading and text helper"

import glob
import os
import re

import yaml

LABELS = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Opacity",
    "Lung Lesion",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Pleural Other",
    "Fracture",
    "Support Devices",
    "No Finding",
]

IDX = {l: i for i, l in enumerate(LABELS)}

# 8 labels used for evaluation, and the standard 5 for F1-5
EVAL = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
    "Pneumothorax",
    "Pneumonia",
    "Lung Opacity",
]
F5 = ["Atelectasis", "Cardiomegaly", "Consolidation", "Edema", "Pleural Effusion"]

PATHOLOGIES = [l for l in LABELS if l not in ("No Finding", "Support Devices")]


def load_config(path=None):
    path = path or os.path.join(
        os.path.dirname(__file__), "..", "configs", "default.yaml"
    )
    with open(path) as f:
        return yaml.safe_load(f)


def find(name, roots=("/kaggle/input", "data", ".")):
    """Locate a file by name under the usual roots (Kaggle datasets or local data/)."""
    for root in roots:
        hits = glob.glob(os.path.join(root, "**", name), recursive=True)
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found: attach the dataset that contains it")


def squash(s):
    return re.sub(r"\s", " ", str(s)).strip()


_TAIL = re.compile(
    r"(\s*,\s*){3,}|(\n\s*,){2,}|(\b\d+\s*,\s*){3,}|\n\s*findings\s*:", re.I
)


def cut_tail(report):
    """Remove looping tails (comma runs, number lists, repeated 'findings:')."""
    r = report.replace("\u200b", "")
    m = _TAIL.search(r)
    return squash(r[: m.start()] if m else r)


def get_secret(name):
    """Kaggle secret if on Kaggle, otherwise environment variable."""
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret(name)
    except Exception:
        val = os.environ.get(name)
        if val is None:
            raise RuntimeError(f"secret {name} not found (Kaggle secret or env var)")
        return val
