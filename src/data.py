"""CheXpert Plus access via Redivis, the case list, and ground-truth report text."""

import os
import pandas as pd
from .common import find, get_secret, load_config, squash


def redivis_dataset(cfg=None):
    import redivis

    cfg = cfg or load_config()
    os.environ["REDIVIS_API_TOKEN"] = get_secret("REDIVIS_TOKEN")
    return redivis.organization(cfg["data"]["redivis_org"]).dataset(
        cfg["data"]["redivis_dataset"]
    )


def load_cases(cfg=None):
    cfg = cfg or load_config()
    return pd.read_csv(find(cfg["data"]["cases_file"])).set_index("path_to_image")


def load_meta(cfg=None, ds=None):
    """report table"""
    cfg = cfg or load_config()
    ds = ds or redivis_dataset(cfg)
    meta = ds.table(cfg["data"]["meta_table"]).to_pandas_dataframe()
    meta["path_to_image"] = meta["path_to_image"].astype(str)
    return meta.drop_duplicates("path_to_image").set_index("path_to_image")


def gt_text(meta, key):
    """Radiologist text used as ground truth"""
    parts = [
        str(meta.at[key, c])
        for c in ("section_findings", "section_impression")
        if pd.notna(meta.at[key, c])
    ]
    return squash(" ".join(parts)) or squash(meta.at[key, "report"])


def findings_text(meta, key):
    """Radiologist findings section only (None if missing)."""
    v = meta.at[key, "section_findings"]
    return squash(v) if pd.notna(v) and squash(v) else None


def build_cases(pool, cfg=None):
    """How cases_v2.csv was originally built. Kept for documentation only.

    `pool` = train split, frontal view, non-empty report, merged with per-label columns.
    NOTE: the original run stratified on report_fixed.json labels, which turned out to be
    misaligned with their images, and the rebuild was not reproducible. Strata are
    therefore nominal; always use load_cases() for experiments.
    """
    c = (cfg or load_config())["case_selection"]
    shuffled = pool.sample(frac=1.0, random_state=c["seed"])
    used, picked = set(), []
    for label in c["strata"]:
        cand = shuffled[
            (shuffled[label] == 1) & ~shuffled["deid_patient_id"].isin(used)
        ]
        cand = cand.drop_duplicates("deid_patient_id").head(c["per_stratum"]).copy()
        cand["stratum"] = label
        used.update(cand["deid_patient_id"])
        picked.append(cand)
    rand = (
        shuffled[~shuffled["deid_patient_id"].isin(used)]
        .drop_duplicates("deid_patient_id")
        .head(c["n_random"])
        .copy()
    )
    rand["stratum"] = "random"
    picked.append(rand)
    return pd.concat(picked, ignore_index=True)
