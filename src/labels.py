"""CheXbert labeling (f1chexbert, mode 'rrg': uncertain counted as positive)."""

import json
import os

import numpy as np
import torch

from .common import EVAL, IDX, cut_tail, load_config
from .data import gt_text

_SANITY = (
    "Small left pleural effusion. No pneumothorax. Heart size is mildly enlarged.",
    [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
)


def load_chexbert(cfg=None, cache_dir=os.path.expanduser("~/.cache/chexbert")):
    from huggingface_hub import hf_hub_download

    from transformers import BertTokenizer

    c = (cfg or load_config())["labeling"]
    os.makedirs(cache_dir, exist_ok=True)
    hf_hub_download(c["chexbert_repo"], c["chexbert_file"], local_dir=cache_dir)
    # f1chexbert calls encode_plus, which newer transformers removed from BertTokenizer
    if not hasattr(BertTokenizer, "encode_plus"):
        BertTokenizer.encode_plus = lambda self, t, **kw: {
            "input_ids": [self.cls_token_id]
            + self.convert_tokens_to_ids(t)
            + [self.sep_token_id]
        }
    from f1chexbert import F1CheXbert

    cb = F1CheXbert(device="cuda" if torch.cuda.is_available() else "cpu")
    assert (
        cb.get_label(_SANITY[0], mode=c["mode"]) == _SANITY[1]
    ), "CheXbert sanity check failed"
    return cb


def label_text(cb, text, mode="rrg"):
    """14-dim 0/1 vector; empty text -> all zeros."""

    return cb.get_label(text, mode=mode) if text else [0] * 14


def label_generated(cb, results, keys, mode="rrg"):
    """{key: [14-vector per sample]} for generated reports (looping tails removed first)."""
    return {
        k: [label_text(cb, cut_tail(r), mode) for r in results[k]["reports"]]
        for k in keys
    }


def label_ground_truth(cb, meta, keys, mode="rrg"):
    """{key: 14-vector} from the radiologist's findings + impression."""
    return {k: label_text(cb, gt_text(meta, k), mode) for k in keys}


def save_labels(obj, path, field):
    with open(path, "w") as f:
        json.dump({field: obj}, f)


def load_labels(path, field):
    return json.load(open(path))[field]


def to_arrays(pred, gt, keys, labels=EVAL):
    """P: (cases, samples, labels), G: (cases, labels)."""
    P = np.array([[[s[IDX[l]] for l in labels] for s in pred[k]] for k in keys])
    G = np.array([[gt[k][IDX[l]] for l in labels] for k in keys])
    return P, G
