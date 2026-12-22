"""MAIRA-2 findings generation with the same sampling protocol as MedGemma (frontal image only)."""
import json
import os
import time

import torch
from PIL import Image

from .common import get_secret, load_config
from .data import redivis_dataset
from .generate import temp_image

MODEL = "microsoft/maira-2"



def load_maira():
    """bf16 weights are ~14 GB, so the model is split over two T4s."""
    from transformers import AutoModelForCausalLM, AutoProcessor
    os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")   # AutoProcessor drops token= for gated repos (4.51)
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
                                               torch_dtype=torch.bfloat16, device_map="auto",
                                               max_memory={0: "9GiB", 1: "9GiB"}).eval()
    assert hasattr(proc, "format_and_preprocess_reporting_input"), "wrong processor loaded"
    return proc, mdl


def generate_case(proc, mdl, img, g):
    inp = proc.format_and_preprocess_reporting_input(
        current_frontal=img, current_lateral=None, prior_frontal=None, indication=None,
        technique=None, comparison=None, prior_report=None, return_tensors="pt", get_grounding=False)

    inp = {k: v.to(mdl.device, torch.bfloat16) if torch.is_floating_point(v) else v.to(mdl.device)
           for k, v in inp.items()}
    n = inp["input_ids"].shape[-1]
    torch.manual_seed(g["seeds"][0])
    with torch.inference_mode():               # all samples in one batch, drawn independently
        out = mdl.generate(**inp, max_new_tokens=300, use_cache=True, do_sample=True,
                           temperature=g["temperature"], top_p=g["top_p"],
                           num_return_sequences=g["n_samples"])
    reports = [proc.convert_output_to_plaintext_or_grounded_sequence(
                   proc.decode(o[n:], skip_special_tokens=True).lstrip()) for o in out]
    return reports


def run(keys, proc, mdl, out_path="/kaggle/working/reports_maira2.json", tmp_dir="/tmp", time_limit_h=11):
    """Resumable: skips cases already in out_path."""

    cfg = load_config()
    png = redivis_dataset(cfg).table(cfg["data"]["png_table"])
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    todo, t0 = [k for k in keys if k not in results], time.time()
    for i, k in enumerate(todo, 1):
        if time.time() - t0 > time_limit_h * 3600:
            break
        with temp_image(png, k, tmp_dir=tmp_dir) as path:
            img = Image.open(path).convert("RGB")
        results[k] = {"reports": generate_case(proc, mdl, img, cfg["generation"])}
        with open(out_path + ".tmp", "w") as f:
            json.dump(results, f)
        os.replace(out_path + ".tmp", out_path)
        if i % 5 == 0 or i == len(todo):
            print(f"{i}/{len(todo)} | {(time.time() - t0) / i:.0f} s per case")
    return results
