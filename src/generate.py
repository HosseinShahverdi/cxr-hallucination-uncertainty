"""MedGemma report generation: N samples per image, 2-GPU threaded, atomic checkpointing.

Batch size 1 on purpose: num_return_sequences=5 runs out of memory on a T4.
Do not call torch.cuda.empty_cache() inside the worker threads (caused illegal memory access).
"""

import json
import os
import threading
import time
from contextlib import contextmanager

import torch
from PIL import Image

from .common import get_secret, load_config
from .data import load_cases, redivis_dataset


def _rel_png(path_to_image):
    return path_to_image.replace("train/", "", 1).replace(".jpg", ".png")


@contextmanager
def temp_image(png_table, path_to_image, tmp_dir="/kaggle/working", retries=3):
    """Download one PNG from Redivis, yield its local path, delete it afterwards."""
    rel = _rel_png(path_to_image)
    out = os.path.join(tmp_dir, "tmp_" + rel.replace("/", "__"))
    for a in range(retries):
        try:
            png_table.file(rel).download(out, overwrite=True)
            break
        except Exception:
            if a == retries - 1:
                raise
            time.sleep(2**a)
    try:
        yield out
    finally:
        if os.path.exists(out):
            os.remove(out)


def _stop_on_blank_cls():
    from transformers import StoppingCriteria

    class StopOnBlank(StoppingCriteria):
        """Stop once the model emits only blank output for the last k tokens."""

        def __init__(self, tok, start, k=6):
            self.tok, self.start, self.k = tok, start, k

        def __call__(self, ids, scores, **kw):
            g = ids[0, self.start :]
            done = (
                g.shape[0] >= self.k + 8
                and self.tok.decode(g[-self.k :], skip_special_tokens=True).strip()
                == ""
            )
            return torch.tensor([done], device=ids.device)

    return StopOnBlank


def load_model(gpu, cfg):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    g = cfg["generation"]
    token = get_secret("HF_TOKEN")
    dtype = getattr(torch, g["dtype"])
    proc = AutoProcessor.from_pretrained(g["model"], token=token)
    mdl = AutoModelForImageTextToText.from_pretrained(
        g["model"], token=token, torch_dtype=dtype, device_map={"": gpu}
    ).eval()
    return proc, mdl


def generate_case(proc, mdl, img, cfg):
    """Return n_samples reports for one image."""
    from transformers import StoppingCriteriaList

    g = cfg["generation"]
    dtype = getattr(torch, g["dtype"])
    StopOnBlank = _stop_on_blank_cls()
    inp = proc(text=g["prompt"], images=img, return_tensors="pt").to(
        mdl.device, dtype=dtype
    )
    n = inp["input_ids"].shape[1]
    reports = []
    for seed in g["seeds"][: g["n_samples"]]:
        torch.manual_seed(seed)
        with torch.inference_mode():
            out = mdl.generate(
                **inp,
                max_new_tokens=g["max_new_tokens"],
                do_sample=True,
                temperature=g["temperature"],
                top_p=g["top_p"],
                stopping_criteria=StoppingCriteriaList(
                    [StopOnBlank(proc.tokenizer, n)]
                ),
            )
        reports.append(proc.decode(out[0, n:], skip_special_tokens=True).strip())
    return reports


def run_generation(
    ckpt="/kaggle/working/reports_v2.json", cases=None, cfg=None, n_gpus=None
):
    """Generate reports for every case not already in the checkpoint. Resumable."""
    cfg = cfg or load_config()
    cases = cases if cases is not None else load_cases(cfg)
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    png = redivis_dataset(cfg).table(cfg["data"]["png_table"])
    n_gpus = n_gpus or max(1, torch.cuda.device_count())
    time_limit = cfg["generation"]["time_limit_h"] * 3600

    results = json.load(open(ckpt)) if os.path.exists(ckpt) else {}
    todo = [(k, s) for k, s in cases["stratum"].items() if k not in results]
    print(f"to generate: {len(todo)} | already done: {len(results)} | gpus: {n_gpus}")

    workers = [load_model(g, cfg) for g in range(n_gpus)]
    lock, failures, t0 = threading.Lock(), [], time.time()

    def save():
        with open(ckpt + ".tmp", "w") as f:
            json.dump(results, f)
        os.replace(ckpt + ".tmp", ckpt)  # atomic write

    def worker(gpu, items):
        torch.cuda.set_device(gpu)
        proc, mdl = workers[gpu]
        for key, stratum in items:
            if time.time() - t0 > time_limit:
                return
            try:
                with temp_image(png, key) as path:
                    img = Image.open(path).convert("RGB")
                reps = generate_case(proc, mdl, img, cfg)
                with lock:
                    results[key] = {"stratum": stratum, "reports": reps}
                    save()
            except Exception as e:
                with lock:
                    failures.append((key, repr(e)))
                if "CUDA error" in repr(e):
                    return

    threads = [
        threading.Thread(target=worker, args=(g, todo[g::n_gpus]))
        for g in range(n_gpus)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"done: {len(results)} | failures: {len(failures)}")
    return results, failures


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="/kaggle/working/reports_v2.json")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    run_generation(a.ckpt, cfg=load_config(a.config))
