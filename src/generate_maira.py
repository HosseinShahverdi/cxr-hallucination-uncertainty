"""MAIRA-2 findings generation with the same sampling settings as MedGemma (frontal image only)."""
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import torch
from PIL import Image

from .common import get_secret, load_config
from .data import redivis_dataset
from .generate import temp_image

MODEL = "microsoft/maira-2"



def load_maira():
    """~14 GB of weights, split over two T4s. fp16: T4s have no native bf16 (4-5x slower)."""
    from transformers import AutoModelForCausalLM, AutoProcessor
    os.environ["HF_TOKEN"] = get_secret("HF_TOKEN")   # AutoProcessor drops token= for gated repos (4.51)
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
                                               torch_dtype=torch.float16, device_map="auto",
                                               max_memory={0: "9GiB", 1: "9GiB"}).eval()
    assert hasattr(proc, "format_and_preprocess_reporting_input"), "wrong processor loaded"
    return proc, mdl


def _sample(proc, mdl, inp, g, seed, n_reports):
    n = inp["input_ids"].shape[-1]

    torch.manual_seed(seed)
    with torch.inference_mode():
        out = mdl.generate(**inp, max_new_tokens=300, use_cache=True, do_sample=True,
                           temperature=g["temperature"], top_p=g["top_p"], num_return_sequences=n_reports)
    return [proc.convert_output_to_plaintext_or_grounded_sequence(
                proc.decode(o[n:], skip_special_tokens=True).lstrip()) for o in out]


def generate_case(proc, mdl, img, g):
    """All samples in one batch; one by one if the GPU runs out of memory."""
    inp = proc.format_and_preprocess_reporting_input(
        current_frontal=img, current_lateral=None, prior_frontal=None, indication=None,
        technique=None, comparison=None, prior_report=None, return_tensors="pt", get_grounding=False)
    inp = {k: v.to(mdl.device, mdl.dtype) if torch.is_floating_point(v) else v.to(mdl.device)
           for k, v in inp.items()}
    try:

        return _sample(proc, mdl, inp, g, g["seeds"][0], g["n_samples"])
    except torch.OutOfMemoryError:
        pass                                          # leave the except block first, so memory is freed
    torch.cuda.empty_cache()
    print("out of memory: sampling this case one by one")
    return [_sample(proc, mdl, inp, g, s, 1)[0] for s in g["seeds"][:g["n_samples"]]]


def run(keys, proc, mdl, out_path="/kaggle/working/reports_maira2.json", tmp_dir="/tmp",
        time_limit_h=11, ahead=16, workers=8):
    """Resumable: skips cases already in out_path. Images are downloaded ahead in threads."""
    cfg = load_config()
    png = redivis_dataset(cfg).table(cfg["data"]["png_table"])
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    todo, failed = [k for k in keys if k not in results], []


    def fetch(k):
        with temp_image(png, k, tmp_dir=tmp_dir) as path:
            return Image.open(path).convert("RGB")

    t0, wait, gen = time.time(), 0.0, 0.0
    with ThreadPoolExecutor(workers) as pool:
        rest = iter(todo)
        queue = deque((k, pool.submit(fetch, k)) for _, k in zip(range(ahead), rest))
        i = 0
        while queue and time.time() - t0 < time_limit_h * 3600:
            k, job = queue.popleft()
            nxt = next(rest, None)
            if nxt is not None:
                queue.append((nxt, pool.submit(fetch, nxt)))
            i += 1
            try:

                t = time.time(); img = job.result(); wait += time.time() - t
                t = time.time(); reports = generate_case(proc, mdl, img, cfg["generation"]); gen += time.time() - t
            except Exception as e:
                failed.append(k)
                print(f"case {i} failed: {type(e).__name__}: {str(e)[:150]}")
                torch.cuda.empty_cache()
                if len(failed) >= 10 and len(failed) > i / 2:
                    raise RuntimeError("most cases are failing, stopping") from e
                continue
            results[k] = {"reports": reports}
            with open(out_path + ".tmp", "w") as f:
                json.dump(results, f)
            os.replace(out_path + ".tmp", out_path)
            if i in (1, 3) or i % 5 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} | {(time.time() - t0) / i:.0f} s per case "
                      f"(waiting for images {wait / i:.0f} s, generating {gen / i:.0f} s)", flush=True)

        for _, job in queue:
            job.cancel()
    print(f"finished: {len(results)} cases saved, {len(failed)} failed")
    return results
