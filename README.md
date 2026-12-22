# cxr-hallucination-uncertainty

Where does a medical vision-language model hallucinate consistently, and which of its
statements should be rejected? We sample five chest X-ray reports per image from
**MedGemma-4B** on **CheXpert Plus** and study errors finding by finding.

## Setup

| | |
|---|---|
| Data | CheXpert Plus (Redivis `AIMI/chexpert_plus`), train split, frontal, one image per patient, 900 cases |
| Model | `google/medgemma-4b-pt`, prompt `<start_of_image> findings:`, bf16 |
| Sampling | 5 samples per image, temperature 0.7, top-p 0.9, max 256 new tokens, seeds 1234-1238 |
| Labels | CheXbert (`rrg` mode, uncertain = positive) on generated reports and on the radiologist's findings + impression (reference) |


A *call* is the majority vote of the five samples for one finding on one image
(8 findings x 900 images = 7,200 calls). `report_fixed.json` from Redivis is not used,
because its labels do not match their own images.

## Results

**1. Stable errors.** All five samples agree, and they are wrong:

| Unanimous call | Wrong / calls | Error rate [95% CI] |
|---|---|---|
| Atelectasis present | 93 / 170 | 0.55 [0.47, 0.62] |
| Pneumothorax present | 34 / 63 | 0.54 [0.41, 0.67] |
| Lung Opacity absent | 81 / 208 | 0.39 [0.32, 0.46] |
| Pleural Effusion present | 60 / 321 | 0.19 [0.15, 0.23] |
| Consolidation absent | 78 / 435 | 0.18 [0.14, 0.22] |
| Edema absent | 82 / 471 | 0.17 [0.14, 0.21] |


All findings: `results/confident_errors.csv`.

**2. Rejecting unreliable calls.** Per finding, calls are kept only if their error rate is
certified below a target (Learn-then-Test, 90% confidence, 200 random image-level splits):

| Target error | Calls kept | Error among kept |
|---|---|---|
| 5% | 1% | 0.05 |
| 10% | 16% | 0.05 |
| 15% | 27% | 0.08 |
| 20% | 36% | 0.12 |

At the 10% target, nearly all kept calls are "absent" calls for Pneumothorax and Pneumonia.
No Atelectasis, Edema, Consolidation, Lung Opacity or Pleural Effusion calls are kept.


**3. Agreement between samples.** Accuracy is 0.834 [0.821, 0.847] when 5/5 samples agree,
0.699 [0.678, 0.720] at 4/5 and 0.555 [0.531, 0.579] at 3/5.

**4. Finding-level consistency scores add nothing (negative result).** Mention consistency,
polarity agreement, STS and NLI seem to help until the baseline knows both the finding and
whether it was called present or absent. Then AUROC goes from 0.779 to 0.780
(gain 0.001 [0.000, 0.003]).

**5. Whole-report similarity is a weak error signal.** Adjusted Spearman r with errors
(233 cases): STS -0.236, BLEU -0.217, ROUGE-L -0.190, BGE -0.174, chrF -0.161, BioLORD -0.065.

**Overall accuracy.** Micro F1-14 is 0.536 per sample and 0.571 by majority vote; macro F1-5 is 0.465.

## Limitations

One model, one dataset, and reference labels produced by CheXbert from radiologist reports,

so some "errors" may be labeler errors or findings the radiologist did not mention.

## Layout

| Path | Contents |
|---|---|
| `configs/default.yaml` | data paths, sampling and evaluation settings |
| `src/data.py` | Redivis access, case list, reference text |
| `src/generate.py` | 5-sample generation, multi-GPU, resumable |
| `src/labels.py` | CheXbert wrapper |
| `src/metrics.py` | per-label metrics, bootstrap CIs, F1-14 / F1-5 |
| `src/agreement.py` | majority vote, accuracy by agreement |
| `src/similarity.py` | whole-report similarity vs errors |
| `src/finding_level.py` | finding-level consistency scores and ablation |
| `src/selective.py` | stable errors, reject step, direction check |
| `src/results.py` | save summary tables to `results/` and push |

| `notebooks/kaggle_runner.ipynb` | generation to finding-level scores on Kaggle |

## Running

Import `notebooks/kaggle_runner.ipynb` on Kaggle, attach the saved reports, labels and case
list, add the secrets `REDIVIS_TOKEN` and `HF_TOKEN`, enable the GPU and run all. This writes
`finding_level_calls.csv`, which the last step needs (no GPU):

```python
import pandas as pd
from src import selective as S

calls = pd.read_csv("finding_level_calls.csv")
S.confident_errors(calls)
S.direction_check(calls)
S.summarize(S.run_selective(calls))

```

## Data

CheXpert Plus is under a Stanford research use agreement. Images, reports, case lists and
per-image outputs are not included; `results/` holds summary tables only.
