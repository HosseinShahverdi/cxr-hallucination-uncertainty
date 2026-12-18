# cxr-hallucination-uncertainty

When a medical vision-language model writes the same chest X-ray report five times,
where its samples disagree tells us where it is likely wrong. This repo measures that for
**MedGemma-4B** on **CheXpert Plus**, at the level of whole reports and of individual findings.

## Setup

|          |                                                                                                                                              |
| -------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| Data     | CheXpert Plus (Redivis `AIMI/chexpert_plus`), train split, frontal, one image per patient, 900 cases (`cases_v2.csv`)                        |
| Model    | `google/medgemma-4b-pt`, prompt `<start_of_image> findings:`, bf16                                                                           |
| Sampling | 5 samples per image, temperature 0.7, top-p 0.9, max 256 new tokens, seeds 1234–1238                                                         |
| Labels   | CheXbert (`f1chexbert`, mode `rrg`, uncertain = positive) on generated reports and on the radiologist's findings + impression (ground truth) |

`report_fixed.json` from Redivis is **not** used: its labels do not match their own images
(~1–6% agreement vs 100% for `findings_fixed.json` / `impression_fixed.json`).

## Main results

**Accuracy.** Micro F1-14 0.536 per sample, 0.571 by majority vote; macro F1-5 0.465,
in line with the MedGemma model card and the CheXpert Plus baselines. Per label, F1 is lower
than the model card for Cardiomegaly (0.41 vs 0.63) and higher for Pleural Effusion (0.74 vs 0.60).

**Agreement as confidence** (7,200 image × finding calls; AUROC 0.65 for predicting a correct majority call):

| Samples agreeing | Calls | Accuracy [95% CI, image bootstrap] |
| ---------------- | ----- | ---------------------------------- |
| 5/5              | 3,490 | 0.834 [0.821, 0.847]               |
| 4/5              | 2,022 | 0.699 [0.678, 0.720]               |
| 3/5              | 1,688 | 0.555 [0.531, 0.579]               |

**Report-level similarity to the radiologist findings vs errors** (233 cases, Spearman r adjusted
for number of findings and reference length): STS −0.236, BLEU −0.217, ROUGE-L −0.190,
BGE −0.174, chrF −0.161, BioLORD −0.065. Embedding similarity is a weak error signal on
whole reports, although the same embeddings separate same- vs different-finding report pairs
well when reports contain a single finding (AUROC ≈ 0.86).

**Finding-level consistency** (sentences labeled by CheXbert, compared finding by finding across samples):

|                                  | Voting + label | All scores + label | Gain [95% CI]         |
| -------------------------------- | -------------- | ------------------ | --------------------- |
| All calls (7,200)                | 0.703          | 0.731              | +0.028 [0.021, 0.034] |
| Mentioned by ≥ 2 samples (4,037) | 0.663          | 0.699              | +0.035 [0.025, 0.046] |

The gain comes mainly from whether samples mention a finding and agree on its polarity;
sentence-level STS / NLI add little. Samples that agree on a finding's polarity are not more
often right (AUROC < 0.5), i.e. the model can be consistently wrong.

## Layout

| Path                            | Contents                                                                    |
| ------------------------------- | --------------------------------------------------------------------------- |
| `configs/default.yaml`          | data paths, sampling and evaluation settings                                |
| `src/data.py`                   | Redivis access, case list, ground-truth text                                |
| `src/generate.py`               | 5-sample generation, multi-GPU, resumable (`python -m src.generate --help`) |
| `src/labels.py`                 | CheXbert wrapper (with `encode_plus` patch for newer `transformers`)        |
| `src/metrics.py`                | per-label metrics, bootstrap CIs, F1-14 / F1-5                              |
| `src/agreement.py`              | majority vote, accuracy by agreement, Wilson and image-bootstrap CIs        |
| `src/similarity.py`             | BLEU, ROUGE-L, chrF, BioLORD, BGE, STS, NLI; partial Spearman               |
| `src/finding_level.py`          | sentence-level labeling, finding-level scores, evaluation, ablation         |
| `notebooks/kaggle_runner.ipynb` | runs everything on Kaggle                                                   |

## Running

On Kaggle: import `notebooks/kaggle_runner.ipynb`, attach the datasets `reports_v2`,
`chexbert_labels_v2`, `gt_chexbert_findings_impression`, `cases_file`, add secrets
`REDIVIS_TOKEN` and `HF_TOKEN`, enable GPU, Run All. Saved reports and labels are loaded by
default; set the `RUN_*` flags to recompute.

Elsewhere: `pip install -r requirements.txt`, put the files under `data/`, set `REDIVIS_TOKEN`
and `HF_TOKEN` as environment variables. Generation needs a GPU with ≥ 16 GB
(about 10 h for 900 images on 2× T4).

## Data

CheXpert Plus is under a Stanford research use agreement. No images, reports, labels or
generated outputs are committed; `.gitignore` excludes them.
