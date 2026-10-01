# cxr-uncertainty-vlm

Uncertainty quantification for VLM-generated chest X-ray reports (MedGemma on
CheXpert Plus). Core claim: semantic self-consistency across N sampled reports
(BioLORD embeddings) tracks factual error against CheXpert ground truth.

## Layout

| Path | Purpose |
|---|---|
| `src/labels.py` | Keyword + negation label extractor (as used in Phases 1-3) |
| `src/metrics.py` | Per-label accuracy/sensitivity/specificity, uncertainty-vs-error Spearman r, over-assertion rate |
| `src/audit_ec_labels.py` | Audit of "Enlarged Cardiomediastinum" labels vs. report text |
| `notebooks/` | Experiment notebooks (add as they are cleaned up) |

## Data (not included)

CheXpert Plus is distributed under a Stanford research use agreement. Images,
reports, case lists and generated-report checkpoints are git-ignored on
purpose. Fetch the data yourself via Redivis (`AIMI/chexpert_plus`), and keep it
out of the repo and out of third-party APIs.

## Phases

- **Phase 1/2**: MedGemma-4B-pt, minimal prompt `"<start_of_image> findings:"`, N=5 samples,
  n=257 cases. Uncertainty-error Spearman r = 0.199 (p = 0.0014).
- **Phase 3 pilot** (n=60, label-weighted): 2x2 of model (4b-pt, 1.5-4b-it) x prompt
  (baseline, checklist); plus Qwen2.5-VL-7B. Checklist prompting looped on 4b-pt and
  over-asserted labels on 1.5-4b-it. Pooled r is not comparable to Phase 2.
- **Label audit**: of 6,989 patient-deduplicated "Enlarged Cardiomediastinum" positives,
  ~0.4% have report text that supports the label; ~13% directly contradict it.
  Consistent with published CheXpert-labeler weaknesses (VisualCheXbert, CheXbert).

## Known limitations of the extractor

- Negation patterns are matched anywhere in the report, not within a window of the keyword.
- Cardiomegaly language is not treated as support for Enlarged Cardiomediastinum.
- Keyword lists are English-only and miss paraphrases; hedged findings ("could represent")
  count as positive, which inflates sensitivity for verbose models (see over-assertion).

## Usage

```python
import sys; sys.path.insert(0, "src")
from metrics import per_label_metrics, uncertainty_vs_error, over_assertion
table = per_label_metrics(results, gt_df)   # results: {case: {"reports": [...]}}
```
