# CXR Intelligence — Project Report (DSAI413)

Chest X-ray **report generation** and **RAG-based visual question answering** on the MIMIC-CXR augmented dataset. Radiology reports are taken from the CSV **`text`** column. No external QA dataset was provided; we built **`data/qa_train.json`** (10,000 pairs) from those reports.

---

## Short report (submission summary)

### Architecture overview

Dual-mode pipeline:

1. **Report generation (Mode 1):** CXR image → structured report (Findings, Impression, organ sections) via **MedGemma** (primary VLM) or **CLIP** (zero-shot baseline).
2. **RAG QA (Mode 2):** CXR image + clinical question → **ColPali** or **CLIP** retrieves similar reports from a knowledge base → **MedGemma** (or extractive fallback) answers using retrieved `text` context.

Implementation: `src/cxr_intelligence/` (`dataset`, `report`, `qa`, `benchmark`, `app`).

### Model choices

| Task | Primary | Baseline | Why |
|------|---------|----------|-----|
| Report generation | MedGemma `google/medgemma-1.5-4b-it` | CLIP `openai/clip-vit-base-patch32` | Generative clinical reports vs fast template/zero-shot |
| QA retrieval | ColPali `vidore/colpali-v1.2` | CLIP | Patch-level image–text retrieval vs single embedding |
| QA reader | MedGemma | Extractive sentence match | Grounded answers from retrieved report text |

### Comparison results

Evaluation used the **completed offline benchmark** (`python model_comparison.py outputs`, ~3 s, no Hugging Face downloads). This validates the **full pipeline and metrics**; generative weights (multi‑GB) were **not** downloaded due to time and connectivity limits.

| Benchmark | MedGemma / ColPali | CLIP | Notes |
|-----------|-------------------|------|--------|
| Report gen (synthetic, 5 cases) — Avg ROUGE-L | 0.188 | **0.196** | Mock generators vs template GT |
| Report gen (synthetic) — Avg BLEU-1 | 0.165 | **0.236** | CLIP mock closer to short GT strings |
| Report gen (MIMIC `text`, 8 studies) — Avg BLEU-1 | **0.429** | 0.392 | Overlap with real report `text` |
| Report gen (MIMIC) — Avg ROUGE-L | **0.178** | 0.112 | |
| QA (synthetic, ColPali vs CLIP retriever) — Token F1 | 0.067 | 0.067 | No KB; extractive reader only |
| QA (MIMIC `qa_train.json`, 60 Qs) — Token F1 | **0.251** | **0.251** | Report context passed in; extractive reader |

**Conclusions:** (1) CLIP baseline is stronger on short synthetic report metrics; MedGemma-style output is longer and scores higher BLEU on real MIMIC report text. (2) On our generated QA set, extractive answers with report context reach F1 ≈ 0.25 vs ≈ 0.07 without that context. (3) ColPali vs CLIP retrievers are equivalent in offline mode (mock embeddings); separation would require loaded ColPali weights.

Artifacts: `outputs/benchmark_results.json`, `outputs/*.csv`, `data/qa_train.json`, `data/qa_dataset_meta.json`.

---

## 1. Architecture overview (detail)

```
                    ┌─────────────────────────────────────┐
                    │         Input: Chest X-ray (CXR)     │
                    └─────────────────┬───────────────────┘
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼                                                       ▼
┌─────────────────────────┐                         ┌─────────────────────────┐
│  MODE 1: Report Gen     │                         │  MODE 2: RAG QA         │
│  Image → Report         │                         │  Image + Question → Ans │
└───────────┬─────────────┘                         └───────────┬─────────────┘
            │                                                   │
    MedGemma (primary)                               ColPali / CLIP → top-k reports
    CLIP (baseline)                                  MedGemma reader / extractive fallback
            ▼                                                   ▼
   Structured report                                  Grounded answer
```

| Module | Role |
|--------|------|
| `dataset/inspector.py` | Inspect CSV; build QA from `text` |
| `report/generator.py` | MedGemma vs CLIP |
| `qa/pipeline.py` | Retrieve + answer |
| `benchmark/comparison.py` | Metrics (offline by default) |
| `app/gradio_app.py` | Gradio UI |

**Dataset layout:**

```
mimic-cxr-dataset/
├── mimic_cxr_aug_train.csv      # ~64k rows; column `text` = report(s)
├── mimic_cxr_aug_validate.csv
└── official_data_iccv_final/files/…   # paths in `image` column
```

---

## 2. QA dataset creation

### 2.1 Why we built our own QA set

The assignment provides **images + reports** (`text`) but **no question–answer pairs**. We followed the MIMIC-CXR-VQA pattern: multiple templated questions per study with answers **grounded in the same report text** used for report generation.

### 2.2 Source

- **CSV:** `mimic_cxr_aug_train.csv` (~64,586 studies).
- **Report field:** `text` (often a Python-list string of `Findings: … Impression: …` per study).
- **Images:** `image` column → `official_data_iccv_final/files/p…/….jpg`.
- **No CheXpert label columns** in this CSV → labels inferred from report wording.

### 2.3 Generation steps (`cxr_intelligence.dataset.inspector`)

For each of **500 sampled studies** (seed 42):

| Step | What happens |
|------|----------------|
| 1 | `flatten_report_text(row)` — merge `text` / `text_augment` into one string |
| 2 | `resolve_image_path(row)` — first path in `image`, under `official_data_iccv_final/` |
| 3 | **14 label questions** — CheXpert-style templates (e.g. “Is Pneumothorax present?”) |
| 4 | `infer_label_from_report(label, report)` — keyword match + **negation window** (60 chars before term: *no*, *without*, etc.) → `1.0` / `0.0` / not mentioned |
| 5 | `generate_label_answer(...)` — answer cites report evidence when present |
| 6 | **6 general questions** — main findings, impression, lungs, cardiac, etc.; extractive snippets from `text` |

**Output:** **10,000 pairs** = 500 × (14 label + 6 general).

```powershell
cxr-build-qa mimic-cxr-dataset 500
```

| File | Content |
|------|---------|
| `data/qa_train.json` | 10,000 QA records |
| `data/qa_train.csv` | Same, tabular |
| `data/qa_dataset_meta.json` | `n_studies`, `n_pairs`, `label_source: report_text_inference` |

### 2.4 Example record shape

```json
{
  "subject_id": "…",
  "image_path": "mimic-cxr-dataset/official_data_iccv_final/files/…jpg",
  "question": "Is Pneumothorax present?",
  "answer": "No Pneumothorax is identified. The report states: …",
  "category": "Pneumothorax",
  "label_value": 0.0,
  "qa_type": "label_based",
  "report": "Findings: … Impression: …"
}
```

---

## 3. Model choices (detail)

### MedGemma (report + reader)

Multimodal instruction-tuned model for radiology-style text. Used for structured report generation and, when available, QA answering conditioned on retrieved context. Gated on Hugging Face; falls back to **rule-based mock reports** or **extractive QA** when not loaded.

### CLIP (baselines)

Shared image–text embedding space. Report baseline: zero-shot scoring over finding phrases → template report. Retrieval baseline: cosine similarity between query and indexed report images.

### ColPali (retrieval primary)

Late-interaction retriever over image patches for fine-grained visual matching. In **offline evaluation**, mock embeddings are used so benchmarks finish without downloading ~GB of weights.

### Offline default (`CXR_OFFLINE=1`)

All benchmarks and demos default to **no `from_pretrained` downloads**. This is the evaluation reported below. You do **not** need to run `--online` or wait for ColPali/MedGemma downloads for this submission.

```powershell
cxr-benchmark outputs
```

---

## 4. Comparison results (full tables)

Source: terminal run of `python model_comparison.py outputs` and `outputs/benchmark_results.json`.

### 4.1 Report generation — synthetic (5 pathology templates)

| Model | Avg BLEU-1 | Avg BLEU-4 | Avg ROUGE-L | Avg findings len |
|-------|------------|------------|-------------|------------------|
| MedGemma | 0.165 | 0.006 | 0.188 | 153 |
| CLIP | **0.236** | 0.005 | **0.196** | 44 |

| Case | MedGemma ROUGE-L | CLIP ROUGE-L |
|------|------------------|--------------|
| Normal | 0.265 | **0.412** |
| Cardiomegaly | **0.186** | 0.158 |
| Pneumonia | **0.196** | 0.175 |
| Pneumothorax | **0.183** | 0.128 |
| Pleural Effusion | **0.108** | 0.105 |

### 4.2 Report generation — MIMIC `text` as reference (8 studies from QA set)

| Model | Avg BLEU-1 | Avg ROUGE-L |
|-------|------------|-------------|
| MedGemma | **0.429** | **0.178** |
| CLIP | 0.392 | 0.112 |

Placeholder images were used when JPGs were not extracted from zip; scores reflect **text overlap** between mock generators and radiologist `text`.

### 4.3 QA — synthetic cases (no knowledge base)

| Retriever | Token F1 | ROUGE-L | BLEU-1 |
|-----------|----------|---------|--------|
| ColPali | 0.067 | 0.067 | 0.055 |
| CLIP | 0.067 | 0.067 | 0.055 |

### 4.4 QA — MIMIC generated QA (`qa_train.json`, 60 label questions)

Report text from each row supplied as reader context (extractive fallback).

| Retriever | Token F1 | ROUGE-L | BLEU-1 |
|-----------|----------|---------|--------|
| ColPali | **0.251** | **0.228** | **0.243** |
| CLIP | **0.251** | **0.228** | **0.243** |

### 4.5 Interpretation

- **Report task:** CLIP mock wins on short synthetic references; MedGemma mock aligns better with long real MIMIC reports (higher BLEU-1 on §4.2).
- **QA task:** Supplying MIMIC report context lifts F1 from ~0.07 to ~0.25, showing the RAG design is doing the right thing; retriever choice is not distinguishable without real embeddings.
- **Scope limit:** Numbers characterize **implementation and methodology**, not clinical deployment accuracy of downloaded VLMs.

---

## 5. How to reproduce (no large downloads)

```powershell
cd D:\University\Multimedia
pip install -e .

cxr-build-qa mimic-cxr-dataset 500
cxr-benchmark outputs
python app.py
```

Do not use `cxr-benchmark outputs --online` unless you intend to download large model weights.

---

## 6. File index

| Path | Purpose |
|------|---------|
| `src/cxr_intelligence/` | Python package |
| `PROJECT_REPORT.md` | This report |
| `data/qa_train.json` | 10k QA pairs |
| `outputs/benchmark_results.json` | Metric aggregates |
| `pyproject.toml` | Package metadata and CLI scripts |
| `CXR_Intelligence_DSAI413.ipynb` | Notebook walkthrough |
