# CXR Intelligence

Chest X-ray report generation and RAG-based QA on MIMIC-CXR (`text` column = radiology report).

## Layout

```
├── src/cxr_intelligence/     # application package
│   ├── config.py
│   ├── dataset/inspector.py  # QA dataset from CSV
│   ├── report/generator.py   # MedGemma + CLIP
│   ├── qa/pipeline.py        # ColPali/CLIP + reader
│   ├── benchmark/comparison.py
│   └── app/gradio_app.py
├── data/                     # qa_train.json (generated)
├── outputs/                  # benchmark results
├── mimic-cxr-dataset/
├── PROJECT_REPORT.md
├── pyproject.toml
└── app.py                    # Gradio entry point
```

## Setup

```powershell
cd D:\University\Multimedia
pip install -e .
```

Offline mode is default (no Hugging Face downloads). Set `CXR_OFFLINE=0` only if weights are already cached.

## Commands

```powershell
# Build QA dataset (500 studies -> data/qa_train.json)
cxr-build-qa mimic-cxr-dataset 500

# Benchmark (~3 s offline)
cxr-benchmark outputs

# Gradio UI
python app.py
```

See `PROJECT_REPORT.md` for methodology and results.
