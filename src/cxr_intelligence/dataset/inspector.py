from __future__ import annotations

import ast
import json
import os
import random
import re
import struct
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd



def find_train_csv(base_path: str = "mimic-cxr-dataset") -> Optional[str]:
    """Return path to train CSV, extracting from zip if needed."""
    direct = os.path.join(base_path, "mimic_cxr_aug_train.csv")
    if os.path.exists(direct):
        return direct
    zip_path = os.path.join(base_path, "mimic-cxr-dataset.zip")
    if os.path.exists(zip_path):
        return extract_first_csv_from_zip(zip_path, direct)
    return None


def extract_first_csv_from_zip(zip_path: str, out_path: str) -> str:
    """Extract the first local file from a zip (train CSV) when central directory is broken."""
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_000_000:
        return out_path
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(zip_path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            raise ValueError(f"Not a zip file: {zip_path}")
        _ver, _flag, method, *_rest = struct.unpack("<HHHHHIIIHH", f.read(26))
        nlen, elen = _rest[-2], _rest[-1]
        name = f.read(nlen).decode("utf-8", errors="replace")
        f.read(elen)
        comp = f.read()
        if method == 8:
            data = zlib.decompress(comp, -zlib.MAX_WBITS)
        elif method == 0:
            data = comp
        else:
            raise ValueError(f"Unsupported compression method {method} for {name}")
        with open(out_path, "wb") as out:
            out.write(data)
    print(f"[extract] Wrote {out_path} ({len(data):,} bytes) from {zip_path}")
    return out_path


def inspect_dataset(base_path: str = "mimic-cxr-dataset"):
    """Inspect train/validate CSV files and print structure."""
    train_path = find_train_csv(base_path)
    val_path = os.path.join(base_path, "mimic_cxr_aug_validate.csv")

    results = {}
    for name, path in [("train", train_path), ("validate", val_path)]:
        if not path or not os.path.exists(path):
            print(f"[!] File not found: {path}")
            continue

        df = pd.read_csv(path, nrows=5)
        full_len = sum(1 for _ in open(path, encoding="utf-8", errors="replace")) - 1
        print(f"\n{'=' * 60}")
        print(f"FILE: {path}")
        print(f"Shape: ~{full_len:,} rows × {len(df.columns)} cols (sampled header)")
        print(f"\nColumns ({len(df.columns)}):")
        for col in df.columns:
            sample = str(df[col].dropna().iloc[0])[:80] if df[col].notna().any() else "N/A"
            print(f"  {col:<35}  sample={sample!r}")
        print(f"\nFirst row text preview:")
        if "text" in df.columns:
            print(flatten_report_text(df.iloc[0])[:400])
        results[name] = df

    return results




def parse_list_field(value: Any) -> list:
    """Parse a CSV cell that may be a list literal or a plain string."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return []
    if s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            return parsed if isinstance(parsed, list) else [str(parsed)]
        except (SyntaxError, ValueError):
            pass
    return [s]


def flatten_report_text(row: pd.Series) -> str:
    """Combine `text` (and optional `impression`) into one report string."""
    parts = []
    for col in ("text", "text_augment", "report", "findings"):
        if col not in row or pd.isna(row[col]):
            continue
        for item in parse_list_field(row[col]):
            t = str(item).strip()
            if t and t.lower() != "nan":
                parts.append(t)
    if "impression" in row and not pd.isna(row["impression"]):
        imp = str(row["impression"]).strip()
        if imp and imp.lower() != "nan":
            parts.append(f"Impression: {imp}")
    seen = set()
    unique = []
    for p in parts:
        if p not in seen:
            seen.add(p)
            unique.append(p)
    return " ".join(unique)


def resolve_image_path(row: pd.Series, dataset_base: str = "mimic-cxr-dataset") -> str:
    """Pick the first image path and map to on-disk location under official_data_iccv_final."""
    for col in ("image", "image_path", "path", "PA", "AP"):
        if col not in row:
            continue
        paths = parse_list_field(row[col])
        if not paths:
            continue
        rel = str(paths[0]).strip().strip("'\"")
        if rel.startswith("official_data"):
            return os.path.join(dataset_base, rel)
        return os.path.join(dataset_base, "official_data_iccv_final", rel.lstrip("/"))
    return ""




CHEXPERT_LABELS = [
    "Atelectasis", "Cardiomegaly", "Consolidation", "Edema",
    "Enlarged Cardiomediastinum", "Fracture", "Lung Lesion",
    "Lung Opacity", "No Finding", "Pleural Effusion",
    "Pleural Other", "Pneumonia", "Pneumothorax", "Support Devices",
]

LABEL_KEYWORDS: dict[str, list[str]] = {
    "Atelectasis": ["atelectasis", "atelectatic"],
    "Cardiomegaly": ["cardiomegaly", "enlarged cardiac", "enlargement of the cardiac"],
    "Consolidation": ["consolidation", "consolidative"],
    "Edema": ["edema", "pulmonary edema", "vascular congestion"],
    "Enlarged Cardiomediastinum": ["cardiomediastinum", "mediastinum enlarged", "widened mediastinum"],
    "Fracture": ["fracture", "fractured", "rib fracture"],
    "Lung Lesion": ["lung lesion", "pulmonary lesion", "pulmonary nodule", "mass"],
    "Lung Opacity": ["opacity", "opacities", "opacification"],
    "No Finding": ["no acute", "normal chest", "unremarkable", "no focal", "within normal"],
    "Pleural Effusion": ["pleural effusion", "effusions"],
    "Pleural Other": ["pleural thickening", "pleural plaque", "pleural abnormality"],
    "Pneumonia": ["pneumonia", "infectious process", "focal consolidation concerning for pneumonia"],
    "Pneumothorax": ["pneumothorax", "pleural line"],
    "Support Devices": [
        "endotracheal", "ett", "ng tube", "nasogastric", "chest tube",
        "pacemaker", "catheter", "central line", "picc", "support device",
    ],
}

NEGATION_PATTERN = re.compile(
    r"\b(no|not|without|absence of|free of|clear of|negative for|"
    r"ruled out|exclude[ds]?|denies|resolved)\b",
    re.IGNORECASE,
)

QUESTION_TEMPLATES = {
    "Atelectasis": [
        "Is Atelectasis observed in this chest X-ray?",
        "Are there signs of Atelectasis?",
        "Can Atelectasis be identified in this image?",
    ],
    "Cardiomegaly": [
        "Is Cardiomegaly present?",
        "Does the heart appear enlarged?",
        "Are there signs of Cardiomegaly in this X-ray?",
    ],
    "Consolidation": [
        "Is Consolidation observed?",
        "Are there signs of Consolidation?",
        "Can Consolidation be identified in this chest X-ray?",
    ],
    "Edema": [
        "Is Edema observed?",
        "Are there signs of Edema in this image?",
        "Can Edema be detected in this X-ray?",
    ],
    "Enlarged Cardiomediastinum": [
        "Is the Cardiomediastinum enlarged?",
        "Are there signs of an enlarged Cardiomediastinum?",
        "Does the image suggest an enlarged Cardiomediastinum?",
    ],
    "Fracture": [
        "Is a Fracture visible in this X-ray?",
        "Are there signs of a Fracture?",
        "Can a Fracture be identified?",
    ],
    "Lung Lesion": [
        "Is a Lung Lesion observed?",
        "Are there signs of a Lung Lesion?",
        "Can a Lung Lesion be detected?",
    ],
    "Lung Opacity": [
        "Is Lung Opacity present?",
        "Are there signs of Lung Opacity?",
        "Can Lung Opacity be identified?",
    ],
    "No Finding": [
        "Are there any abnormal findings in this X-ray?",
        "Does this chest X-ray appear normal?",
        "Are there any indications of disease?",
    ],
    "Pleural Effusion": [
        "Is Pleural Effusion present?",
        "Are there signs of Pleural Effusion?",
        "Can Pleural Effusion be detected?",
    ],
    "Pleural Other": [
        "Is there any Pleural abnormality?",
        "Are there signs of unusual Pleural findings?",
        "Can Pleural conditions be identified?",
    ],
    "Pneumonia": [
        "Is Pneumonia observed?",
        "Are there signs of Pneumonia?",
        "Can Pneumonia be detected in this X-ray?",
    ],
    "Pneumothorax": [
        "Is Pneumothorax present?",
        "Are there signs of Pneumothorax?",
        "Can Pneumothorax be detected?",
    ],
    "Support Devices": [
        "Which Support Devices are present in this image?",
        "Are there any support devices observed?",
        "What types of support devices can be identified?",
    ],
}

GENERAL_QUESTIONS = [
    ("What are the main findings in this chest X-ray?", "main_findings"),
    ("Describe the overall impression from this chest X-ray.", "impression"),
    ("What is the condition of the lungs in this X-ray?", "lung_condition"),
    ("Describe the cardiac silhouette in this chest X-ray.", "cardiac"),
    ("Are there any acute findings in this chest X-ray?", "acute_findings"),
    ("What is the overall assessment of this chest X-ray?", "assessment"),
]


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def _keyword_in_sentence(sentence: str, keywords: list[str]) -> Optional[str]:
    low = sentence.lower()
    for kw in keywords:
        if kw in low:
            return kw
    return None


def _is_negated(sentence: str, keyword: str) -> bool:
    """True if a negation cue appears shortly before the matched keyword."""
    low = sentence.lower()
    idx = low.find(keyword)
    if idx < 0:
        return False
    window = sentence[max(0, idx - 60): idx]
    return bool(NEGATION_PATTERN.search(window))


def infer_label_from_report(label: str, report_text: str) -> tuple[Optional[float], Optional[str]]:
    """
    Infer CheXpert-style label from free-text report.
    Returns (label_value, evidence_sentence).
    label_value: 1.0 positive, 0.0 negative, None if not mentioned.
    """
    if not report_text or report_text.lower() == "nan":
        return None, None

    keywords = LABEL_KEYWORDS.get(label, [label.lower()])
    best_sent = None
    best_neg = None

    for sent in _split_sentences(report_text):
        kw = _keyword_in_sentence(sent, keywords)
        if kw is None:
            continue
        neg = _is_negated(sent, kw)
        if best_sent is None or (best_neg and not neg):
            best_sent = sent
            best_neg = neg

    if best_sent is None:
        return None, None
    return (0.0 if best_neg else 1.0), best_sent[:350]


def generate_label_answer(
    label: str,
    value: Optional[float],
    report_text: str,
    evidence: Optional[str] = None,
) -> str:
    """Build a grounded answer using inferred label value and report evidence."""
    if value is None:
        return (
            f"{label} is not specifically mentioned in the radiograph. "
            "No definitive evidence is observed."
        )
    if value == 1.0:
        snippet = evidence or report_text[:200]
        return f"{label} is observed in this radiograph. Specifically: {snippet}"
    if value == 0.0:
        snippet = evidence or report_text[:200]
        return (
            f"No {label} is identified. The report states: {snippet}"
        )
    return f"The presence of {label} is uncertain based on the report text."


def report_to_qa_pairs(
    row: pd.Series,
    dataset_base: str = "mimic-cxr-dataset",
    labels: Optional[list[str]] = None,
    max_label_questions: int = 1,
    include_general: bool = True,
) -> list[dict]:
    """Convert one CSV row into QA dicts grounded in the `text` report column."""
    labels = labels or CHEXPERT_LABELS
    report = flatten_report_text(row)
    img_path = resolve_image_path(row, dataset_base)
    subject_id = str(row.get("subject_id", ""))

    csv_labels = [l for l in labels if l in row.index and l in QUESTION_TEMPLATES]

    pairs: list[dict] = []
    for label in labels:
        if label not in QUESTION_TEMPLATES:
            continue

        if label in csv_labels and not pd.isna(row[label]):
            value = float(row[label]) if row[label] in (-1.0, 0.0, 1.0) else row[label]
            evidence = None
        else:
            value, evidence = infer_label_from_report(label, report)

        questions = QUESTION_TEMPLATES[label]
        chosen_q = random.choice(questions[: max_label_questions])
        answer = generate_label_answer(label, value, report, evidence)

        pairs.append({
            "subject_id": subject_id,
            "image_path": img_path,
            "question": chosen_q,
            "answer": answer,
            "category": label,
            "report": report[:2000],
            "label_value": value,
            "qa_type": "label_based",
        })

    if include_general and report:
        for question, cat in GENERAL_QUESTIONS:
            if cat == "main_findings":
                answer = f"The chest radiograph demonstrates: {report[:400]}."
            elif cat == "impression":
                m = re.search(r"impression[:\s]+(.+?)(?:\.|$)", report, re.I)
                snippet = m.group(1).strip() if m else report[:250]
                answer = f"The overall impression: {snippet[:400]}."
            elif cat == "lung_condition":
                m = re.search(r"lungs?[^.]{0,120}\.", report, re.I)
                answer = m.group(0) if m else f"Lung assessment: {report[:250]}."
            elif cat == "cardiac":
                m = re.search(r"(cardiac|heart)[^.]{0,120}\.", report, re.I)
                answer = m.group(0) if m else f"Cardiac assessment: {report[:250]}."
            else:
                answer = f"Based on the radiographic findings: {report[:350]}."

            pairs.append({
                "subject_id": subject_id,
                "image_path": img_path,
                "question": question,
                "answer": answer,
                "category": cat,
                "report": report[:2000],
                "label_value": None,
                "qa_type": "report_general",
            })

    return pairs


def build_qa_dataset(
    csv_path: str,
    output_path: str = "data/qa_train.json",
    n_samples: int = 500,
    random_seed: int = 42,
    dataset_base: str = "mimic-cxr-dataset",
) -> pd.DataFrame:
    """
    Build QA JSON/CSV from MIMIC-CXR train CSV.

    Each of `n_samples` studies yields ~20 pairs:
    14 label questions + 6 general report questions.
    """
    random.seed(random_seed)
    np.random.seed(random_seed)

    print(f"[*] Loading CSV: {csv_path}")
    df = pd.read_csv(csv_path)
    print(f"    Loaded {len(df):,} rows × {len(df.columns)} cols")
    print(f"    Report column: {'text' if 'text' in df.columns else 'MISSING'}")

    csv_labels = [l for l in CHEXPERT_LABELS if l in df.columns]
    if csv_labels:
        print(f"    CheXpert columns present: {csv_labels}")
    else:
        print("    No CheXpert columns — inferring labels from report text")

    if n_samples and n_samples < len(df):
        df_sample = df.sample(n=n_samples, random_state=random_seed).reset_index(drop=True)
    else:
        df_sample = df.copy()
    print(f"    Using {len(df_sample):,} studies for QA generation")

    all_pairs: list[dict] = []
    for _, row in df_sample.iterrows():
        all_pairs.extend(
            report_to_qa_pairs(row, dataset_base=dataset_base, labels=CHEXPERT_LABELS)
        )

    qa_df = pd.DataFrame(all_pairs)
    print(f"\n[*] Generated {len(qa_df):,} QA pairs from {len(df_sample):,} studies")
    print(f"    Per study: ~{len(qa_df) // max(len(df_sample), 1)} pairs")
    print(f"    Category breakdown:\n{qa_df['category'].value_counts().head(10).to_string()}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    csv_out = output_path.replace(".json", ".csv")
    json_out = output_path if output_path.endswith(".json") else output_path + ".json"

    qa_df.to_csv(csv_out, index=False)
    qa_df.to_json(json_out, orient="records", indent=2)
    print(f"\n[OK] Saved:\n    {csv_out}\n    {json_out}")

    meta = {
        "source_csv": csv_path,
        "n_studies": len(df_sample),
        "n_pairs": len(qa_df),
        "random_seed": random_seed,
        "label_source": "chexpert_columns" if csv_labels else "report_text_inference",
        "schema": "14 CheXpert-style label questions + 6 general report questions per study",
    }
    meta_path = os.path.join(os.path.dirname(output_path) or ".", "qa_dataset_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"    {meta_path}")

    return qa_df


def main() -> None:
    import sys

    base = sys.argv[1] if len(sys.argv) > 1 else "mimic-cxr-dataset"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 500

    print("Dataset inspection")
    inspect_dataset(base)

    train_csv = find_train_csv(base)
    if not train_csv:
        print(f"Train CSV not found under {base}")
        return

    print(f"Building QA dataset ({n} studies)")
    qa_df = build_qa_dataset(
        csv_path=train_csv,
        output_path="data/qa_train.json",
        n_samples=n,
        dataset_base=base,
    )
    for _, row in qa_df.sample(min(3, len(qa_df))).iterrows():
        print(f"Q: {row['question']}")
        print(f"A: {row['answer'][:140]}...")


if __name__ == "__main__":
    main()
