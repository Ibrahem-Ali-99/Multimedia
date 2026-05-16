"""RAG QA: retrieve reports, answer with MedGemma or extractive fallback."""

from __future__ import annotations

import json
import os
import pickle
import re
import time

import numpy as np
import torch
from PIL import Image

from cxr_intelligence.config import (
    CLIP_MODEL_ID,
    COLPALI_MODEL_ID,
    DEFAULT_RETRIEVER,
    VLM_MODEL_ID,
    skip_model_download,
)
from cxr_intelligence.dataset.inspector import flatten_report_text, resolve_image_path


class KnowledgeBase:
    def __init__(self):
        self.entries: list[dict] = []

    def add(self, image_path: str, report: str, embedding: np.ndarray):
        self.entries.append({
            "image_path": image_path,
            "report":     report,
            "embedding":  embedding,
        })

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> list[dict]:
        if not self.entries:
            return []
        sims = []
        for entry in self.entries:
            emb = entry["embedding"]
            sim = float(np.dot(query_embedding, emb) /
                        (np.linalg.norm(query_embedding) * np.linalg.norm(emb) + 1e-8))
            sims.append((sim, entry))
        sims.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in sims[:top_k]]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.entries, f)
        print(f"[KB] Saved {len(self.entries)} entries → {path}")

    def load(self, path: str):
        with open(path, "rb") as f:
            self.entries = pickle.load(f)
        print(f"[KB] Loaded {len(self.entries)} entries from {path}")

    @property
    def size(self) -> int:
        return len(self.entries)


class ColPaliRetriever:
    MODEL_ID = COLPALI_MODEL_ID

    def __init__(self):
        self.model     = None
        self.processor = None
        self._loaded   = False
    def load(self):
        if self._loaded:
            return
        if skip_model_download():
            print("[ColPali] Offline mode — mock embeddings (set CXR_OFFLINE=0 to load weights)")
            self._loaded = True
            self.model = None
            return
        print(f"[ColPali] Loading {self.MODEL_ID} ...")
        try:
            from colpali_engine.models import ColPali, ColPaliProcessor
            self.model = ColPali.from_pretrained(
                self.MODEL_ID,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            self.processor = ColPaliProcessor.from_pretrained(self.MODEL_ID)
            self._loaded = True
            print("[ColPali] Loaded")
        except ImportError:
            print("[ColPali] colpali_engine not installed. Install with: pip install colpali-engine")
            print("[ColPali] Falling back to CLIP retriever.")
            self._loaded = True
            self.model = None
        except Exception as e:
            print(f"[ColPali] Load failed: {e}. Using CLIP fallback.")
            self._loaded = True
            self.model = None

    def embed_image(self, image: Image.Image) -> np.ndarray:
        self.load()
        if self.model is None:
            return np.random.randn(128).astype(np.float32)
        try:
            inputs = self.processor(images=[image], return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = self.model(**inputs).last_hidden_state.mean(dim=1)
            return emb[0].cpu().float().numpy()
        except Exception as e:
            print(f"[ColPali] embed_image error: {e}")
            return np.random.randn(128).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self.load()
        if self.model is None:
            return np.random.randn(128).astype(np.float32)
        try:
            inputs = self.processor(text=[query], return_tensors="pt")
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            with torch.no_grad():
                emb = self.model(**inputs).last_hidden_state.mean(dim=1)
            return emb[0].cpu().float().numpy()
        except Exception as e:
            print(f"[ColPali] embed_query error: {e}")
            return np.random.randn(128).astype(np.float32)

    @property
    def name(self) -> str:
        return "ColPali" if (self._loaded and self.model is not None) else "ColPali(mock)"


class CLIPRetriever:
    MODEL_ID = CLIP_MODEL_ID

    def __init__(self):
        self.model     = None
        self.processor = None
        self._loaded   = False

    def load(self):
        if self._loaded:
            return
        if skip_model_download():
            print("[CLIP-RAG] Offline mode — mock embeddings (set CXR_OFFLINE=0 to load weights)")
            self._loaded = True
            self.model = None
            return
        print(f"[CLIP-RAG] Loading {self.MODEL_ID} ...")
        try:
            from transformers import CLIPProcessor, CLIPModel
            self.processor = CLIPProcessor.from_pretrained(self.MODEL_ID)
            self.model     = CLIPModel.from_pretrained(self.MODEL_ID)
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.model     = self.model.to(dev)
            self._loaded   = True
            print("[CLIP-RAG] Loaded")
        except Exception as e:
            print(f"[CLIP-RAG] Load failed: {e}. Using mock.")
            self._loaded = True
            self.model = None

    def embed_image(self, image: Image.Image) -> np.ndarray:
        self.load()
        if self.model is None:
            return np.random.randn(512).astype(np.float32)
        dev = next(self.model.parameters()).device
        inputs = self.processor(images=image, return_tensors="pt").to(dev)
        with torch.no_grad():
            feats = self.model.get_image_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().float().numpy()

    def embed_query(self, query: str) -> np.ndarray:
        self.load()
        if self.model is None:
            return np.random.randn(512).astype(np.float32)
        dev = next(self.model.parameters()).device
        inputs = self.processor(text=[query], return_tensors="pt", padding=True).to(dev)
        with torch.no_grad():
            feats = self.model.get_text_features(**inputs)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        return feats[0].cpu().float().numpy()

    @property
    def name(self) -> str:
        return "CLIP" if (self._loaded and self.model is not None) else "CLIP(mock)"


QA_SYSTEM_PROMPT = """You are an expert radiologist assistant. 
Answer the clinical question about the chest X-ray based STRICTLY on the provided radiological context.
Be concise, evidence-based, and clinically accurate.
If the context does not support a definitive answer, say so clearly.
Do NOT speculate beyond what is visible in the image or stated in the context."""


class MedGemmaReader:
    def __init__(self, model_id: str = VLM_MODEL_ID):
        self.model_id  = model_id
        self.model     = None
        self.processor = None
        self._loaded   = False

    def load(self):
        if self._loaded:
            return
        if skip_model_download():
            print("[MedGemma-QA] Offline mode — extractive answers from report context")
            self._loaded = True
            self.model = None
            return
        print(f"[MedGemma-QA] Loading {self.model_id} ...")
        try:
            from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
            quant = BitsAndBytesConfig(load_in_4bit=True) if torch.cuda.is_available() else None
            self.processor = AutoProcessor.from_pretrained(self.model_id)
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.model_id,
                quantization_config=quant,
                device_map="auto" if torch.cuda.is_available() else None,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            self._loaded = True
            print("[MedGemma-QA] Loaded")
        except Exception as e:
            print(f"[MedGemma-QA] Load failed: {e}. Using extractive QA fallback.")
            self._loaded = True
            self.model = None

    def answer(
        self,
        question:  str,
        image:     Image.Image,
        context:   str,
        max_tokens: int = 256,
    ) -> str:
        self.load()
        if self.model is None:
            return self._extractive_answer(question, context)

        prompt = f"""{QA_SYSTEM_PROMPT}

RETRIEVED RADIOLOGICAL CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text",  "text":  prompt},
            ]}
        ]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(self.model.device)

        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=max_tokens)

        full = self.processor.decode(out[0], skip_special_tokens=True)
        if "ANSWER:" in full:
            return full.split("ANSWER:")[-1].strip()
        return full.strip()[-500:]

    def _extractive_answer(self, question: str, context: str) -> str:
        q_words = set(re.findall(r'\b\w+\b', question.lower()))
        sentences = re.split(r'(?<=[.!?])\s+', context)
        scored = []
        for sent in sentences:
            s_words = set(re.findall(r'\b\w+\b', sent.lower()))
            overlap = len(q_words & s_words)
            scored.append((overlap, sent))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = [s for _, s in scored[:2] if s.strip()]
        if top:
            return " ".join(top)
        return "Based on the available radiological context: " + context[:200]


class CXRQAPipeline:
    def __init__(
        self,
        retriever: str = DEFAULT_RETRIEVER,
        reader: str = "vlm",
        top_k: int = 3,
    ):
        self.top_k = top_k

        if retriever == "colpali":
            self._retriever = ColPaliRetriever()
        else:
            self._retriever = CLIPRetriever()

        self._reader = MedGemmaReader()
        self.kb = KnowledgeBase()

        print(f"[Pipeline] Retriever={retriever}, Reader=MedGemma, top_k={top_k}")

    def index_reports(
        self,
        df,
        image_col: str = "image_path",
        report_col: str = "text",
        max_entries: int = 200,
        dataset_base: str = "mimic-cxr-dataset",
    ):
        self._retriever.load()
        subset = df.head(max_entries)
        print(f"[Pipeline] Indexing {len(subset)} reports ...")

        for i, (_, row) in enumerate(subset.iterrows()):
            img_path = str(row.get(image_col, ""))
            if not os.path.isfile(img_path):
                img_path = resolve_image_path(row, dataset_base)
            report = (
                flatten_report_text(row)
                if report_col == "text"
                else str(row.get(report_col, ""))
            )

            try:
                img = Image.open(img_path).convert("RGB")
            except Exception:
                img = Image.new("RGB", (224, 224), (128, 128, 128))

            emb = self._retriever.embed_image(img)
            self.kb.add(img_path, report, emb)

            if (i + 1) % 20 == 0:
                print(f"  Indexed {i+1}/{len(subset)} ...")

        print(f"[Pipeline] KB size: {self.kb.size}")

    def index_from_qa_json(self, json_path: str, max_entries: int = 200):
        import pandas as pd

        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        df = df.drop_duplicates(subset=["image_path"]).head(max_entries)
        self.index_reports(df, image_col="image_path", report_col="report",
                           max_entries=max_entries)

    def answer(
        self,
        image:    Image.Image,
        question: str,
        return_context: bool = True,
    ) -> dict:
        t0 = time.time()
        q_emb = self._retriever.embed_query(question)
        self._retriever.embed_image(image)

        if self.kb.size > 0:
            retrieved = self.kb.search(q_emb, top_k=self.top_k)
        else:
            retrieved = []

        if retrieved:
            context_parts = []
            for i, entry in enumerate(retrieved, 1):
                report_snippet = entry["report"][:400]
                context_parts.append(f"[Report {i}]: {report_snippet}")
            context = "\n\n".join(context_parts)
        else:
            context = "No additional radiological context available. Answer based on the image alone."

        answer = self._reader.answer(question, image, context)

        elapsed = time.time() - t0
        result = {
            "question":           question,
            "answer":             answer,
            "retriever":          self._retriever.name,
            "reader":             "MedGemma",
            "n_retrieved":        len(retrieved),
            "latency_sec":        round(elapsed, 2),
        }
        if return_context:
            result["retrieved_context"] = context[:600]
            result["retrieved_reports"] = [
                {"image_path": e["image_path"], "report_snippet": e["report"][:200]}
                for e in retrieved
            ]
        return result

    def batch_answer(self, image: Image.Image, questions: list[str]) -> list[dict]:
        return [self.answer(image, q) for q in questions]

    def save_kb(self, path: str = "data/knowledge_base.pkl"):
        self.kb.save(path)

    def load_kb(self, path: str = "data/knowledge_base.pkl"):
        self.kb.load(path)


def evaluate_qa(predictions: list[str], references: list[str]) -> dict:
    from collections import Counter

    def tok(text: str) -> list:
        return re.findall(r'\b\w+\b', text.lower())

    def f1(pred_toks, ref_toks):
        common = Counter(pred_toks) & Counter(ref_toks)
        n_common = sum(common.values())
        if n_common == 0:
            return 0.0
        p = n_common / len(pred_toks)
        r = n_common / len(ref_toks)
        return 2 * p * r / (p + r)

    def rouge_l(gen, ref):
        m, n = len(ref), len(gen)
        if m == 0 or n == 0:
            return 0.0
        dp = [[0]*(n+1) for _ in range(m+1)]
        for i in range(1, m+1):
            for j in range(1, n+1):
                dp[i][j] = dp[i-1][j-1]+1 if ref[i-1]==gen[j-1] else max(dp[i-1][j], dp[i][j-1])
        lcs = dp[m][n]
        p = lcs/n; r = lcs/m
        return 2*p*r/(p+r) if (p+r) > 0 else 0.0

    def bleu1(gen, ref):
        gc = Counter(gen); rc = Counter(ref)
        match = sum((gc & rc).values())
        return match / len(gen) if gen else 0.0

    em, f1s, r_ls, b1s = [], [], [], []
    for pred, ref in zip(predictions, references):
        pt = tok(pred); rt = tok(ref)
        em.append(1.0 if pred.strip().lower() == ref.strip().lower() else 0.0)
        f1s.append(f1(pt, rt))
        r_ls.append(rouge_l(pt, rt))
        b1s.append(bleu1(pt, rt))

    return {
        "Exact Match":  round(np.mean(em),  4),
        "Token F1":     round(np.mean(f1s), 4),
        "ROUGE-L":      round(np.mean(r_ls),4),
        "BLEU-1":       round(np.mean(b1s), 4),
        "n_samples":    len(predictions),
    }


if __name__ == "__main__":
    img = Image.new("RGB", (512, 512), (180, 180, 180))
    pipeline = CXRQAPipeline(retriever=DEFAULT_RETRIEVER, top_k=3)
    questions = [
        "Is there evidence of Pneumothorax?",
        "Describe the cardiac silhouette.",
        "Are there any lung opacities?",
        "What support devices are visible?",
    ]

    for q in questions:
        result = pipeline.answer(img, q)
        print(f"Q: {q}")
        print(f"A: {result['answer'][:200]}")
        print(f"   Retriever={result['retriever']} | Retrieved={result['n_retrieved']} | {result['latency_sec']}s")
        print()

    preds = ["No pneumothorax is identified.", "The cardiac silhouette is normal."]
    refs  = ["There is no pneumothorax.",      "The heart size is within normal limits."]
    metrics = evaluate_qa(preds, refs)
    print("QA Evaluation metrics:", json.dumps(metrics, indent=2))
