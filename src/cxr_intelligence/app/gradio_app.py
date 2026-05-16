"""Gradio UI for report generation and RAG QA."""

from __future__ import annotations

import os
import time

import gradio as gr
from PIL import Image

from cxr_intelligence.config import setup_hf
from cxr_intelligence.qa.pipeline import CXRQAPipeline
from cxr_intelligence.report.generator import CLIPReportGenerator, MedGemmaReportGenerator

setup_hf()

_mg_gen = None
_clip_gen = None
_pipeline_colpali = None
_pipeline_clip    = None


def get_report_generators():
    global _mg_gen, _clip_gen
    if _mg_gen is None:
        _mg_gen   = MedGemmaReportGenerator()
    if _clip_gen is None:
        _clip_gen = CLIPReportGenerator()
    return _mg_gen, _clip_gen


def get_pipelines():
    global _pipeline_colpali, _pipeline_clip
    if _pipeline_colpali is None:
        _pipeline_colpali = CXRQAPipeline(retriever="colpali", top_k=3)
    if _pipeline_clip is None:
        _pipeline_clip = CXRQAPipeline(retriever="clip", top_k=3)
    return _pipeline_colpali, _pipeline_clip


def generate_report_both_models(image):
    """Run both MedGemma and CLIP on the uploaded image."""
    if image is None:
        return "⚠️ Please upload a chest X-ray image.", "⚠️ Please upload a chest X-ray image.", ""

    try:
        pil_img = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image
        mg_gen, clip_gen = get_report_generators()

        t0 = time.time()
        mg_result = mg_gen.generate_report(pil_img)
        mg_time   = time.time() - t0

        t0 = time.time()
        cl_result = clip_gen.generate_report(pil_img)
        cl_time   = time.time() - t0

        def format_report(result: dict, model_name: str, elapsed: float) -> str:
            findings   = result.get("findings", "N/A")
            impression = result.get("impression", "N/A")
            lungs      = result.get("lungs", "")
            heart      = result.get("heart", "")
            return f"""### 🏥 {model_name} Report  ⏱ {elapsed:.2f}s

**FINDINGS:**
{findings[:600]}

**IMPRESSION:**
{impression[:300]}

---
*Model: {result.get('model_id', model_name)}*
"""

        mg_text   = format_report(mg_result, "MedGemma", mg_time)
        clip_text = format_report(cl_result, "CLIP Baseline", cl_time)

        comparison_md = f"""
| Metric | MedGemma | CLIP |
|--------|----------|------|
| Latency | {mg_time:.2f}s | {cl_time:.2f}s |
| Findings length | {len(mg_result.get('findings',''))} chars | {len(cl_result.get('findings',''))} chars |
| Output type | Generative (LLM) | Template-based (zero-shot) |
| GPU required | ✅ (recommended) | ❌ |
"""
        return mg_text, clip_text, comparison_md

    except Exception as e:
        err = f"❌ Error: {str(e)}"
        return err, err, ""


def generate_report_single(image, model_choice: str):
    """Generate report with a single selected model."""
    if image is None:
        return "⚠️ Please upload a chest X-ray image."

    pil_img = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image
    mg_gen, clip_gen = get_report_generators()

    if model_choice == "MedGemma":
        result = mg_gen.generate_report(pil_img)
    else:
        result = clip_gen.generate_report(pil_img)

    raw = result.get("raw", "")
    findings = result.get("findings", raw[:400])
    impression = result.get("impression", "")
    return f"""**FINDINGS:**
{findings}

**IMPRESSION:**
{impression}

*Latency: {result.get('latency_sec', '?')}s | Model: {model_choice}*"""


EXAMPLE_QUESTIONS = [
    "Is there evidence of pneumothorax?",
    "Describe the cardiac silhouette and comment on heart size.",
    "Are there any lung opacities or consolidations?",
    "Is pleural effusion present?",
    "What support devices are visible?",
    "Are there any signs of cardiomegaly?",
    "Is Atelectasis observed?",
    "What are the main findings in this chest X-ray?",
    "Are there any acute findings requiring urgent attention?",
    "Describe the condition of the mediastinum.",
]


def answer_question(image, question: str, retriever_choice: str):
    """Answer a clinical question about the uploaded X-ray."""
    if image is None:
        return "⚠️ Please upload a chest X-ray image.", "", ""
    if not question.strip():
        return "⚠️ Please enter a clinical question.", "", ""

    pil_img = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image
    cp, cl_pipe = get_pipelines()

    pipeline = cp if retriever_choice == "ColPali" else cl_pipe

    result = pipeline.answer(pil_img, question)

    answer    = result.get("answer", "No answer generated.")
    context   = result.get("retrieved_context", "No context retrieved.")
    retriever = result.get("retriever", retriever_choice)
    latency   = result.get("latency_sec", "?")
    n_ret     = result.get("n_retrieved", 0)

    answer_md = f"""### 💬 Answer

{answer}

---
*Retriever: {retriever} | Retrieved: {n_ret} docs | Latency: {latency}s*"""

    context_md = f"""**Retrieved Context (top-{n_ret}):**

{context[:800] if context else 'No context available (knowledge base empty).'}

> 💡 Index reports from the MIMIC-CXR dataset to enable full RAG retrieval."""

    tokens_gen = set(answer.lower().split())
    tokens_q   = set(question.lower().split())
    relevance  = len(tokens_gen & tokens_q) / max(len(tokens_q), 1)

    metrics_md = f"""| Metric | Value |
|--------|-------|
| Retriever | {retriever} |
| Docs Retrieved | {n_ret} |
| Answer Length | {len(answer)} chars |
| Query-Answer Overlap | {relevance:.1%} |
| Latency | {latency}s |"""

    return answer_md, context_md, metrics_md


def batch_qa(image, questions_text: str, retriever_choice: str):
    """Answer multiple questions at once."""
    if image is None:
        return "⚠️ Please upload an image."
    questions = [q.strip() for q in questions_text.strip().split("\n") if q.strip()]
    if not questions:
        return "⚠️ Enter one question per line."

    pil_img = Image.fromarray(image).convert("RGB") if not isinstance(image, Image.Image) else image
    cp, cl_pipe = get_pipelines()
    pipeline = cp if retriever_choice == "ColPali" else cl_pipe

    output_parts = []
    for i, q in enumerate(questions[:10], 1):
        result = pipeline.answer(pil_img, q)
        answer = result.get("answer", "")
        output_parts.append(f"**Q{i}: {q}**\n{answer[:300]}\n")

    return "\n---\n".join(output_parts)


def run_benchmark_demo():
    from cxr_intelligence.benchmark.comparison import run_full_benchmark

    results = run_full_benchmark(output_dir="outputs")

    rg_agg = results.get("report_generation_aggregate", {})
    qa_agg = results.get("qa_aggregate", {})

    rg_table = "### Report Generation Benchmark\n\n"
    rg_table += "| Model | BLEU-1 | BLEU-4 | ROUGE-L | Avg Time(s) |\n"
    rg_table += "|-------|--------|--------|---------|-------------|\n"
    for model, m in rg_agg.items():
        rg_table += f"| {model} | {m['Avg BLEU-1']} | {m['Avg BLEU-4']} | {m['Avg ROUGE-L']} | {m['Avg Time(s)']} |\n"

    qa_table = "\n\n### QA Pipeline Benchmark\n\n"
    qa_table += "| Retriever | Exact Match | Token F1 | ROUGE-L | BLEU-1 | Avg Latency |\n"
    qa_table += "|-----------|-------------|----------|---------|--------|-------------|\n"
    if isinstance(qa_agg, dict):
        qa_table += "*(See outputs/qa_benchmark.csv)*\n"

    analysis = results.get("model_analysis", {})
    analysis_md = "\n\n### Model Analysis\n\n"
    for mode, models in analysis.items():
        analysis_md += f"**{mode.replace('_',' ').title()}**\n"
        for model, info in models.items():
            analysis_md += f"- **{model}**: {info['best_for']}\n"
        analysis_md += "\n"

    return rg_table + qa_table + analysis_md


CSS = """
.gr-button-primary { background: #1a5276 !important; }
.report-box { background: #f8f9fa; border-radius: 8px; padding: 16px; }
#title { text-align: center; margin-bottom: 0; }
#subtitle { text-align: center; color: #555; margin-top: 4px; }
"""


def build_demo():
    with gr.Blocks(
        title="CXR Intelligence System",
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CSS,
    ) as demo:

        gr.Markdown("# 🩻 Multi-Modal Chest X-Ray Intelligence System", elem_id="title")
        gr.Markdown(
            "**DSAI 413 · Assignment 2** — Dual-Mode: Report Generation & RAG-based QA  "
            "| Models: MedGemma · CLIP · ColPali",
            elem_id="subtitle"
        )

        with gr.Tabs():
            with gr.Tab("Report Generation", id="report"):
                gr.Markdown("""
**Mode 1**: Upload a chest X-ray → get a structured medical report.  
Both **MedGemma** (generative LLM) and **CLIP** (zero-shot template) are run simultaneously for comparison.
""")
                with gr.Row():
                    with gr.Column(scale=1):
                        img_rg = gr.Image(label="Chest X-Ray Image", type="numpy", height=340)
                        model_choice = gr.Radio(
                            ["Both (compare)", "MedGemma", "CLIP"],
                            value="Both (compare)",
                            label="Model Selection",
                        )
                        btn_rg = gr.Button("🔬 Generate Report", variant="primary")

                    with gr.Column(scale=2):
                        with gr.Tab("MedGemma"):
                            out_mg = gr.Markdown(label="MedGemma Report")
                        with gr.Tab("CLIP Baseline"):
                            out_cl = gr.Markdown(label="CLIP Report")
                        with gr.Tab("Comparison"):
                            out_comp = gr.Markdown(label="Model Comparison")

                btn_rg.click(
                    fn=generate_report_both_models,
                    inputs=[img_rg],
                    outputs=[out_mg, out_cl, out_comp],
                )

                gr.Examples(
                    examples=[],
                    inputs=[img_rg],
                    label="Example Images (upload your own MIMIC-CXR images)",
                )

            with gr.Tab("QA (RAG)", id="qa"):
                gr.Markdown("""
**Mode 2**: Ask clinical questions about an X-ray.  
Uses **ColPali** or **CLIP** for retrieval + **MedGemma** to generate grounded answers.
""")
                with gr.Row():
                    with gr.Column(scale=1):
                        img_qa = gr.Image(label="Chest X-Ray Image", type="numpy", height=300)
                        question_input = gr.Textbox(
                            label="Clinical Question",
                            placeholder="e.g. Is there evidence of pneumothorax?",
                            lines=2,
                        )
                        retriever_choice = gr.Radio(
                            ["ColPali", "CLIP"],
                            value="ColPali",
                            label="Retriever Model",
                            info="ColPali: multimodal late-interaction | CLIP: embedding-based",
                        )
                        btn_qa = gr.Button("🔍 Answer Question", variant="primary")

                        gr.Markdown("**Quick Questions:**")
                        for eq in EXAMPLE_QUESTIONS[:5]:
                            gr.Button(eq, size="sm").click(
                                lambda x, q=eq: q,
                                inputs=[],
                                outputs=[question_input],
                            )

                    with gr.Column(scale=2):
                        with gr.Tab("Answer"):
                            out_answer = gr.Markdown(label="Answer")
                        with gr.Tab("Retrieved Context"):
                            out_context = gr.Markdown(label="Context")
                        with gr.Tab("Metrics"):
                            out_metrics = gr.Markdown(label="Metrics")

                btn_qa.click(
                    fn=answer_question,
                    inputs=[img_qa, question_input, retriever_choice],
                    outputs=[out_answer, out_context, out_metrics],
                )

                with gr.Accordion("Batch QA", open=False):
                    batch_questions = gr.Textbox(
                        label="Questions (one per line)",
                        value="\n".join(EXAMPLE_QUESTIONS[:5]),
                        lines=6,
                    )
                    btn_batch = gr.Button("Run Batch QA")
                    out_batch = gr.Markdown()
                    btn_batch.click(
                        fn=batch_qa,
                        inputs=[img_qa, batch_questions, retriever_choice],
                        outputs=[out_batch],
                    )

            with gr.Tab("Benchmark", id="benchmark"):
                gr.Markdown("""
**Model Comparison** — Runs both models on synthetic chest X-ray cases with ground truth reports.
Evaluates BLEU, ROUGE-L, Token F1, and latency.
""")
                btn_bench = gr.Button("▶️ Run Benchmark", variant="primary")
                out_bench = gr.Markdown()
                btn_bench.click(fn=run_benchmark_demo, outputs=[out_bench])

    return demo


def main() -> None:
    build_demo().launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)


if __name__ == "__main__":
    main()
