"""Bonus: Gradio arayuzu.

Kullanim:
    python src/app.py            # http://127.0.0.1:7860 adresinde acilir

Tarayicidan bir hayvan fotografi yukleyin; ayni LangGraph ajani calisir ve
tahmin, izlenen akis, uyarilar ve rapor ekranda gosterilir. Guven ve kanit esikleri
kaydiricilarla degistirilerek belirsiz tahmin ve eksik kanit yollari denenebilir.
"""
import time

import gradio as gr
from dotenv import load_dotenv

from utils import RESULTS_DIR, ROOT_DIR

load_dotenv(ROOT_DIR / ".env")  # LangSmith ayarlari (varsa)

from agent import CONFIDENCE_THRESHOLD, EVIDENCE_THRESHOLD, TOP_K, compile_app, run_agent  # noqa: E402

APP = compile_app()
EXAMPLES_DIR = RESULTS_DIR / "test_images"

STATUS_ICON = {"completed": "✅", "completed_with_warnings": "⚠️", "failed": "❌"}


def warm_up():
    """Modeli ve embedding'i baslangicta yukler; ilk kullanici beklemesin."""
    t0 = time.time()
    from classify import _load
    from retrieve import get_collection, retrieve
    _load()
    get_collection()
    retrieve("Cat", k=1)
    print(f"Modeller yuklendi ({time.time() - t0:.1f} sn)")


def analyze(image_path, confidence_threshold, evidence_threshold, top_k):
    if not image_path:
        return {}, "Please upload an image first.", ""
    t0 = time.time()
    state = run_agent(APP, image_path, confidence_threshold, evidence_threshold, int(top_k),
                      run_name="animal_explorer:gradio", tags=["gradio"])
    elapsed = time.time() - t0

    probs = {name: float(c) for name, c in state.get("top_predictions", [])}
    status = state.get("status", "failed")
    path = " → ".join(state.get("node_history", []))
    lines = [
        f"### {STATUS_ICON.get(status, '')} {status}",
        f"- **Prediction:** {state.get('predicted_class')} "
        f"({state.get('confidence', 0):.1%}, {state.get('prediction_status')})",
        f"- **Evidence:** {state.get('evidence_status', 'not run')} "
        f"({len(state.get('relevant_docs', []))} relevant passages, "
        f"{state.get('retrieval_attempts', 0)} retrieval attempt(s))",
        f"- **Workflow path:** {path}",
        f"- **Time:** {elapsed:.2f} s",
    ]
    warnings = state.get("warnings", []) + state.get("errors", [])
    if warnings:
        lines.append("- **Warnings:**")
        lines += [f"  - {w}" for w in warnings]
    return probs, "\n".join(lines), state.get("report", "")


def build_ui():
    examples = sorted(str(p) for p in EXAMPLES_DIR.glob("*.png"))[:12] if EXAMPLES_DIR.exists() else []

    with gr.Blocks(title="Animal Explorer") as demo:
        gr.Markdown(
            "# 🐾 Animal Explorer\n"
            "Upload an animal photo. A fine-tuned **ResNet18** classifies it, **ChromaDB** retrieves "
            "passages from the knowledge base and a **LangGraph** agent writes a grounded report.  \n"
            "Classes: Butterfly, Cat, Chicken, Cow, Dog, Elephant, Horse, Sheep, Spider, Squirrel."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Animal image", height=320)
                conf = gr.Slider(0.0, 1.0, value=CONFIDENCE_THRESHOLD, step=0.01,
                                 label="Confidence threshold (below → uncertain)")
                evid = gr.Slider(0.0, 1.0, value=EVIDENCE_THRESHOLD, step=0.01,
                                 label="Evidence similarity threshold (higher → stricter)")
                topk = gr.Slider(1, 10, value=TOP_K, step=1, label="Top-k passages")
                btn = gr.Button("Analyze", variant="primary")
                if examples:
                    gr.Examples(examples=examples, inputs=image, label="Test-set examples")
            with gr.Column(scale=1):
                label = gr.Label(num_top_classes=3, label="Top predictions")
                summary = gr.Markdown()
        report = gr.Markdown(label="Report")

        btn.click(analyze, inputs=[image, conf, evid, topk], outputs=[label, summary, report])
    return demo


if __name__ == "__main__":
    warm_up()
    build_ui().launch()
