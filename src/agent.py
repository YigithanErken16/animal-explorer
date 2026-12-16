"""Gorev 4-5: LangGraph ajani.

Akis:
    START -> classify_image -> check_prediction
        check_prediction --(confident)--> retrieve_information
        check_prediction --(uncertain)--> handle_uncertain -> retrieve_information
        check_prediction --(error)------> generate_report
    retrieve_information -> check_evidence
        check_evidence --(sufficient)--------------------> generate_report
        check_evidence --(insufficient, deneme hakki var)-> retrieve_information (yedek arama)
        check_evidence --(insufficient, hak bitti)-------> generate_report
    generate_report -> finish -> END

Dongu sinirli: retrieve_information en fazla MAX_RETRIEVAL_ATTEMPTS kez calisir.
LangSmith: .env icinde LANGSMITH_TRACING=true ve LANGSMITH_API_KEY varsa her calisma otomatik izlenir.
"""
import operator
import time
from typing import Annotated, Any, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from utils import RESULTS_DIR

# ---------------------------------------------------------------------------
# Ayarlar
# ---------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.70   # bunun altindaki tahminler "belirsiz"
EVIDENCE_THRESHOLD = 0.45     # bunun altindaki benzerlikler "alakasiz" sayilir
MIN_RELEVANT_DOCS = 3         # yeterli kanit icin en az bu kadar alakali pasaj
TOP_K = 6
MAX_RETRIEVAL_ATTEMPTS = 2    # 1: filtreli genel sorgu, 2: konu bazli yedek arama

# Rapor bolumleri -> bilgi tabanindaki konu basliklari
REPORT_SECTIONS = [
    ("General description", ("Identification",)),
    ("Habitat", ("Habitat and distribution",)),
    ("Diet", ("Diet and feeding",)),
    ("Behavior", ("Behavior and adaptations", "Behavior and communication")),
    ("Life cycle", ("Life cycle and reproduction",)),
    ("Interesting facts", ("Ecological role and interesting facts",)),
]
FALLBACK_TOPIC_QUERIES = [
    "physical identification and appearance",
    "habitat and distribution",
    "diet and feeding",
    "behavior",
    "life cycle and reproduction",
    "ecological role and interesting facts",
]


# ---------------------------------------------------------------------------
# Paylasilan durum (state)
# ---------------------------------------------------------------------------
class AgentState(TypedDict, total=False):
    # Girdi ve ayarlar
    image_path: str
    confidence_threshold: float
    evidence_threshold: float
    top_k: int
    # Siniflandirma
    predicted_class: Optional[str]
    confidence: float
    top_predictions: list
    prediction_status: str          # confident | uncertain | error
    # Bilgi cekme
    retrieval_attempts: int
    retrieval_mode: str             # filtered_general | topic_fallback
    retrieval_queries: list
    retrieved_docs: list
    relevant_docs: list
    evidence_status: str            # sufficient | insufficient
    # Cikti
    report: str
    status: str                     # completed | completed_with_warnings | failed
    # Birikimli alanlar (her dugum ekleme yapar)
    warnings: Annotated[list, operator.add]
    errors: Annotated[list, operator.add]
    node_history: Annotated[list, operator.add]
    timings: Annotated[list, operator.add]
    start_time: float
    total_time_s: float


def _timed(name, start):
    return {"node": name, "seconds": round(time.time() - start, 4)}


# ---------------------------------------------------------------------------
# Dugumler
# ---------------------------------------------------------------------------
def classify_image(state: AgentState) -> dict:
    t0 = time.time()
    from classify import classify  # model sadece gerektiginde yuklenir
    try:
        res = classify(state["image_path"])
        return {
            "predicted_class": res["label"],
            "confidence": res["confidence"],
            "top_predictions": res["top_k"],
            "node_history": ["classify_image"],
            "timings": [_timed("classify_image", t0)],
        }
    except Exception as e:  # dosya yok, bozuk goruntu vb.
        return {
            "predicted_class": None,
            "confidence": 0.0,
            "top_predictions": [],
            "errors": [f"classify_image: {type(e).__name__}: {e}"],
            "node_history": ["classify_image"],
            "timings": [_timed("classify_image", t0)],
        }


def check_prediction(state: AgentState) -> dict:
    t0 = time.time()
    threshold = state.get("confidence_threshold", CONFIDENCE_THRESHOLD)
    if state.get("predicted_class") is None:
        status = "error"
    elif state["confidence"] >= threshold:
        status = "confident"
    else:
        status = "uncertain"
    return {"prediction_status": status, "node_history": ["check_prediction"],
            "timings": [_timed("check_prediction", t0)]}


def route_after_prediction(state: AgentState) -> str:
    return state["prediction_status"]


def handle_uncertain(state: AgentState) -> dict:
    """Dusuk guvenli tahmini acikca isaretler; rapor yine uretilir ama guvenilir sunulmaz."""
    t0 = time.time()
    alts = ", ".join(f"{n} ({c:.1%})" for n, c in state.get("top_predictions", []))
    threshold = state.get("confidence_threshold", CONFIDENCE_THRESHOLD)
    msg = (f"Low classification confidence: {state['confidence']:.1%} is below the "
           f"{threshold:.0%} threshold. The identification may be wrong. "
           f"Top candidates: {alts}.")
    return {"warnings": [msg], "node_history": ["handle_uncertain"],
            "timings": [_timed("handle_uncertain", t0)]}


def retrieve_information(state: AgentState) -> dict:
    t0 = time.time()
    from retrieve import build_query, retrieve
    attempt = state.get("retrieval_attempts", 0) + 1
    animal = state["predicted_class"]
    k = state.get("top_k", TOP_K)
    try:
        if attempt == 1:
            # 1. deneme: hayvana filtreli, tum rapor konularini iceren genel sorgu
            mode = "filtered_general"
            queries = [build_query(animal)]
            docs = retrieve(animal, k=k, filter_by_animal=True, query=queries[0])
        else:
            # Yedek: her rapor konusu icin ayri, daha dar sorgu (filtresiz, sonra hayvana gore ayiklanir)
            mode = "topic_fallback"
            queries = [f"{animal} {t}" for t in FALLBACK_TOPIC_QUERIES]
            # Ayni pasaj birden fazla sorguda gelebilir: en yuksek benzerligi olan tutulur
            best = {}
            for q in queries:
                for d in retrieve(animal, k=2, filter_by_animal=False, query=q):
                    if d["record_id"] not in best or d["similarity"] > best[d["record_id"]]["similarity"]:
                        best[d["record_id"]] = {**d, "query": q}
            docs = sorted(best.values(), key=lambda d: d["similarity"], reverse=True)
        update = {"retrieved_docs": docs}
        errors = []
    except Exception as e:
        mode, queries, update = ("filtered_general" if attempt == 1 else "topic_fallback"), [], {"retrieved_docs": []}
        errors = [f"retrieve_information (attempt {attempt}): {type(e).__name__}: {e}"]

    return {
        **update,
        "retrieval_attempts": attempt,
        "retrieval_mode": mode,
        "retrieval_queries": queries,
        "errors": errors,
        "node_history": ["retrieve_information"],
        "timings": [_timed(f"retrieve_information#{attempt}", t0)],
    }


def check_evidence(state: AgentState) -> dict:
    t0 = time.time()
    threshold = state.get("evidence_threshold", EVIDENCE_THRESHOLD)
    animal = state["predicted_class"]
    relevant = [d for d in state.get("retrieved_docs", [])
                if d["animal_label"] == animal and d["similarity"] >= threshold]
    relevant.sort(key=lambda d: d["similarity"], reverse=True)
    sufficient = len(relevant) >= MIN_RELEVANT_DOCS
    warnings = []
    if not sufficient:
        warnings.append(
            f"Insufficient evidence after attempt {state['retrieval_attempts']} "
            f"({state['retrieval_mode']}): {len(relevant)} relevant passage(s) with "
            f"similarity >= {threshold:.2f}, at least {MIN_RELEVANT_DOCS} required.")
    return {
        "relevant_docs": relevant,
        "evidence_status": "sufficient" if sufficient else "insufficient",
        "warnings": warnings,
        "node_history": ["check_evidence"],
        "timings": [_timed("check_evidence", t0)],
    }


def route_after_evidence(state: AgentState) -> str:
    if state["evidence_status"] == "sufficient":
        return "sufficient"
    if state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS:
        return "retry"
    return "give_up"


def _strip_label(text: str, animal: str) -> str:
    """Pasajlarin basindaki 'Elephant. ' onekini kaldirir."""
    prefix = f"{animal}. "
    return text[len(prefix):] if text.startswith(prefix) else text


def generate_report(state: AgentState) -> dict:
    """Python sablonuyla rapor uretir. Sadece getirilen pasajlardaki bilgiyi kullanir."""
    t0 = time.time()
    animal = state.get("predicted_class")
    pred_status = state.get("prediction_status", "error")
    evidence_status = state.get("evidence_status", "not_run")
    docs = state.get("relevant_docs", [])
    by_topic = {d["topic"]: d for d in docs}
    lines = ["# Animal Explorer Report", ""]

    if pred_status == "uncertain":
        lines += ["> **Warning:** The classification confidence is low. "
                  "Treat the identification and the information below as unreliable.", ""]

    # 1. Kimlik
    lines += ["## Animal Identification", ""]
    if animal is None:
        lines += ["- **Predicted animal:** not available (classification failed)", ""]
    else:
        lines += [f"- **Predicted animal:** {animal}",
                  f"- **Classification confidence:** {state['confidence']:.1%}"]
        if state.get("top_predictions"):
            alts = ", ".join(f"{n} ({c:.1%})" for n, c in state["top_predictions"])
            lines.append(f"- **Top predictions:** {alts}")
        lines.append("")

    # 2. Bilgi
    lines += ["## Retrieved Animal Information", ""]
    if animal is None:
        lines += ["No information could be retrieved because the image was not classified.", ""]
    elif evidence_status != "sufficient":
        lines += ["**Sufficient evidence was not available in the knowledge base for a reliable "
                  "report.** Only the passages that passed the relevance check are shown below.", ""]
    used_ids = []
    if animal is not None:
        for title, topics in REPORT_SECTIONS:
            doc = next((by_topic[t] for t in topics if t in by_topic), None)
            lines.append(f"### {title}")
            if doc:
                lines.append(f"{_strip_label(doc['text'], animal)} [{doc['record_id']}]")
                used_ids.append(doc["record_id"])
            else:
                lines.append("_No relevant passage retrieved for this topic._")
            lines.append("")

    # 3. Kanit
    lines += ["## Evidence", ""]
    if docs:
        lines += ["| Record ID | Topic | Similarity | Sources |", "|---|---|---|---|"]
        for d in docs:
            lines.append(f"| {d['record_id']} | {d['topic']} | {d['similarity']:.3f} | {d['sources']} |")
        lines += ["", "Knowledge base: Animal Explorer Knowledge Base v1.0 (provided with the assignment)."]
    else:
        lines.append("No knowledge base passages were used.")
    lines.append("")

    # 4. Sistem bilgisi
    lines += ["## System Information", "",
              f"- **Classification status:** {pred_status}",
              f"- **Retrieval status:** {evidence_status}"
              + (f" (attempts: {state.get('retrieval_attempts', 0)}, last mode: {state.get('retrieval_mode')})"
                 if state.get("retrieval_attempts") else ""),
              f"- **Workflow path:** {' -> '.join(state.get('node_history', []) + ['generate_report', 'finish'])}"]
    warnings = state.get("warnings", []) + [f"ERROR: {e}" for e in state.get("errors", [])]
    lines.append("- **Warnings:** " + ("none" if not warnings else ""))
    for w in warnings:
        lines.append(f"  - {w}")
    lines.append("")

    return {"report": "\n".join(lines), "node_history": ["generate_report"],
            "timings": [_timed("generate_report", t0)]}


def finish(state: AgentState) -> dict:
    if state.get("predicted_class") is None:
        status = "failed"
    elif state.get("warnings") or state.get("errors"):
        status = "completed_with_warnings"
    else:
        status = "completed"
    total = round(time.time() - state.get("start_time", time.time()), 3)
    return {"status": status, "total_time_s": total, "node_history": ["finish"]}


# ---------------------------------------------------------------------------
# Graf kurulumu ve derleme (Gorev 5)
# ---------------------------------------------------------------------------
def build_graph():
    g = StateGraph(AgentState)
    g.add_node("classify_image", classify_image)
    g.add_node("check_prediction", check_prediction)
    g.add_node("handle_uncertain", handle_uncertain)
    g.add_node("retrieve_information", retrieve_information)
    g.add_node("check_evidence", check_evidence)
    g.add_node("generate_report", generate_report)
    g.add_node("finish", finish)

    g.add_edge(START, "classify_image")
    g.add_edge("classify_image", "check_prediction")
    g.add_conditional_edges("check_prediction", route_after_prediction, {
        "confident": "retrieve_information",
        "uncertain": "handle_uncertain",
        "error": "generate_report",
    })
    g.add_edge("handle_uncertain", "retrieve_information")
    g.add_edge("retrieve_information", "check_evidence")
    g.add_conditional_edges("check_evidence", route_after_evidence, {
        "sufficient": "generate_report",
        "retry": "retrieve_information",
        "give_up": "generate_report",
    })
    g.add_edge("generate_report", "finish")
    g.add_edge("finish", END)
    return g


def compile_app():
    """Derlenmis LangGraph uygulamasi: app = graph.compile()"""
    return build_graph().compile()


def export_diagram(app=None, out_dir=RESULTS_DIR):
    """Graf diyagramini .mmd (her zaman) ve .png (mumkunse) olarak kaydeder."""
    app = app or compile_app()
    out_dir.mkdir(parents=True, exist_ok=True)
    graph = app.get_graph()
    mmd_path = out_dir / "langgraph_workflow.mmd"
    mmd_path.write_text(graph.draw_mermaid(), encoding="utf-8")
    paths = [mmd_path]
    try:
        png = graph.draw_mermaid_png()  # mermaid.ink servisini kullanir (internet gerekir)
        png_path = out_dir / "langgraph_workflow.png"
        png_path.write_bytes(png)
        paths.append(png_path)
    except Exception as e:
        print(f"PNG olusturulamadi ({type(e).__name__}). .mmd dosyasi kaydedildi; "
              f"https://mermaid.live adresinde PNG'ye cevrilebilir.")
    return paths


def run_agent(app, image_path, confidence_threshold=CONFIDENCE_THRESHOLD,
              evidence_threshold=EVIDENCE_THRESHOLD, top_k=TOP_K, run_name=None, tags=None) -> dict:
    """Ajani tek bir goruntu icin calistirir. LangSmith'te gorunecek isim/etiketler config'te."""
    initial: dict[str, Any] = {
        "image_path": str(image_path),
        "confidence_threshold": confidence_threshold,
        "evidence_threshold": evidence_threshold,
        "top_k": top_k,
        "retrieval_attempts": 0,
        "warnings": [], "errors": [], "node_history": [], "timings": [],
        "start_time": time.time(),
    }
    config = {
        "run_name": run_name or "animal_explorer",
        "tags": tags or [],
        "metadata": {"image_path": str(image_path), "confidence_threshold": confidence_threshold,
                     "evidence_threshold": evidence_threshold, "top_k": top_k},
    }
    return app.invoke(initial, config=config)
