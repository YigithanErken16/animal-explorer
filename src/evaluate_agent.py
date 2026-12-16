"""Gorev 8: LangGraph uygulamasinin uctan uca degerlendirmesi.

Kullanim:
    python src/evaluate_agent.py

Uc grup calistirilir (hepsi test kumesinden, seed 42):
    1. random    : her siniftan 3 goruntu (30 goruntu) -> tarafsiz orneklem
    2. hard      : test_predictions.csv'deki en dusuk guvenli 3 + en emin ama yanlis 2 goruntu
    3. evidence  : 1 Elephant goruntusu, iki yuksek kanit esigiyle (0.68 -> yedek arama, 0.80 -> kanit yok)

Ciktilar (results/agent_evaluation/):
    agent_eval_results.csv   -> her calisma icin tahmin, durum, akis, kalite olculeri, sure
    summary.json / summary.md
    reports/                 -> her calismanin raporu
    results/sample_reports/  -> secilen ornek raporlar (Gorev 7)
"""
import json
import random
import shutil
import statistics
import time
from collections import defaultdict

import pandas as pd
from dotenv import load_dotenv

from utils import DATA_DIR, RESULTS_DIR, ROOT_DIR, SEED, set_seed

load_dotenv(ROOT_DIR / ".env")

from agent import (CONFIDENCE_THRESHOLD, EVIDENCE_THRESHOLD, MAX_RETRIEVAL_ATTEMPTS,  # noqa: E402
                   REPORT_SECTIONS, compile_app, run_agent)
from main import save_test_image  # noqa: E402

OUT_DIR = RESULTS_DIR / "agent_evaluation"
REPORTS_OUT = OUT_DIR / "reports"
SAMPLE_DIR = RESULTS_DIR / "sample_reports"
PER_CLASS = 3


def select_images():
    """(grup, indeks, gercek etiket, ayarlar) listesi dondurur."""
    with open(DATA_DIR / "split_indices.json", encoding="utf-8") as f:
        split = json.load(f)
    info = pd.read_csv(DATA_DIR / "split_info.csv")
    test = info[info["split"] == "test"]
    rng = random.Random(SEED)

    runs = []
    for label in split["class_names"]:
        idxs = sorted(test[test["label_name"] == label]["index"].tolist())
        for i in rng.sample(idxs, PER_CLASS):
            runs.append(("random", i, label, {}))

    pred_path = RESULTS_DIR / "test_predictions.csv"
    if pred_path.exists():
        preds = pd.read_csv(pred_path)
        low = preds.nsmallest(3, "confidence")
        wrong = preds[~preds["correct"]].nlargest(2, "confidence")
        already = {i for _, i, _, _ in runs}
        for _, r in pd.concat([low, wrong]).iterrows():
            if int(r["index"]) not in already:          # ayni goruntu iki kez sayilmasin
                runs.append(("hard", int(r["index"]), r["true_label"], {}))
                already.add(int(r["index"]))
    else:
        print("UYARI: results/test_predictions.csv yok, 'hard' grubu atlandi (once evaluate.py).")

    # Kanit testleri: rastgele gruptaki ilk Elephant goruntusu, kontrollu olarak yuksek esiklerle.
    # (Adim 3'e gore Elephant'ta 0.68 esiginde genel sorgu yetersiz, konu bazli yedek arama yeterli.)
    ev_idx = next(i for g, i, label, _ in runs if g == "random" and label == "Elephant")
    for thr in (0.68, 0.80):
        runs.append(("evidence", ev_idx, "Elephant", {"evidence_threshold": thr}))
    return runs


def expected_path(state):
    """State'e gore akisin gecmesi gereken dugum sirasini kurar."""
    path = ["classify_image", "check_prediction"]
    if state.get("predicted_class") is None:
        return path + ["generate_report", "finish"]
    if state["confidence"] < state.get("confidence_threshold", CONFIDENCE_THRESHOLD):
        path.append("handle_uncertain")
    path += ["retrieve_information", "check_evidence"] * state.get("retrieval_attempts", 0)
    return path + ["generate_report", "finish"]


def check_transitions(state):
    """Akis kurallarini dogrular: dogru dal, sinirli deneme, tutarli kanit karari."""
    ok = state["node_history"] == expected_path(state)
    attempts = state.get("retrieval_attempts", 0)
    n_insufficient = sum("Insufficient evidence" in w for w in state.get("warnings", []))
    if state.get("evidence_status") == "sufficient":
        ok &= n_insufficient == attempts - 1          # son deneme hariç hepsi yetersizdi
    elif state.get("evidence_status") == "insufficient":
        ok &= n_insufficient == attempts and attempts == MAX_RETRIEVAL_ATTEMPTS
    ok &= attempts <= MAX_RETRIEVAL_ATTEMPTS
    return bool(ok)


def report_completeness(state):
    """6 rapor bolumunden kacinin bir pasajla dolduruldugu."""
    topics = {d["topic"] for d in state.get("relevant_docs", [])}
    filled = sum(any(t in topics for t in ts) for _, ts in REPORT_SECTIONS)
    return filled / len(REPORT_SECTIONS)


def main():
    set_seed(SEED)
    REPORTS_OUT.mkdir(parents=True, exist_ok=True)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    runs = select_images()
    print(f"{len(runs)} calisma: " + ", ".join(
        f"{g}={sum(r[0] == g for r in runs)}" for g in ("random", "hard", "evidence")))

    app = compile_app()
    rows = []
    for n, (group, idx, true_label, kw) in enumerate(runs, 1):
        img = save_test_image(idx)
        t0 = time.time()
        state = run_agent(app, img, run_name=f"eval:{group}:{img.stem}", tags=["eval", group], **kw)
        wall = time.time() - t0
        pred = state.get("predicted_class")
        rel = state.get("relevant_docs", [])
        name = f"{group}_{img.stem}" + (f"_ev{kw['evidence_threshold']}" if kw else "")
        (REPORTS_OUT / f"{name}.md").write_text(state["report"], encoding="utf-8")
        row = {
            "run": name,
            "group": group,
            "index": idx,
            "true_label": true_label,
            "pred_label": pred,
            "confidence": state.get("confidence"),
            "correct": pred == true_label,
            "prediction_status": state.get("prediction_status"),
            "evidence_threshold": kw.get("evidence_threshold", EVIDENCE_THRESHOLD),
            "evidence_status": state.get("evidence_status"),
            "retrieval_attempts": state.get("retrieval_attempts"),
            "n_relevant_docs": len(rel),
            # Getirilen pasajlarin GERCEK hayvana ait olma orani (siniflandirma hatasi -> 0)
            "retrieval_relevance_true": (sum(d["animal_label"] == true_label for d in rel) / len(rel))
            if rel else 0.0,
            "mean_similarity": round(statistics.mean(d["similarity"] for d in rel), 4) if rel else None,
            "report_completeness": round(report_completeness(state), 3),
            "transitions_ok": check_transitions(state),
            "path": " -> ".join(state["node_history"]),
            "status": state.get("status"),
            "time_s": round(wall, 3),
        }
        rows.append(row)
        print(f"[{n:>2}/{len(runs)}] {name:<45} pred={pred} ({row['confidence']:.2f}) "
              f"{'OK ' if row['correct'] else 'ERR'} | {row['prediction_status']:<9} | "
              f"{row['evidence_status']:<12} | akis {'OK' if row['transitions_ok'] else 'HATA'} | {wall:.2f}s")

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "agent_eval_results.csv", index=False)
    summary = summarize(df)
    with open(OUT_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    (OUT_DIR / "summary.md").write_text(to_markdown(summary, df), encoding="utf-8")
    pick_samples(df)
    print("\n" + to_markdown(summary, df))
    print(f"Kaydedildi: {OUT_DIR}")


def summarize(df):
    r = df[df["group"] == "random"]
    allc = df[df["group"] != "evidence"]          # siniflandirma olcumleri: kanit testleri tekrar sayilmaz
    wrong, right = allc[~allc["correct"]], allc[allc["correct"]]
    times = df["time_s"].tolist()
    return {
        "n_runs": len(df),
        "n_random": len(r),
        "classes_covered_random": int(r["true_label"].nunique()),
        "classification_accuracy_random": round(r["correct"].mean(), 4),
        "classification_accuracy_random_plus_hard": round(allc["correct"].mean(), 4),
        "retrieval_relevance_true_label_random": round(r["retrieval_relevance_true"].mean(), 4),
        "retrieval_relevance_true_label_all": round(allc["retrieval_relevance_true"].mean(), 4),
        "report_completeness_random": round(r["report_completeness"].mean(), 4),
        "transitions_correct": f"{int(df['transitions_ok'].sum())}/{len(df)}",
        "low_conf_flagged_among_wrong": f"{int((wrong['prediction_status'] == 'uncertain').sum())}/{len(wrong)}",
        "low_conf_flagged_among_correct": f"{int((right['prediction_status'] == 'uncertain').sum())}/{len(right)}",
        "evidence_tests": df[df["group"] == "evidence"][
            ["run", "evidence_threshold", "retrieval_attempts", "evidence_status", "n_relevant_docs"]
        ].to_dict("records"),
        "time_first_run_s": times[0],
        "time_mean_s_excl_first": round(statistics.mean(times[1:]), 3) if len(times) > 1 else None,
        "time_median_s_excl_first": round(statistics.median(times[1:]), 3) if len(times) > 1 else None,
    }


def to_markdown(s, df):
    lines = ["# End-to-End Agent Evaluation", "",
             "| Metric | Value |", "|---|---|"]
    for k, v in s.items():
        if k != "evidence_tests":
            lines.append(f"| {k} | {v} |")
    lines += ["", "## Evidence tests", "", "| Run | Threshold | Attempts | Evidence | Relevant docs |",
              "|---|---|---|---|---|"]
    for e in s["evidence_tests"]:
        lines.append(f"| {e['run']} | {e['evidence_threshold']} | {e['retrieval_attempts']} | "
                     f"{e['evidence_status']} | {e['n_relevant_docs']} |")
    errs = df[(~df["correct"]) & (df["group"] != "evidence")]
    lines += ["", "## Misclassifications", "", "| Run | True | Predicted | Confidence | Flagged uncertain |",
              "|---|---|---|---|---|"]
    for _, r in errs.iterrows():
        lines.append(f"| {r['run']} | {r['true_label']} | {r['pred_label']} | {r['confidence']:.3f} | "
                     f"{r['prediction_status'] == 'uncertain'} |")
    return "\n".join(lines) + "\n"


def pick_samples(df):
    """Gorev 7 icin farkli durumlari gosteren ornek raporlari sample_reports'a kopyalar."""
    picks = []
    ok = df[(df["group"] == "random") & df["correct"] & (df["prediction_status"] == "confident")]
    seen = set()
    for _, r in ok.iterrows():          # farkli siniflardan 3 basarili rapor
        if r["true_label"] not in seen:
            picks.append(("success", r)); seen.add(r["true_label"])
        if len(seen) == 3:
            break
    hard = df[df["group"] == "hard"]
    for cond, tag in (((~hard["correct"]) & (hard["prediction_status"] == "uncertain"), "uncertain_wrong"),
                      ((hard["correct"]) & (hard["prediction_status"] == "uncertain"), "uncertain_correct"),
                      ((~hard["correct"]) & (hard["prediction_status"] == "confident"), "confident_wrong")):
        sel = hard[cond]
        if len(sel):
            picks.append((tag, sel.iloc[0]))
    ev = df[df["group"] == "evidence"]
    for _, r in ev.iterrows():
        if r["evidence_status"] == "insufficient":
            tag = "missing_evidence"
        elif r["retrieval_attempts"] > 1:
            tag = "fallback_recovered"
        else:
            tag = "evidence_test_sufficient"
        picks.append((tag, r))

    for n, (tag, r) in enumerate(picks, 1):
        shutil.copy(REPORTS_OUT / f"{r['run']}.md", SAMPLE_DIR / f"{n:02d}_{tag}_{r['true_label']}.md")
    print(f"\n{len(picks)} ornek rapor kopyalandi: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
