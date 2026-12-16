"""Uygulamanin giris noktasi: bir goruntu ver, ajan raporu uretsin.

Kullanim:
    python src/main.py --image yol/fil.jpg
    python src/main.py --test-index 123            # test kumesinden bir goruntu
    python src/main.py --random-test 5             # test kumesinden rastgele 5 goruntu (seed 42)
    python src/main.py --export-graph              # sadece diyagrami kaydet

Ek ayarlar:
    --confidence-threshold 0.7   --evidence-threshold 0.45   --top-k 6

Ciktilar:
    results/sample_reports/<isim>_report.md    -> okunabilir rapor
    results/sample_reports/<isim>_state.json   -> son durum (tahmin, kanit, akis, sureler)
    results/langgraph_workflow.mmd / .png      -> graf diyagrami
"""
import argparse
import json
import random
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

from utils import DATA_DIR, RESULTS_DIR, ROOT_DIR, SEED

load_dotenv(ROOT_DIR / ".env")  # LangSmith ayarlari (varsa)

from agent import (CONFIDENCE_THRESHOLD, EVIDENCE_THRESHOLD, TOP_K,  # noqa: E402
                   compile_app, export_diagram, run_agent)

REPORTS_DIR = RESULTS_DIR / "sample_reports"
TEST_IMAGES_DIR = RESULTS_DIR / "test_images"


@lru_cache(maxsize=1)
def _dataset_and_split():
    """Veri setini ve split bilgisini bir kez yukler (coklu goruntude tekrar yuklenmez)."""
    from datasets import load_dataset

    from data import load_split
    split = load_split()
    return load_dataset(split["dataset"], split="train"), split, frozenset(split["test"])


def save_test_image(index: int) -> Path:
    """Test kumesindeki bir goruntuyu diske kaydeder (ajan dosya yolu ile calisir)."""
    ds, split, test_set = _dataset_and_split()
    if index not in test_set:
        raise ValueError(f"{index} test kumesinde degil. Sadece test indeksleri kullanilmali.")
    item = ds[index]
    label = split["class_names"][item[split["label_column"]]]
    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    path = TEST_IMAGES_DIR / f"test_{index}_{label}.png"
    if not path.exists():
        item[split["image_column"]].convert("RGB").save(path)  # PNG: kayipsiz, pikseller degismez
    return path


def run_one(app, image_path: Path, args, tag=None):
    tags = ["cli"] + ([tag] if tag else [])
    state = run_agent(app, image_path, args.confidence_threshold, args.evidence_threshold,
                      args.top_k, run_name=f"animal_explorer:{image_path.stem}", tags=tags)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    # Etiket varsa dosya adina eklenir: ayni goruntunun farkli calismalari birbirinin uzerine yazmaz
    stem = f"{image_path.stem}_{tag}" if tag else image_path.stem
    (REPORTS_DIR / f"{stem}_report.md").write_text(state["report"], encoding="utf-8")
    keep = ["image_path", "predicted_class", "confidence", "top_predictions", "prediction_status",
            "retrieval_attempts", "retrieval_mode", "retrieval_queries", "evidence_status",
            "relevant_docs", "warnings", "errors", "node_history", "timings", "status",
            "total_time_s"]
    with open(REPORTS_DIR / f"{stem}_state.json", "w", encoding="utf-8") as f:
        json.dump({k: state.get(k) for k in keep}, f, indent=2, ensure_ascii=False)

    print("=" * 70)
    print(state["report"])
    print(f"Durum: {state['status']} | Akis: {' -> '.join(state['node_history'])} | "
          f"Sure: {state['total_time_s']}s")
    print(f"Kaydedildi: {REPORTS_DIR / (stem + '_report.md')}")
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=str, help="Goruntu dosyasi yolu")
    ap.add_argument("--test-index", type=int, nargs="+", help="Test kumesinden indeks(ler)")
    ap.add_argument("--random-test", type=int, help="Test kumesinden rastgele N goruntu")
    ap.add_argument("--export-graph", action="store_true", help="Graf diyagramini kaydet")
    ap.add_argument("--confidence-threshold", type=float, default=CONFIDENCE_THRESHOLD)
    ap.add_argument("--evidence-threshold", type=float, default=EVIDENCE_THRESHOLD)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--tag", type=str, default=None, help="LangSmith etiketi (ornek: success)")
    args = ap.parse_args()

    app = compile_app()
    if args.export_graph:
        for p in export_diagram(app):
            print(f"Diyagram kaydedildi: {p}")

    images = []
    if args.image:
        images.append(Path(args.image))
    if args.test_index:
        images += [save_test_image(i) for i in args.test_index]
    if args.random_test:
        with open(DATA_DIR / "split_indices.json", encoding="utf-8") as f:
            test_idx = json.load(f)["test"]
        rng = random.Random(SEED)
        images += [save_test_image(i) for i in rng.sample(test_idx, args.random_test)]

    if not images and not args.export_graph:
        ap.print_help()
        return
    for img in images:
        run_one(app, img, args, tag=args.tag)


if __name__ == "__main__":
    main()
