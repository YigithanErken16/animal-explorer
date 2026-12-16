"""Gorev 3: ChromaDB uzerinde anlamsal arama.

Ajan bu dosyadaki `retrieve()` fonksiyonunu kullanir: tahmin edilen hayvan etiketini alir,
bir sorgu olusturur ve en alakali top-k pasaji kimlik ve benzerlik skorlariyla dondurur.

Kullanim:
    python src/retrieve.py                          # top-k deneyi (k=3, 6, 10)
    python src/retrieve.py --animal Elephant -k 6   # tek sorgu
    python src/retrieve.py --query "What do spiders eat?" -k 3 --no-filter

Deney ciktilari (results/):
    retrieval_experiment.csv   -> her hayvan / k / filtre icin metrikler
    retrieval_examples.json    -> ornek sorgu sonuclari
"""
import argparse
import json
from functools import lru_cache

import chromadb
import pandas as pd

from build_vector_db import CHROMA_DIR, COLLECTION_NAME, get_embedding_function
from utils import RESULTS_DIR

ANIMALS = ["Butterfly", "Cat", "Chicken", "Cow", "Dog",
           "Elephant", "Horse", "Sheep", "Spider", "Squirrel"]


@lru_cache(maxsize=1)
def get_collection():
    """Kalici koleksiyonu diskten yukler (index yeniden olusturulmaz)."""
    if not CHROMA_DIR.exists():
        raise FileNotFoundError(f"{CHROMA_DIR} yok. Once 'python src/build_vector_db.py' calistirin.")
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return client.get_collection(COLLECTION_NAME, embedding_function=get_embedding_function())


def build_query(animal_label: str) -> str:
    """Tahmin edilen etiketten rapor icin gereken konulari kapsayan bir sorgu kurar."""
    return (f"{animal_label}: general description and physical characteristics, "
            f"habitat, diet, behavior, life cycle, and interesting facts")


def retrieve(animal_label: str = None, k: int = 6, filter_by_animal: bool = True,
             query: str = None):
    """En alakali k pasaji dondurur.

    Args:
        animal_label: Tahmin edilen sinif (ornegin "Elephant").
        k: Kac pasaj getirilecegi.
        filter_by_animal: True ise sadece o hayvana ait pasajlar aranir (metadata filtresi).
        query: Ozel sorgu; verilmezse animal_label'dan otomatik kurulur.

    Returns:
        Liste; her eleman: record_id, animal_label, topic, text, sources, distance, similarity.
        Benzerlik = 1 - kosinus uzakligi (1'e yakin = daha alakali).
    """
    if query is None:
        if not animal_label:
            raise ValueError("animal_label veya query verilmeli")
        query = build_query(animal_label)

    where = {"animal_label": animal_label} if (filter_by_animal and animal_label) else None
    res = get_collection().query(
        query_texts=[query],
        n_results=k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "record_id": meta["record_id"],
            "animal_label": meta["animal_label"],
            "topic": meta["topic"],
            "text": doc,
            "sources": meta.get("sources", ""),
            "distance": round(float(dist), 4),
            "similarity": round(1.0 - float(dist), 4),
        })
    return results


def print_results(results):
    if not results:
        print("  (sonuc yok)")
    for r in results:
        print(f"  [{r['record_id']}] {r['animal_label']:<9} | {r['topic']:<38} | sim {r['similarity']:.3f}")


def run_experiment(k_values=(3, 6, 10)):
    """Her hayvan icin farkli k degerleriyle, filtreli ve filtresiz arama yapar."""
    rows, examples = [], {}
    for k in k_values:
        for use_filter in (False, True):
            for animal in ANIMALS:
                res = retrieve(animal, k=k, filter_by_animal=use_filter)
                correct = sum(r["animal_label"] == animal for r in res)
                rows.append({
                    "k": k,
                    "filter": use_filter,
                    "animal": animal,
                    "n_returned": len(res),
                    # getirilen pasajlardan dogru hayvana ait olanlarin orani
                    "precision": round(correct / max(len(res), 1), 4),
                    "topic_coverage": len({r["topic"] for r in res if r["animal_label"] == animal}) / 6,
                    "mean_similarity": round(sum(r["similarity"] for r in res) / max(len(res), 1), 4),
                    "top1_similarity": res[0]["similarity"] if res else None,
                    "wrong_animals": ", ".join(sorted({r["animal_label"] for r in res
                                                       if r["animal_label"] != animal})),
                })
                if animal == "Elephant":
                    examples[f"k={k}, filter={use_filter}"] = res

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "retrieval_experiment.csv", index=False)

    # Bilgi tabaninda olmayan bir hayvan: eksik kanit (missing evidence) durumu icin ornek
    examples["unknown_animal_Zebra_filter=True"] = retrieve("Zebra", k=3, filter_by_animal=True)
    examples["unknown_animal_Zebra_filter=False"] = retrieve("Zebra", k=3, filter_by_animal=False)
    with open(RESULTS_DIR / "retrieval_examples.json", "w", encoding="utf-8") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)

    summary = df.groupby(["k", "filter"])[["n_returned", "precision", "topic_coverage", "mean_similarity"]].mean()
    print("\n=== Ozet (10 hayvan ortalamasi) ===")
    print(summary.round(3).to_string())

    print("\n=== Filtresiz aramada yanlis hayvan getirilen durumlar ===")
    bad = df[(~df["filter"]) & (df["wrong_animals"] != "")]
    print(bad[["k", "animal", "precision", "wrong_animals"]].to_string(index=False)
          if len(bad) else "  Yok")

    for name, res in examples.items():
        print(f"\n--- {name} ---")
        print_results(res)
    print(f"\nKaydedildi: {RESULTS_DIR / 'retrieval_experiment.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--animal", type=str, default=None)
    ap.add_argument("--query", type=str, default=None)
    ap.add_argument("-k", type=int, default=6)
    ap.add_argument("--no-filter", action="store_true")
    args = ap.parse_args()

    if args.animal is None and args.query is None:
        run_experiment()
        return
    res = retrieve(args.animal, k=args.k, filter_by_animal=not args.no_filter, query=args.query)
    print(f"Sorgu: {args.query or build_query(args.animal)}")
    print_results(res)
    for r in res:
        print(f"\n[{r['record_id']}] {r['topic']}\n{r['text']}\nKaynaklar: {r['sources']}")


if __name__ == "__main__":
    main()
