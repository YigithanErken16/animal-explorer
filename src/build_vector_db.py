"""Gorev 3: Bilgi tabanindan kalici bir ChromaDB koleksiyonu olusturur.

Kullanim:
    python src/build_vector_db.py

Kaynak: knowledge_base/animal_explorer_knowledge_base.jsonl (60 pasaj, 10 hayvan x 6 konu)
Embedding: sentence-transformers/all-MiniLM-L6-v2 (acik kaynak, yerelde calisir)
Cikti: chroma_db/ klasoru (yeniden olusturmadan tekrar yuklenebilir)
"""
import json

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from utils import KB_DIR, ROOT_DIR

KB_PATH = KB_DIR / "animal_explorer_knowledge_base.jsonl"
CHROMA_DIR = ROOT_DIR / "chroma_db"
COLLECTION_NAME = "animal_knowledge"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_embedding_function():
    return SentenceTransformerEmbeddingFunction(model_name=EMBEDDING_MODEL)


def load_records(path=KB_PATH):
    """JSONL dosyasini okur; her satir bir pasaj kaydi."""
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main():
    records = load_records()
    print(f"{len(records)} kayit okundu: {KB_PATH.name}")

    ids, documents, metadatas = [], [], []
    for r in records:
        ids.append(r["record_id"])
        documents.append(r["text"])
        # ChromaDB metadata degerleri str/int/float/bool olmali -> listeyi metne ceviriyoruz
        metadatas.append({
            "record_id": r["record_id"],
            "animal_label": r["animal_label"],
            "topic": r["topic"],
            "classification": r.get("classification", ""),
            "scope_note": r.get("scope_note", ""),
            "sources": "; ".join(r.get("sources", [])),
            "source_document": r.get("source_document", ""),
        })
    assert len(set(ids)) == len(ids), "Tekrarlanan record_id var!"

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Her calistirmada temiz kurulum: eski koleksiyon varsa silinir (tekrar eden kayit olmaz)
    if COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function(),
        metadata={"hnsw:space": "cosine", "embedding_model": EMBEDDING_MODEL},
    )
    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    print(f"Koleksiyon '{COLLECTION_NAME}' olusturuldu: {collection.count()} pasaj")
    print(f"Kayit yeri: {CHROMA_DIR}")
    animals = sorted({m["animal_label"] for m in metadatas})
    topics = sorted({m["topic"] for m in metadatas})
    print(f"Hayvanlar ({len(animals)}): {', '.join(animals)}")
    print(f"Konular ({len(topics)}): {', '.join(topics)}")


if __name__ == "__main__":
    main()
