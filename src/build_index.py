import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "knowledge_base.jsonl"
INDEX_DIR = BASE_DIR / "index" / "chroma_db"

COLLECTION_NAME = "research_resources"


def load_records():
    records = []

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

    return records


def record_to_text(record):
    return f"""
Title: {record.get("title", "")}
Type: {record.get("type", "")}
Task: {record.get("task", "")}
Domain: {record.get("domain", "")}
Modality: {record.get("modality", "")}
Framework: {record.get("framework", "")}
Input type: {record.get("input_type", "")}
Output type: {record.get("output_type", "")}
Has requirements: {record.get("has_requirements", "")}
Has weights: {record.get("has_weights", "")}
Verified status: {record.get("verified_status", "")}
Summary: {record.get("summary", "")}
Repo URL: {record.get("repo_url", "")}
""".strip()


def clean_metadata(record):
    metadata = {}

    for key, value in record.items():
        if isinstance(value, (str, int, float, bool)):
            metadata[key] = value
        elif value is None:
            metadata[key] = ""
        else:
            metadata[key] = str(value)

    return metadata


def main():
    records = load_records()

    print(f"Loaded {len(records)} records")

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    documents = [record_to_text(record) for record in records]
    ids = [record["id"] for record in records]
    metadatas = [clean_metadata(record) for record in records]

    embeddings = embedder.encode(
        documents,
        normalize_embeddings=True
    ).tolist()

    client = chromadb.PersistentClient(path=str(INDEX_DIR))

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    print(f"Index created at: {INDEX_DIR}")


if __name__ == "__main__":
    main()