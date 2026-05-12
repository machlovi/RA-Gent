import json
from pathlib import Path


KB_PATH = Path("data/knowledge_base.jsonl")


def main():
    seen = {}
    records = []

    with open(KB_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)
            key = record.get("repo_url") or record.get("paper_path") or record.get("id")

            seen[key] = record

    records = list(seen.values())

    with open(KB_PATH, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"Deduplicated KB. Final records: {len(records)}")


if __name__ == "__main__":
    main()