import argparse
import json
from pathlib import Path

from Orchestrartor.rag.src.ingest_pdf import summarize_pdf_record
from Orchestrartor.rag.src.ingest_github import make_repo_record


def append_record(record, out_path):
    with open(out_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--pdf", default=None, help="Path to paper PDF")
    parser.add_argument("--repo_url", default=None, help="GitHub repo URL")
    parser.add_argument("--model_url", default="", help="Optional Hugging Face/model URL")
    parser.add_argument("--out", default="data/knowledge_base.jsonl")
    parser.add_argument(
        "--auto_ingest_repo_from_pdf",
        action="store_true",
        help="If PDF contains a GitHub link, also verify and ingest that repo."
    )

    args = parser.parse_args()
    out_path = Path(args.out)

    repo_url = args.repo_url

    if args.pdf:
        paper_record = summarize_pdf_record(args.pdf)

        if args.repo_url:
            paper_record["repo_url"] = args.repo_url

        if args.model_url:
            paper_record["model_url"] = args.model_url

        append_record(paper_record, out_path)

        print("Added paper record:")
        print(json.dumps(paper_record, indent=2))

        if not repo_url and args.auto_ingest_repo_from_pdf:
            # links = paper_record.get("github_links_found", [])
            # if links:
            #     repo_url = links[0]
            #     print(f"Auto-detected repo from PDF: {repo_url}")

            repo_url = paper_record.get("repo_url", "")

            if repo_url:
                print(f"Auto-detected verified repo from PDF: {repo_url}")
            else:
                print("No verified GitHub repo found in PDF.")

    if repo_url:
        repo_record = make_repo_record(repo_url)

        if args.pdf:
            repo_record["paper_path"] = args.pdf

        if args.model_url:
            repo_record["model_url"] = args.model_url

        append_record(repo_record, out_path)

        print("Added verified repo record:")
        print(json.dumps(repo_record, indent=2))

    if not args.pdf and not repo_url:
        raise ValueError("Please provide --pdf or --repo_url")


if __name__ == "__main__":
    main()