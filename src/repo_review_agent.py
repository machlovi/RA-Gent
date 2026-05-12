import json
from openai import OpenAI

from Orchestrartor.rag.src.repo_inspector import inspect_repo


client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key="not-needed",
)


def make_compact_report(repo_report: dict):
    """
    Keep only the useful fields for LLM review.
    Avoid sending huge raw README/context into the model.
    """
    return {
        "repo_name": repo_report.get("repo_name"),
        "repo_url": repo_report.get("repo_url"),
        "repo_path": repo_report.get("repo_path"),
        "clone_status": repo_report.get("clone_status"),
        "readme_found": repo_report.get("readme_found"),
        "files_read": repo_report.get("files_read", []),
        "dependency_files": repo_report.get("dependency_files", {}),
        "weights": repo_report.get("weights", {}),
        "commands": repo_report.get("commands", {}),
        "structure": repo_report.get("structure", {}),
        "readiness_score": repo_report.get("readiness_score"),
        "context_preview": repo_report.get("raw_context_preview", "")[:2500],
    }

def review_repo_with_llm(repo_report: dict):
    prompt = f"""
You are a codebase setup review agent.

You are given a GitHub repository inspection report.
Your job is to decide whether this repo is likely runnable and what should happen next.

Repository inspection report:
{json.dumps(repo_report, indent=2)[:6000]}

Please return:

1. Repo readiness summary
2. Detected task/domain
3. Dependency setup method
4. Whether model weights/checkpoints are available
5. Possible inference/demo command
6. Risks or missing information
7. Recommended next action
8. Should this repo be passed to isolated environment setup? Answer yes/no and explain.

Do not invent commands. Only use commands/evidence from the report.
""".strip()

    response = client.chat.completions.create(
        model="local-model",
        messages=[
            {
                "role": "system",
                "content": "You are a careful ML codebase review agent. You do not invent unsupported setup steps."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        max_tokens=500,
        temperature=0.1,
    )

    return response.choices[0].message.content


def run_repo_review(repo_url: str):
    report = inspect_repo(repo_url)
    compact_report = make_compact_report(report)
    review = review_repo_with_llm(compact_report)

    return {
        "repo_report": report,
        "llm_review": review,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_url", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = run_repo_review(args.repo_url)

    print("\nLLM REVIEW:\n")
    print(result["llm_review"])

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nSaved full review to {args.out}")