import json
import re
from pathlib import Path
from git import Repo

from Orchestrartor.rag.src.verify_github import verify_github_repo


BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_REPOS = BASE_DIR / "workspace" / "repos"
WORKSPACE_REPOS.mkdir(parents=True, exist_ok=True)


SAFE_TEXT_FILES = {
    "README.md",
    "readme.md",
    "README.rst",
    "requirements.txt",
    "environment.yml",
    "environment.yaml",
    "setup.py",
    "pyproject.toml",
    "Dockerfile",
    "dockerfile",
}


def repo_name_from_url(repo_url: str) -> str:
    name = repo_url.rstrip("/").split("/")[-1]
    name = name.replace(".git", "")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def clone_or_update_repo(repo_url: str):
    repo_name = repo_name_from_url(repo_url)
    target = WORKSPACE_REPOS / repo_name

    if target.exists():
        return repo_name, target, "exists"

    Repo.clone_from(repo_url, target)
    return repo_name, target, "cloned"


def read_file(path: Path, max_chars: int = 12000):
    try:
        return path.read_text(errors="ignore")[:max_chars]
    except Exception as e:
        return f"[ERROR reading {path}: {e}]"


def collect_repo_text(repo_path: Path):
    collected = {}

    for filename in SAFE_TEXT_FILES:
        path = repo_path / filename
        if path.exists() and path.is_file():
            collected[filename] = read_file(path)

    for subdir in ["docs", "examples"]:
        d = repo_path / subdir
        if d.exists() and d.is_dir():
            for path in list(d.rglob("*"))[:30]:
                if path.is_file() and path.suffix.lower() in [".md", ".py", ".txt", ".yml", ".yaml"]:
                    rel = str(path.relative_to(repo_path))
                    collected[rel] = read_file(path, max_chars=6000)

    return collected


def infer_from_text(text: str):
    lower = text.lower()

    task = []
    domain = []
    modality = []
    framework = []

    if "segmentation" in lower or "segment" in lower or "mask" in lower:
        task.append("segmentation")
    if "classification" in lower or "classify" in lower:
        task.append("classification")
    if "detection" in lower or "detect" in lower or "bounding box" in lower:
        task.append("detection")
    if "registration" in lower:
        task.append("registration")
    if "reconstruction" in lower:
        task.append("reconstruction")

    if any(x in lower for x in ["medical", "biomedical", "radiology", "clinical", "dicom", "ct", "mri", "x-ray", "xray"]):
        domain.append("medical imaging")

    modality_map = {
        "CT": ["ct", "computed tomography"],
        "MRI": ["mri", "magnetic resonance"],
        "X-ray": ["x-ray", "xray", "radiograph", "chest x-ray"],
        "ultrasound": ["ultrasound", "sonography"],
        "DICOM": ["dicom"],
        "endoscopy": ["endoscopy", "endoscopic"],
        "histopathology": ["histopathology", "pathology", "whole slide"],
        "fundus": ["fundus", "retina", "retinal"],
    }

    for label, keywords in modality_map.items():
        if any(k in lower for k in keywords):
            modality.append(label)

    if "pytorch" in lower or "torch" in lower:
        framework.append("PyTorch")
    if "tensorflow" in lower:
        framework.append("TensorFlow")
    if "monai" in lower:
        framework.append("MONAI")
    if "opencv" in lower:
        framework.append("OpenCV")
    if "transformers" in lower:
        framework.append("Transformers")

    output_type = "unknown"
    if "mask" in lower or "segmentation" in lower:
        output_type = "segmentation mask"
    elif "class" in lower or "classification" in lower:
        output_type = "class label"
    elif "bounding box" in lower or "bbox" in lower:
        output_type = "bounding box"

    return {
        "task": ", ".join(sorted(set(task))) if task else "unknown",
        "domain": ", ".join(sorted(set(domain))) if domain else "unknown",
        "modality": ", ".join(sorted(set(modality))) if modality else "unknown",
        "framework": ", ".join(sorted(set(framework))) if framework else "unknown",
        "output_type": output_type,
    }


def compute_runnable_score(record: dict) -> int:
    score = 0

    if record.get("github_exists"):
        score += 1
    if record.get("github_archived") is False:
        score += 1
    if record.get("github_disabled") is False:
        score += 1
    if record.get("has_readme"):
        score += 2
    if record.get("has_requirements"):
        score += 2
    if record.get("has_environment_yml"):
        score += 2
    if record.get("has_dockerfile"):
        score += 2
    if record.get("has_setup_py"):
        score += 1
    if record.get("has_pyproject"):
        score += 1
    if record.get("license"):
        score += 1
    if record.get("last_pushed_at"):
        score += 1
    if record.get("stars") and int(record.get("stars", 0)) > 10:
        score += 1
    if record.get("has_weights"):
        score += 1

    return score


def make_failed_repo_record(repo_url: str, verification: dict):
    repo_name = repo_name_from_url(repo_url)

    return {
        "id": f"repo_failed_{repo_name.lower().replace('-', '_')}",
        "type": "github_repo",
        "title": repo_name,
        "repo_url": repo_url,
        "paper_url": "",
        "model_url": "",
        "task": "unknown",
        "domain": "unknown",
        "modality": "unknown",
        "framework": "unknown",
        "input_type": "unknown",
        "output_type": "unknown",
        "has_requirements": False,
        "has_weights": False,
        "verified_status": verification.get("verified_status", "link_failed"),
        "verification_level": verification.get("verification_level", 0),
        "runnable_score": 0,
        "summary": "GitHub repository could not be verified or accessed.",
        "evidence": json.dumps(verification),
        **verification,
    }


def make_repo_record(repo_url: str):
    print(f"[1/4] Verifying GitHub repo: {repo_url}")
    verification = verify_github_repo(repo_url)

    if not verification.get("github_exists"):
        print("[Verification failed] Repo does not exist or is not accessible.")
        return make_failed_repo_record(repo_url, verification)

    if verification.get("github_archived") or verification.get("github_disabled"):
        print("[Warning] Repo is archived or disabled. It will be ingested but marked inactive.")

    print("[2/4] Cloning or using local repo copy...")
    repo_name, repo_path, clone_status = clone_or_update_repo(repo_url)

    print("[3/4] Reading README and setup files...")
    files = collect_repo_text(repo_path)
    combined_text = "\n\n".join([f"## {k}\n{v}" for k, v in files.items()])

    inferred = infer_from_text(combined_text)

    readme = files.get("README.md") or files.get("readme.md") or files.get("README.rst") or ""
    summary = readme[:2000] if readme else combined_text[:2000]

    has_weights = any(
        x in combined_text.lower()
        for x in ["checkpoint", "pretrained", "weights", "model weights", ".pth", ".pt", ".ckpt"]
    )

    record = {
        "id": f"repo_{repo_name.lower().replace('-', '_')}",
        "type": "github_repo",
        "title": repo_name,
        "repo_url": repo_url,
        "paper_url": "",
        "model_url": "",
        "local_path": str(repo_path),
        "clone_status": clone_status,

        "task": inferred["task"],
        "domain": inferred["domain"],
        "modality": inferred["modality"],
        "framework": inferred["framework"],
        "input_type": "medical image" if inferred["domain"] == "medical imaging" else "image or data",
        "output_type": inferred["output_type"],

        "has_weights": has_weights,
        "summary": summary,
        "evidence": combined_text[:6000],
    }

    # Merge GitHub verification metadata into the KB record.
    record.update(verification)

    # Add practical score for planner/RAG ranking.
    record["runnable_score"] = compute_runnable_score(record)

    print("[4/4] Repo record created.")
    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_url", required=True)
    parser.add_argument("--out", default="data/knowledge_base.jsonl")
    args = parser.parse_args()

    record = make_repo_record(args.repo_url)

    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(record, indent=2))
    print(f"\nAdded verified repo record to {args.out}")