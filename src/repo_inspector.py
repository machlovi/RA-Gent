import json
import re
from pathlib import Path
from git import Repo


BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_REPOS = BASE_DIR / "workspace" / "repos"
WORKSPACE_REPOS.mkdir(parents=True, exist_ok=True)


IMPORTANT_FILES = [
    "README.md",
    "readme.md",
    "README.rst",
    "requirements.txt",
    "environment.yml",
    "environment.yaml",
    "pyproject.toml",
    "setup.py",
    "Dockerfile",
    "dockerfile",
]


def repo_name_from_url(repo_url: str) -> str:
    name = repo_url.rstrip("/").split("/")[-1].replace(".git", "")
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def clone_or_use_repo(repo_url: str):
    repo_name = repo_name_from_url(repo_url)
    repo_path = WORKSPACE_REPOS / repo_name

    if repo_path.exists():
        return repo_name, repo_path, "exists"

    Repo.clone_from(repo_url, repo_path)
    return repo_name, repo_path, "cloned"


def read_text_file(path: Path, max_chars: int = 20000):
    try:
        return path.read_text(errors="ignore")[:max_chars]
    except Exception as e:
        return f"[ERROR reading {path}: {e}]"


def collect_important_files(repo_path: Path):
    files = {}

    for name in IMPORTANT_FILES:
        path = repo_path / name
        if path.exists() and path.is_file():
            files[name] = read_text_file(path)

    for subdir in ["docs", "examples", "scripts"]:
        d = repo_path / subdir
        if d.exists() and d.is_dir():
            for path in list(d.rglob("*"))[:40]:
                if path.is_file() and path.suffix.lower() in [".md", ".py", ".txt", ".yml", ".yaml"]:
                    rel = str(path.relative_to(repo_path))
                    files[rel] = read_text_file(path, max_chars=8000)

    return files


def detect_dependency_files(files: dict):
    return {
        "has_requirements": "requirements.txt" in files,
        "has_environment_yml": "environment.yml" in files or "environment.yaml" in files,
        "has_pyproject": "pyproject.toml" in files,
        "has_setup_py": "setup.py" in files,
        "has_dockerfile": "Dockerfile" in files or "dockerfile" in files,
    }


def detect_weight_mentions(text: str):
    lower = text.lower()

    keywords = [
        "checkpoint",
        "checkpoints",
        "pretrained",
        "pre-trained",
        "model weights",
        "weights",
        ".pth",
        ".pt",
        ".ckpt",
        ".safetensors",
        "huggingface",
        "hugging face",
        "download weights",
    ]

    found = [k for k in keywords if k in lower]

    urls = re.findall(r"https?://[^\s\]\)\"']+", text)

    weight_urls = [
        u.rstrip(".,;:)]}")
        for u in urls
        if any(x in u.lower() for x in ["huggingface.co", "drive.google.com", ".pth", ".pt", ".ckpt", ".safetensors"])
    ]

    return {
        "has_weight_mentions": bool(found),
        "weight_keywords_found": sorted(set(found)),
        "possible_weight_urls": sorted(set(weight_urls))[:20],
    }


def detect_run_commands(text: str):
    """
    Extract likely install/demo/inference commands from README/docs.
    This is heuristic. The planner/LLM will review these later.
    """
    commands = []

    patterns = [
        r"python\s+[A-Za-z0-9_./-]+\.py[^\n`]*",
        r"python\s+-m\s+[A-Za-z0-9_./-]+[^\n`]*",
        r"pip\s+install[^\n`]*",
        r"conda\s+env\s+create[^\n`]*",
        r"conda\s+create[^\n`]*",
        r"docker\s+run[^\n`]*",
        r"bash\s+[A-Za-z0-9_./-]+\.sh[^\n`]*",
        r"sh\s+[A-Za-z0-9_./-]+\.sh[^\n`]*",
    ]

    for pattern in patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            clean = match.strip()
            if len(clean) < 300:
                commands.append(clean)

    return sorted(set(commands))[:40]


def classify_commands(commands):
    install = []
    inference = []
    training = []
    other = []

    for cmd in commands:
        lower = cmd.lower()

        if "pip install" in lower or "conda" in lower:
            install.append(cmd)
        elif any(x in lower for x in ["infer", "predict", "demo", "eval", "test"]):
            inference.append(cmd)
        elif any(x in lower for x in ["train", "finetune", "fine-tune"]):
            training.append(cmd)
        else:
            other.append(cmd)

    return {
        "install_commands": install,
        "inference_commands": inference,
        "training_commands": training,
        "other_commands": other,
    }


def detect_repo_structure(repo_path: Path):
    py_files = []
    notebooks = []

    for path in repo_path.rglob("*"):
        if ".git" in path.parts:
            continue

        if path.is_file():
            rel = str(path.relative_to(repo_path))

            if path.suffix == ".py":
                py_files.append(rel)

            if path.suffix == ".ipynb":
                notebooks.append(rel)

        if len(py_files) > 200:
            break

    likely_entrypoints = [
        f for f in py_files
        if any(x in f.lower() for x in ["infer", "predict", "demo", "test", "eval", "main", "app"])
    ]

    return {
        "num_python_files_seen": len(py_files),
        "notebooks": notebooks[:30],
        "likely_entrypoints": likely_entrypoints[:40],
        "sample_python_files": py_files[:80],
    }


def compute_readiness_score(report: dict):
    score = 0

    if report.get("readme_found"):
        score += 2

    deps = report.get("dependency_files", {})
    if deps.get("has_requirements"):
        score += 2
    if deps.get("has_environment_yml"):
        score += 2
    if deps.get("has_pyproject"):
        score += 1
    if deps.get("has_setup_py"):
        score += 1
    if deps.get("has_dockerfile"):
        score += 2

    weights = report.get("weights", {})
    if weights.get("has_weight_mentions"):
        score += 2
    if weights.get("possible_weight_urls"):
        score += 2

    commands = report.get("commands", {})
    if commands.get("install_commands"):
        score += 1
    if commands.get("inference_commands"):
        score += 3
    if commands.get("training_commands"):
        score += 1

    structure = report.get("structure", {})
    if structure.get("likely_entrypoints"):
        score += 2

    return score


def inspect_repo(repo_url: str):
    repo_name, repo_path, clone_status = clone_or_use_repo(repo_url)

    files = collect_important_files(repo_path)
    combined_text = "\n\n".join([f"## {name}\n{text}" for name, text in files.items()])

    dependency_files = detect_dependency_files(files)
    weights = detect_weight_mentions(combined_text)
    commands = classify_commands(detect_run_commands(combined_text))
    structure = detect_repo_structure(repo_path)

    readme_found = any(name.lower().startswith("readme") for name in files)

    report = {
        "repo_name": repo_name,
        "repo_url": repo_url,
        "repo_path": str(repo_path),
        "clone_status": clone_status,
        "readme_found": readme_found,
        "files_read": list(files.keys()),
        "dependency_files": dependency_files,
        "weights": weights,
        "commands": commands,
        "structure": structure,
        "readiness_score": 0,
        "raw_context_preview": combined_text[:8000],
    }

    report["readiness_score"] = compute_readiness_score(report)

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_url", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    result = inspect_repo(args.repo_url)

    print(json.dumps(result, indent=2, ensure_ascii=False))

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\nSaved repo inspection report to {args.out}")