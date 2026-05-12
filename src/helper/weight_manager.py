import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse


BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = BASE_DIR / "workspace" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)


WEIGHT_EXTENSIONS = {
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".onnx",
    ".pkl",
}


TEXT_SUFFIXES = {
    ".md",
    ".txt",
    ".py",
    ".toml",
    ".yml",
    ".yaml",
    ".json",
    ".rst",
}


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def run_command(cmd, cwd=None, timeout=7200):
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            text=True,
            capture_output=True,
            timeout=timeout,
        )

        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else "",
            "returncode": result.returncode,
            "success": result.returncode == 0,
            "stdout": result.stdout[-8000:],
            "stderr": result.stderr[-8000:],
        }

    except subprocess.TimeoutExpired as e:
        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else "",
            "returncode": -1,
            "success": False,
            "stdout": e.stdout[-8000:] if e.stdout else "",
            "stderr": e.stderr[-8000:] if e.stderr else "",
            "error": "timeout",
        }

    except Exception as e:
        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else "",
            "returncode": -1,
            "success": False,
            "stdout": "",
            "stderr": "",
            "error": str(e),
        }


def read_repo_text(repo_path: str, max_file_chars: int = 12000):
    repo_path = Path(repo_path).resolve()
    texts = {}

    priority_names = {
        "README.md",
        "readme.md",
        "README.rst",
        "INSTALL.md",
        "install.md",
        "MODEL_ZOO.md",
        "model_zoo.md",
        "setup.py",
        "pyproject.toml",
        "environment.yml",
        "environment.yaml",
    }

    for path in repo_path.rglob("*"):
        if ".git" in path.parts:
            continue

        if not path.is_file():
            continue

        rel = str(path.relative_to(repo_path))

        should_read = (
            path.name in priority_names
            or path.suffix.lower() in TEXT_SUFFIXES
            and any(
                k in rel.lower()
                for k in [
                    "readme",
                    "install",
                    "checkpoint",
                    "weight",
                    "model",
                    "infer",
                    "demo",
                    "predict",
                    "example",
                    "config",
                ]
            )
        )

        if not should_read:
            continue

        try:
            texts[rel] = path.read_text(errors="ignore")[:max_file_chars]
        except Exception:
            continue

    return texts


def extract_urls(text: str):
    pattern = r"https?://[^\s\]\)\"'<>]+"
    urls = []

    for match in re.findall(pattern, text):
        cleaned = match.rstrip(".,;:)]}")
        urls.append(cleaned)

    return sorted(set(urls))


def extract_weight_mentions_from_repo(repo_path: str):
    texts = read_repo_text(repo_path)
    candidates = []

    for file_path, text in texts.items():
        lower = text.lower()

        if not any(
            k in lower
            for k in [
                "checkpoint",
                "checkpoints",
                "pretrained",
                "pre-trained",
                "weights",
                ".pth",
                ".pt",
                ".ckpt",
                ".safetensors",
                "huggingface",
                "google drive",
                "drive.google",
                "download",
            ]
        ):
            continue

        urls = extract_urls(text)

        for url in urls:
            if looks_like_weight_url(url):
                candidates.append(
                    {
                        "source_file": file_path,
                        "url": url,
                        "source_type": classify_url(url),
                        "reason": "URL appears near weight/checkpoint-related text.",
                    }
                )

        # Also capture lines mentioning weights, even if no URL is present.
        for i, line in enumerate(text.splitlines(), start=1):
            line_lower = line.lower()
            if any(
                k in line_lower
                for k in [
                    "checkpoint",
                    "pretrained",
                    "pre-trained",
                    "weights",
                    ".pth",
                    ".pt",
                    ".ckpt",
                    ".safetensors",
                    "huggingface",
                    "drive.google",
                    "download",
                ]
            ):
                candidates.append(
                    {
                        "source_file": file_path,
                        "line": i,
                        "text": line[:500],
                        "source_type": "text_mention",
                        "reason": "Line mentions weights/checkpoints.",
                    }
                )

    return candidates


def looks_like_weight_url(url: str):
    lower = url.lower()
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()

    if "huggingface.co" in lower:
        return True

    if "github.com" in lower and ("release" in lower or suffix in WEIGHT_EXTENSIONS):
        return True

    if "drive.google.com" in lower:
        return True

    if "dropbox.com" in lower:
        return True

    if suffix in WEIGHT_EXTENSIONS:
        return True

    return False


def classify_url(url: str):
    lower = url.lower()
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()

    if "huggingface.co" in lower:
        return "huggingface"

    if "github.com" in lower and "release" in lower:
        return "github_release"

    if "github.com" in lower:
        return "github"

    if "drive.google.com" in lower:
        return "google_drive"

    if "dropbox.com" in lower:
        return "dropbox"

    if suffix in WEIGHT_EXTENSIONS:
        return "direct_weight_file"

    return "unknown"


def is_auto_download_allowed(candidate: dict):
    url = candidate.get("url", "")
    source_type = candidate.get("source_type", "unknown")
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()

    if source_type == "huggingface":
        return True, "Hugging Face links are allowed."

    if source_type == "github_release":
        return True, "GitHub release links are allowed."

    if source_type == "direct_weight_file" and suffix in WEIGHT_EXTENSIONS:
        return True, "Direct checkpoint file URL is allowed."

    if source_type == "github" and suffix in WEIGHT_EXTENSIONS:
        return True, "Direct GitHub checkpoint file is allowed."

    if source_type in {"google_drive", "dropbox"}:
        return False, f"{source_type} requires manual review first."

    return False, "Unknown or unsupported weight source."


def parse_huggingface_url(url: str):
    """
    Supports common Hugging Face URLs:
    https://huggingface.co/owner/repo
    https://huggingface.co/owner/repo/blob/main/file.pth
    https://huggingface.co/owner/repo/resolve/main/file.pth
    """
    parsed = urlparse(url)
    parts = parsed.path.strip("/").split("/")

    if len(parts) < 2:
        return None

    repo_id = f"{parts[0]}/{parts[1]}"

    filename = None

    if "resolve" in parts:
        idx = parts.index("resolve")
        if len(parts) > idx + 2:
            filename = "/".join(parts[idx + 2:])

    elif "blob" in parts:
        idx = parts.index("blob")
        if len(parts) > idx + 2:
            filename = "/".join(parts[idx + 2:])

    return {
        "repo_id": repo_id,
        "filename": filename,
    }


def download_huggingface(candidate: dict, dest_dir: Path):
    hf_info = parse_huggingface_url(candidate["url"])

    if not hf_info:
        return {
            "success": False,
            "error": "Could not parse Hugging Face URL.",
            "candidate": candidate,
        }

    repo_id = hf_info["repo_id"]
    filename = hf_info["filename"]

    if filename:
        cmd = [
            "hf",
            "download",
            repo_id,
            filename,
            "--local-dir",
            str(dest_dir),
        ]
    else:
        # Download common checkpoint file types only.
        cmd = [
            "hf",
            "download",
            repo_id,
            "--include",
            "*.pth",
            "--include",
            "*.pt",
            "--include",
            "*.ckpt",
            "--include",
            "*.safetensors",
            "--include",
            "*.bin",
            "--local-dir",
            str(dest_dir),
        ]

    return run_command(cmd, timeout=14400)


def download_direct_url(candidate: dict, dest_dir: Path):
    url = candidate["url"]
    parsed = urlparse(url)
    filename = Path(parsed.path).name

    if not filename:
        filename = "downloaded_weight"

    out_path = dest_dir / filename

    # Prefer curl if available, fallback to python urllib.
    if shutil.which("curl"):
        cmd = [
            "curl",
            "-L",
            "--fail",
            "--connect-timeout",
            "30",
            "--max-time",
            "7200",
            "-o",
            str(out_path),
            url,
        ]
        result = run_command(cmd, timeout=7500)
    else:
        cmd = [
            "python",
            "-c",
            (
                "import urllib.request; "
                f"urllib.request.urlretrieve({url!r}, {str(out_path)!r})"
            ),
        ]
        result = run_command(cmd, timeout=7500)

    result["output_file"] = str(out_path)
    return result


def download_candidate(candidate: dict, dest_dir: Path):
    allowed, reason = is_auto_download_allowed(candidate)

    if not allowed:
        return {
            "success": False,
            "skipped": True,
            "reason": reason,
            "candidate": candidate,
        }

    source_type = candidate.get("source_type")

    if source_type == "huggingface":
        result = download_huggingface(candidate, dest_dir)

    elif source_type in {"github_release", "github", "direct_weight_file"}:
        result = download_direct_url(candidate, dest_dir)

    else:
        result = {
            "success": False,
            "skipped": True,
            "reason": f"No downloader implemented for source type: {source_type}",
        }

    return {
        "candidate": candidate,
        "allowed_reason": reason,
        "download_result": result,
        "success": result.get("success", False),
    }


def find_downloaded_weight_files(dest_dir: Path):
    files = []

    for path in dest_dir.rglob("*"):
        if path.is_file() and path.suffix.lower() in WEIGHT_EXTENSIONS:
            files.append(
                {
                    "path": str(path),
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
                    "suffix": path.suffix,
                }
            )

    return files


def build_weight_report(repo_name: str, repo_path: str, download: bool):
    repo_name_safe = safe_name(repo_name)
    dest_dir = WEIGHTS_DIR / repo_name_safe
    dest_dir.mkdir(parents=True, exist_ok=True)

    candidates = extract_weight_mentions_from_repo(repo_path)

    # Keep URL candidates first.
    url_candidates = [c for c in candidates if c.get("url")]
    text_mentions = [c for c in candidates if not c.get("url")]

    classified = []

    for c in url_candidates:
        allowed, reason = is_auto_download_allowed(c)
        c["auto_download_allowed"] = allowed
        c["approval_reason"] = reason
        classified.append(c)

    downloads = []

    if download:
        for c in classified:
            if c.get("auto_download_allowed"):
                downloads.append(download_candidate(c, dest_dir))

    downloaded_files = find_downloaded_weight_files(dest_dir)

    report = {
        "repo_name": repo_name,
        "repo_path": repo_path,
        "weights_dir": str(dest_dir),
        "num_candidates": len(candidates),
        "url_candidates": classified,
        "text_mentions": text_mentions[:80],
        "download_attempted": download,
        "downloads": downloads,
        "downloaded_weight_files": downloaded_files,
        "ready": len(downloaded_files) > 0,
        "manual_review_required": [
            c for c in classified if not c.get("auto_download_allowed")
        ],
    }

    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_name", required=True)
    parser.add_argument("--repo_path", required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--out", default="logs/weight_report.json")
    args = parser.parse_args()

    report = build_weight_report(
        repo_name=args.repo_name,
        repo_path=args.repo_path,
        download=args.download,
    )

    print(json.dumps(report, indent=2, ensure_ascii=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved weight report to {out_path}")