import re
import json
from pathlib import Path
from urllib.parse import urlparse

import pymupdf
from pypdf import PdfReader

from Orchestrartor.rag.src.verify_github import verify_github_repo


def extract_text_pymupdf(pdf_path: str, max_pages: int = 12) -> str:
    doc = pymupdf.open(pdf_path)
    texts = []

    for i, page in enumerate(doc):
        if i >= max_pages:
            break
        try:
            texts.append(page.get_text("text") or "")
        except Exception as e:
            texts.append(f"[PyMuPDF page {i} error: {e}]")

    return "\n".join(texts)


def extract_links_pymupdf(pdf_path: str):
    doc = pymupdf.open(pdf_path)
    links = []

    for page in doc:
        try:
            for link in page.get_links():
                uri = link.get("uri")
                if uri:
                    links.append(uri)
        except Exception:
            continue

    return sorted(set(links))


def extract_text_pypdf(pdf_path: str, max_pages: int = 12) -> str:
    reader = PdfReader(str(pdf_path))
    texts = []

    for i, page in enumerate(reader.pages[:max_pages]):
        try:
            texts.append(page.extract_text() or "")
        except Exception as e:
            texts.append(f"[pypdf page {i} error: {e}]")

    return "\n".join(texts)


def guess_title(text: str, fallback: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    for line in lines[:30]:
        lower = line.lower()
        if 8 <= len(line) <= 180:
            if not lower.startswith(("abstract", "introduction", "keywords", "arxiv", "doi")):
                return line

    return fallback


def normalize_text_for_urls(text: str) -> str:
    text = text.replace("\r", "\n")

    # Fix protocol and broken github domain.
    text = re.sub(r"https?\s*:\s*/\s*/", "https://", text, flags=re.IGNORECASE)
    text = re.sub(r"github\s*\.\s*com", "github.com", text, flags=re.IGNORECASE)

    # Join GitHub links broken across lines.
    text = re.sub(
        r"(https?://github\.com/[A-Za-z0-9_.-]+/)\s*\n\s*([A-Za-z0-9_.-]+)",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"(github\.com/[A-Za-z0-9_.-]+/)\s*\n\s*([A-Za-z0-9_.-]+)",
        r"\1\2",
        text,
        flags=re.IGNORECASE,
    )

    # Fix spaces around GitHub slashes only.
    text = re.sub(r"github\.com\s*/\s*", "github.com/", text, flags=re.IGNORECASE)

    return text


def clean_github_url(url: str) -> str:
    url = url.strip()
    url = url.rstrip(".,;:)]}>\"'")

    if url.startswith("github.com/"):
        url = "https://" + url

    parsed = urlparse(url)

    if parsed.netloc.lower() != "github.com":
        return ""

    parts = parsed.path.strip("/").split("/")

    if len(parts) < 2:
        return ""

    owner = parts[0]
    repo = parts[1].replace(".git", "")

    if not re.match(r"^[A-Za-z0-9_.-]+$", owner):
        return ""

    if not re.match(r"^[A-Za-z0-9_.-]+$", repo):
        return ""

    return f"https://github.com/{owner}/{repo}"


def extract_github_candidates_from_text(text: str):
    text = normalize_text_for_urls(text)

    candidates = set()

    patterns = [
        r"https?://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_./?=&%#~:+-]*)?",
        r"github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_./?=&%#~:+-]*)?",
    ]

    for pattern in patterns:
        for match in re.findall(pattern, text, flags=re.IGNORECASE):
            cleaned = clean_github_url(match)
            if cleaned:
                candidates.add(cleaned)

    return sorted(candidates)


def extract_pdf_content(pdf_path: str):
    pymupdf_text = extract_text_pymupdf(pdf_path)
    pypdf_text = extract_text_pypdf(pdf_path)
    hyperlink_urls = extract_links_pymupdf(pdf_path)

    combined_text = "\n".join(
        [
            pymupdf_text,
            pypdf_text,
            "\n".join(hyperlink_urls),
        ]
    )

    github_candidates = extract_github_candidates_from_text(combined_text)

    return {
        "pymupdf_text": pymupdf_text,
        "pypdf_text": pypdf_text,
        "hyperlink_urls": hyperlink_urls,
        "combined_text": combined_text,
        "github_candidates": github_candidates,
    }


def verify_github_candidates(candidates):
    verified = []

    for url in candidates:
        result = verify_github_repo(url)

        verified.append(
            {
                "url": url,
                "github_exists": result.get("github_exists", False),
                "verification_level": result.get("verification_level", 0),
                "verified_status": result.get("verified_status", "unknown"),
                "github_full_name": result.get("github_full_name", ""),
                "has_readme": result.get("has_readme", False),
                "has_requirements": result.get("has_requirements", False),
                "has_environment_yml": result.get("has_environment_yml", False),
                "has_dockerfile": result.get("has_dockerfile", False),
                "stars": result.get("stars", 0),
                "last_pushed_at": result.get("last_pushed_at", ""),
                "license": result.get("license", ""),
                "verification": result,
            }
        )

    verified.sort(
        key=lambda x: (
            bool(x["github_exists"]),
            int(x["verification_level"] or 0),
            bool(x["has_requirements"] or x["has_environment_yml"] or x["has_dockerfile"]),
            int(x["stars"] or 0),
        ),
        reverse=True,
    )

    return verified


def infer_task_domain_modality(text: str):
    lower = text.lower()

    task = []
    domain = []
    modality = []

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

    if any(x in lower for x in ["medical", "clinical", "biomedical", "radiology", "diagnosis", "dicom"]):
        domain.append("medical imaging")

    modality_keywords = {
        "MRI": ["mri", "magnetic resonance"],
        "CT": ["ct", "computed tomography"],
        "X-ray": ["x-ray", "xray", "radiograph", "chest x-ray"],
        "ultrasound": ["ultrasound", "sonography"],
        "histopathology": ["histopathology", "pathology slide", "whole slide"],
        "endoscopy": ["endoscopy", "endoscopic"],
        "DICOM": ["dicom"],
        "fundus": ["fundus", "retina", "retinal"],
    }

    for label, keys in modality_keywords.items():
        if any(k in lower for k in keys):
            modality.append(label)

    return {
        "task": ", ".join(sorted(set(task))) if task else "unknown",
        "domain": ", ".join(sorted(set(domain))) if domain else "unknown",
        "modality": ", ".join(sorted(set(modality))) if modality else "unknown",
    }


def extract_abstract(text: str) -> str:
    match = re.search(
        r"(?is)\babstract\b\s*(.*?)(?=\n\s*(1\.|introduction|keywords|index terms))",
        text,
    )

    if match:
        return match.group(1).strip()

    return text[:1500].strip()


def summarize_pdf_record(pdf_path: str):
    pdf_path = Path(pdf_path)

    extracted = extract_pdf_content(str(pdf_path))
    text = extracted["combined_text"]

    title = guess_title(text, fallback=pdf_path.stem)
    inferred = infer_task_domain_modality(text)
    abstract = extract_abstract(text)

    github_links = extracted["github_candidates"]
    verified_github_links = verify_github_candidates(github_links)

    best_github = ""
    best_github_verification = {}

    if verified_github_links:
        best = verified_github_links[0]
        if best.get("github_exists"):
            best_github = best["url"]
            best_github_verification = best.get("verification", {})

    record = {
        "id": f"paper_{pdf_path.stem.lower().replace(' ', '_')}",
        "type": "paper",
        "title": title,
        "paper_path": str(pdf_path),
        "paper_url": "",
        "repo_url": best_github,
        "github_links_found": github_links,
        "verified_github_links": verified_github_links,
        "needs_manual_repo_review": not bool(best_github),

        "github_exists": best_github_verification.get("github_exists", False),
        "verification_level": best_github_verification.get("verification_level", 0),
        "verified_status": best_github_verification.get("verified_status", "paper_parsed"),
        "github_archived": best_github_verification.get("github_archived", ""),
        "has_readme": best_github_verification.get("has_readme", False),
        "has_requirements": best_github_verification.get("has_requirements", False),
        "has_environment_yml": best_github_verification.get("has_environment_yml", False),
        "has_dockerfile": best_github_verification.get("has_dockerfile", False),
        "stars": best_github_verification.get("stars", 0),
        "last_pushed_at": best_github_verification.get("last_pushed_at", ""),
        "license": best_github_verification.get("license", ""),

        "task": inferred["task"],
        "domain": inferred["domain"],
        "modality": inferred["modality"],
        "framework": "unknown",
        "input_type": "medical image" if inferred["domain"] == "medical imaging" else "unknown",
        "output_type": "unknown",
        "has_weights": False,

        "summary": abstract[:2000],
        "evidence": text[:3000],
        "hyperlink_urls": extracted["hyperlink_urls"][:30],
    }

    return record


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, help="Path to PDF paper")
    parser.add_argument("--out", default="data/knowledge_base.jsonl")
    args = parser.parse_args()

    record = summarize_pdf_record(args.pdf)

    with open(args.out, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(json.dumps(record, indent=2, ensure_ascii=False))
    print(f"\nAdded paper record to {args.out}")