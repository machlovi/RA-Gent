import os
import requests
from urllib.parse import urlparse


def parse_github_repo_url(repo_url: str):
    parsed = urlparse(repo_url)

    if parsed.netloc.lower() != "github.com":
        raise ValueError(f"Not a GitHub URL: {repo_url}")

    parts = parsed.path.strip("/").split("/")

    if len(parts) < 2:
        raise ValueError(f"Invalid GitHub repo URL: {repo_url}")

    owner = parts[0]
    repo = parts[1].replace(".git", "")

    return owner, repo


def github_get(url: str):
    token = os.environ.get("GITHUB_TOKEN")

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "local-rag-agent"
    }

    if token:
        headers["Authorization"] = f"Bearer {token}"

    return requests.get(url, headers=headers, timeout=30)


def check_file(owner: str, repo: str, branch: str, filename: str) -> bool:
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{filename}?ref={branch}"
    response = github_get(url)
    return response.status_code == 200


def verify_github_repo(repo_url: str):
    try:
        owner, repo = parse_github_repo_url(repo_url)
    except Exception as e:
        return {
            "github_exists": False,
            "verification_level": 0,
            "verified_status": "invalid_github_url",
            "verification_error": str(e),
        }

    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    response = github_get(api_url)

    if response.status_code == 404:
        return {
            "github_exists": False,
            "verification_level": 0,
            "verified_status": "not_found_or_private",
            "verification_error": "Repository not found or private.",
        }

    if response.status_code != 200:
        return {
            "github_exists": False,
            "verification_level": 0,
            "verified_status": "github_api_error",
            "github_status_code": response.status_code,
            "verification_error": response.text[:500],
        }

    data = response.json()
    default_branch = data.get("default_branch") or "main"

    has_readme = (
        check_file(owner, repo, default_branch, "README.md")
        or check_file(owner, repo, default_branch, "readme.md")
        or check_file(owner, repo, default_branch, "README.rst")
    )

    has_requirements = check_file(owner, repo, default_branch, "requirements.txt")

    has_environment_yml = (
        check_file(owner, repo, default_branch, "environment.yml")
        or check_file(owner, repo, default_branch, "environment.yaml")
    )

    has_dockerfile = (
        check_file(owner, repo, default_branch, "Dockerfile")
        or check_file(owner, repo, default_branch, "dockerfile")
    )

    has_setup_py = check_file(owner, repo, default_branch, "setup.py")
    has_pyproject = check_file(owner, repo, default_branch, "pyproject.toml")

    verification_level = 1
    verified_status = "link_verified"

    if has_readme:
        verification_level = 2
        verified_status = "metadata_verified"

    if has_requirements or has_environment_yml or has_dockerfile or has_setup_py or has_pyproject:
        verification_level = 3
        verified_status = "setup_files_detected"

    if data.get("archived") or data.get("disabled"):
        verified_status = "inactive_or_archived"

    license_data = data.get("license") or {}

    return {
        "github_exists": True,
        "github_full_name": data.get("full_name"),
        "github_description": data.get("description") or "",
        "github_private": data.get("private"),
        "github_archived": data.get("archived"),
        "github_disabled": data.get("disabled"),
        "default_branch": default_branch,
        "stars": data.get("stargazers_count"),
        "forks": data.get("forks_count"),
        "open_issues": data.get("open_issues_count"),
        "watchers": data.get("watchers_count"),
        "license": license_data.get("spdx_id") or "",
        "clone_url": data.get("clone_url"),
        "html_url": data.get("html_url"),
        "created_at": data.get("created_at"),
        "last_updated_at": data.get("updated_at"),
        "last_pushed_at": data.get("pushed_at"),
        "has_readme": has_readme,
        "has_requirements": has_requirements,
        "has_environment_yml": has_environment_yml,
        "has_dockerfile": has_dockerfile,
        "has_setup_py": has_setup_py,
        "has_pyproject": has_pyproject,
        "verification_level": verification_level,
        "verified_status": verified_status,
        "verification_error": "",
    }