import json
import re
import subprocess
import sys
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from openai import OpenAI
from rag_agent.src.helper.tools import *
from rag_agent.src.helper.tool_build_repo_map import tool_build_repo_map, _categorize_script, _extract_path_references
from rag_agent.src.helper.agent_memory import AgentMemory


BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_REPOS = BASE_DIR / "workspace" / "repos"
WORKSPACE_ENVS = BASE_DIR / "workspace" / "envs"
LOG_DIR = BASE_DIR / "logs"
MODEL_STATE_DIR = LOG_DIR / "model_states"
REPO_MAPS_DIR = BASE_DIR / "workspace" / "repo_maps"

WORKSPACE_REPOS.mkdir(parents=True, exist_ok=True)
WORKSPACE_ENVS.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
MODEL_STATE_DIR.mkdir(parents=True, exist_ok=True)
REPO_MAPS_DIR.mkdir(parents=True, exist_ok=True)

MEMORY_DIR = BASE_DIR / "workspace" / "agent_memory"

client = OpenAI(
    base_url="http://127.0.0.1:8001/v1",
    api_key="not-needed",
)


# ═══════════════════════════════════════════════════════════════
# REPO MAP STATE MANAGEMENT (Server-side, not passed by agent)
# ═══════════════════════════════════════════════════════════════

_ACTIVE_REPO_MAP = {}


def _get_repo_map_path(repo_name: str) -> Path:
    return REPO_MAPS_DIR / f"{safe_name(repo_name)}.json"


def _load_repo_map(repo_name: str) -> dict:
    global _ACTIVE_REPO_MAP
    if _ACTIVE_REPO_MAP.get("repo_name") == repo_name:
        return _ACTIVE_REPO_MAP
    path = _get_repo_map_path(repo_name)
    if path.exists():
        try:
            _ACTIVE_REPO_MAP = json.loads(path.read_text(encoding="utf-8"))
            return _ACTIVE_REPO_MAP
        except Exception:
            pass
    return {}


def _save_repo_map(repo_name: str, repo_map: dict):
    global _ACTIVE_REPO_MAP
    _ACTIVE_REPO_MAP = repo_map
    path = _get_repo_map_path(repo_name)
    try:
        path.write_text(json.dumps(repo_map, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def resolve_resource_paths(resources: dict, repo_path: str):
    if not isinstance(resources, dict):
        return resources
    repo_path = Path(repo_path).resolve()
    resolved = {}
    for key, value in resources.items():
        if value is None or value == "":
            resolved[key] = value
            continue
        p = Path(str(value)).expanduser()
        if p.is_absolute():
            resolved[key] = str(p.resolve())
        else:
            resolved[key] = str((repo_path / p).resolve())
    return resolved


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def run_command(cmd, cwd=None, timeout=3600):
    try:
        result = subprocess.run(
            cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout,
        )
        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else "",
            "returncode": result.returncode,
            "success": result.returncode == 0,
            "stdout": result.stdout[-6000:],
            "stderr": result.stderr[-6000:],
        }
    except subprocess.TimeoutExpired as e:
        return {
            "cmd": cmd, "cwd": str(cwd) if cwd else "",
            "returncode": -1, "success": False,
            "stdout": (e.stdout or "")[-6000:],
            "stderr": (e.stderr or "")[-6000:],
            "error": "timeout",
        }
    except Exception as e:
        return {
            "cmd": cmd, "cwd": str(cwd) if cwd else "",
            "returncode": -1, "success": False,
            "stdout": "", "stderr": "", "error": str(e),
        }


def extract_json_from_model_output(text: str):
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except Exception:
        pass
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError("No valid JSON object found.")


# ═══════════════════════════════════════════════════════════════
# TOOLS
# ═══════════════════════════════════════════════════════════════

def tool_inspect_repo_state(repo_path: str):
    repo_path = Path(repo_path)
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    important = {}
    for name in [
        "README.md", "readme.md", "requirements.txt",
        "environment.yml", "environment.yaml",
        "pyproject.toml", "setup.py", "Dockerfile",
    ]:
        important[name] = (repo_path / name).exists()
    py_files = []
    for p in repo_path.rglob("*.py"):
        if ".git" not in p.parts:
            py_files.append(str(p.relative_to(repo_path)))
        if len(py_files) >= 20:  # Reduced from 50 to save context
            break
    return {
        "success": True,
        "repo_path": str(repo_path),
        "important_files": important,
        "sample_python_files": py_files,
    }


def tool_read_file(repo_path: str, file_path: str, max_chars: int = 8000):
    repo_path = Path(repo_path).resolve()
    target = (repo_path / file_path).resolve()
    if not str(target).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not target.exists():
        return {"success": False, "error": f"File not found: {file_path}"}
    if not target.is_file():
        return {"success": False, "error": f"Not a file: {file_path}"}
    allowed_suffixes = {
        ".md", ".txt", ".py", ".toml", ".yml", ".yaml", ".sh",
        ".cfg", ".ini", ".rst", ".json",
    }
    if target.suffix.lower() not in allowed_suffixes and target.name.lower() not in {"dockerfile", "makefile"}:
        return {"success": False, "error": f"File type not allowed: {target.suffix}"}
    try:
        text = target.read_text(errors="ignore")
    except Exception as e:
        return {"success": False, "error": str(e)}
    return {
        "success": True,
        "file_path": file_path,
        "chars_returned": min(len(text), max_chars),
        "truncated": len(text) > max_chars,
        "content": text[:max_chars],
    }


def tool_build_and_store_repo_map(repo_path: str):
    result = tool_build_repo_map(repo_path)
    if not result.get("success"):
        return result

    repo_map = result["repo_map"]
    repo_name = repo_map.get("repo_name", Path(repo_path).name)
    _save_repo_map(repo_name, repo_map)

    summary = repo_map.get("summary", {})
    entry_points = repo_map.get("entry_points", [])[:10]
    config_refs = repo_map.get("config_references_in_scripts", {})
    checkpoint_refs = repo_map.get("checkpoint_references_in_scripts", {})

    top_configs = []
    for cfg in repo_map.get("configs", [])[:30]:
        top_configs.append({
            "path": cfg["relative_path"],
            "name": cfg["name"],
            "dir": cfg["parent"],
        })

    checkpoints_found = []
    for ckpt in repo_map.get("checkpoints", [])[:20]:
        checkpoints_found.append({
            "path": ckpt["relative_path"],
            "name": ckpt["name"],
            "size_mb": ckpt["size_mb"],
        })

    # FIX: Include package_roots with import hint
    package_roots = repo_map.get("package_roots", [])

    return {
        "success": True,
        "repo_name": repo_name,
        "summary": summary,
        "entry_points": [ep["relative_path"] for ep in entry_points],
        "configs_found": top_configs,
        "checkpoints_found": checkpoints_found,
        "config_references_in_scripts": config_refs,
        "checkpoint_references_in_scripts": checkpoint_refs,
        "package_roots": package_roots,
        "importable_modules": package_roots,  # FIX: Explicit hint for test_import
        "shell_scripts": [s["relative_path"] for s in repo_map.get("shell_scripts", [])],
        "note": "Use 'importable_modules' for test_import (NOT the pip package name). Use resolve_path for lookups.",
    }


def tool_resolve_path(repo_path: str, reference: str, resource_type: str = "any"):
    repo_path_obj = Path(repo_path).resolve()
    repo_name = repo_path_obj.name
    repo_map = _load_repo_map(repo_name)
    if not repo_map:
        return {"success": False, "error": "No repo map found. Call build_repo_map first."}

    reference_lower = reference.lower().strip().strip("'\"")
    resolution_map = repo_map.get("path_resolution_map", {})
    candidates = []

    if reference_lower in resolution_map:
        match = resolution_map[reference_lower]
        abs_path = str(repo_path_obj / match)
        candidates.append({
            "relative_path": match, "absolute_path": abs_path,
            "exists": Path(abs_path).exists(),
            "strategy": "resolution_map_exact", "confidence": "high",
        })

    direct = repo_path_obj / reference
    if direct.exists() and not candidates:
        candidates.append({
            "relative_path": str(direct.relative_to(repo_path_obj)),
            "absolute_path": str(direct), "exists": True,
            "strategy": "direct_path", "confidence": "high",
        })

    ref_name = Path(reference).name.lower()
    ref_stem = Path(reference).stem.lower()
    search_list = []
    if resource_type == "config":
        search_list = repo_map.get("configs", [])
    elif resource_type == "checkpoint":
        search_list = repo_map.get("checkpoints", [])
    else:
        search_list = repo_map.get("configs", []) + repo_map.get("checkpoints", [])

    for item in search_list:
        if item["name"].lower() == ref_name:
            abs_path = str(repo_path_obj / item["relative_path"])
            candidates.append({
                "relative_path": item["relative_path"], "absolute_path": abs_path,
                "exists": Path(abs_path).exists(),
                "strategy": "name_match", "confidence": "high",
            })
        elif item["stem"].lower() == ref_stem:
            abs_path = str(repo_path_obj / item["relative_path"])
            candidates.append({
                "relative_path": item["relative_path"], "absolute_path": abs_path,
                "exists": Path(abs_path).exists(),
                "strategy": "stem_match", "confidence": "high",
            })

    if not candidates:
        tokens = re.split(r'[/_.\-\\]', reference_lower)
        tokens = [t for t in tokens if len(t) > 2]
        generic = {"yaml", "yml", "json", "cfg", "config", "configs", "pt", "pth", "ckpt", "checkpoint"}
        tokens = [t for t in tokens if t not in generic]
        if tokens:
            for item in search_list:
                item_path_lower = item["relative_path"].lower()
                match_count = sum(1 for t in tokens if t in item_path_lower)
                if match_count >= max(1, len(tokens) * 0.5):
                    confidence = "high" if match_count == len(tokens) else "medium"
                    abs_path = str(repo_path_obj / item["relative_path"])
                    candidates.append({
                        "relative_path": item["relative_path"], "absolute_path": abs_path,
                        "exists": Path(abs_path).exists(),
                        "strategy": "fuzzy_token", "matched_tokens": match_count,
                        "total_tokens": len(tokens), "confidence": confidence,
                    })

    if not candidates:
        ref_parts = Path(reference_lower).parts
        for item in search_list:
            item_parts = Path(item["relative_path"].lower()).parts
            if len(ref_parts) <= len(item_parts):
                if item_parts[-len(ref_parts):] == ref_parts:
                    abs_path = str(repo_path_obj / item["relative_path"])
                    candidates.append({
                        "relative_path": item["relative_path"], "absolute_path": abs_path,
                        "exists": Path(abs_path).exists(),
                        "strategy": "path_suffix_match", "confidence": "medium",
                    })

    seen = set()
    unique = []
    for c in candidates:
        if c["relative_path"] not in seen:
            seen.add(c["relative_path"])
            unique.append(c)
    unique.sort(key=lambda c: {"high": 0, "medium": 1, "low": 2}.get(c.get("confidence", "low"), 3))

    return {
        "success": True, "original_reference": reference, "resource_type": resource_type,
        "best_match": unique[0] if unique else None,
        "all_candidates": unique[:10], "resolved": len(unique) > 0,
    }


def tool_query_repo_map(repo_path: str, query: str):
    repo_path_obj = Path(repo_path).resolve()
    repo_name = repo_path_obj.name
    repo_map = _load_repo_map(repo_name)
    if not repo_map:
        return {"success": False, "error": "No repo map found. Call build_repo_map first."}

    query_lower = query.lower().strip()

    if query_lower == "entry_points":
        return {"success": True, "query": query, "entry_points": [
            {"path": ep["relative_path"], "category": ep.get("category")}
            for ep in repo_map.get("entry_points", [])[:20]
        ]}
    elif query_lower.startswith("configs_in_dir:"):
        dir_name = query[len("configs_in_dir:"):].strip()
        matching = [c for c in repo_map.get("configs", [])
                    if c["parent"].startswith(dir_name) or dir_name in c["parent"]]
        return {"success": True, "query": query,
                "configs": [{"path": c["relative_path"], "name": c["name"]} for c in matching[:30]]}
    elif query_lower.startswith("scripts_by_category:"):
        category = query[len("scripts_by_category:"):].strip().lower()
        matching = [s for s in repo_map.get("scripts", []) if s.get("category") == category]
        return {"success": True, "query": query,
                "scripts": [{"path": s["relative_path"], "name": s["name"]} for s in matching[:30]]}
    elif query_lower == "all_configs":
        return {"success": True, "query": query, "configs": [
            {"path": c["relative_path"], "dir": c["parent"], "name": c["name"]}
            for c in repo_map.get("configs", [])[:50]
        ]}
    elif query_lower == "all_checkpoints":
        return {"success": True, "query": query, "checkpoints": [
            {"path": c["relative_path"], "name": c["name"], "size_mb": c["size_mb"]}
            for c in repo_map.get("checkpoints", [])[:30]
        ]}
    elif query_lower == "package_roots":
        return {"success": True, "query": query, "package_roots": repo_map.get("package_roots", [])}
    elif query_lower == "shell_scripts":
        return {"success": True, "query": query,
                "shell_scripts": [s["relative_path"] for s in repo_map.get("shell_scripts", [])]}
    elif query_lower == "summary":
        return {"success": True, "query": query, "summary": repo_map.get("summary", {})}
    else:
        return {"success": False, "error": f"Unknown query: {query}",
                "supported_queries": ["entry_points", "all_configs", "all_checkpoints",
                                      "package_roots", "shell_scripts", "summary",
                                      "configs_in_dir:<dir>", "scripts_by_category:<category>"]}


def tool_create_venv(repo_name: str):
    repo_name = safe_name(repo_name)
    env_path = WORKSPACE_ENVS / repo_name
    if env_path.exists():
        return {"success": True, "status": "exists", "env_path": str(env_path)}
    result = run_command([sys.executable, "-m", "venv", str(env_path)], timeout=600)
    if result["success"]:
        return {"success": True, "status": "created", "env_path": str(env_path)}
    return {"success": False, "status": "failed", "env_path": str(env_path), "result": result}


def tool_upgrade_pip(env_path: str):
    env_path = Path(env_path)
    python_bin = env_path / "bin" / "python"
    if not python_bin.exists():
        return {"success": False, "error": f"Python not found in env: {python_bin}"}
    result = run_command(
        [str(python_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"],
        timeout=1200,
    )
    return {"success": result["success"], "result": result}


def tool_install_requirements(repo_path: str, env_path: str):
    repo_path = Path(repo_path)
    env_path = Path(env_path)
    req = repo_path / "requirements.txt"
    pip_bin = env_path / "bin" / "pip"
    if not req.exists():
        return {"success": False, "status": "skipped", "reason": "requirements.txt not found"}
    if not pip_bin.exists():
        return {"success": False, "error": f"pip not found: {pip_bin}"}
    result = run_command([str(pip_bin), "install", "-r", str(req)], cwd=str(repo_path), timeout=7200)
    return {"success": result["success"], "status": "success" if result["success"] else "failed", "result": result}


def tool_install_editable(repo_path: str, env_path: str):
    repo_path = Path(repo_path)
    env_path = Path(env_path)
    pip_bin = env_path / "bin" / "pip"
    if not pip_bin.exists():
        return {"success": False, "error": f"pip not found: {pip_bin}"}
    if not ((repo_path / "setup.py").exists() or (repo_path / "pyproject.toml").exists()):
        return {"success": False, "status": "skipped", "reason": "No setup.py or pyproject.toml found."}
    result = run_command([str(pip_bin), "install", "-e", "."], cwd=str(repo_path), timeout=3600)
    return {"success": result["success"], "status": "success" if result["success"] else "failed", "result": result}


def tool_install_pip_packages(env_path: str, packages: list, repo_path: str, index_url: str = ""):
    env_path = Path(env_path)
    pip_bin = env_path / "bin" / "pip"
    if not pip_bin.exists():
        return {"success": False, "error": f"pip not found: {pip_bin}"}
    if not isinstance(packages, list) or not packages:
        return {"success": False, "error": "packages must be a non-empty list."}
    approval = {}
    blocked = []
    for p in packages:
        allowed, reason = is_package_allowed(p, repo_path)
        approval[p] = reason
        if not allowed:
            blocked.append(p)
    if blocked:
        return {"success": False, "error": f"Packages require manual review: {blocked}", "approval": approval}
    cmd = [str(pip_bin), "install"] + packages
    if index_url:
        allowed_indexes = {
            "https://download.pytorch.org/whl/cu124",
            "https://download.pytorch.org/whl/cu126",
        }
        if index_url not in allowed_indexes:
            return {"success": False, "error": f"Unapproved index_url: {index_url}"}
        cmd += ["--index-url", index_url]
    result = run_command(cmd, timeout=7200)
    return {"success": result["success"], "approval": approval, "result": result}


def tool_pip_check(env_path: str):
    env_path = Path(env_path)
    python_bin = env_path / "bin" / "python"
    if not python_bin.exists():
        return {"success": False, "error": f"Python not found in env: {python_bin}"}
    result = run_command([str(python_bin), "-m", "pip", "check"], timeout=900)
    return {"success": result["success"], "result": result}


def tool_test_import(env_path: str, repo_path: str, import_name: str):
    env_path = Path(env_path)
    repo_path = Path(repo_path)
    python_bin = env_path / "bin" / "python"
    import_name = import_name.replace("import ", "").strip()
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_\.]*$", import_name):
        return {"success": False, "error": f"Unsafe import name: {import_name}"}
    code = f"import {import_name} as _m; print('imported {import_name}'); print(getattr(_m, '__version__', 'unknown'))"
    result = run_command([str(python_bin), "-c", code], cwd=str(repo_path), timeout=600)
    return {"success": result["success"], "import_name": import_name, "result": result}


def tool_run_script_help(repo_path: str, env_path: str, script_path: str):
    repo_path = Path(repo_path).resolve()
    env_path = Path(env_path).resolve()
    python_bin = env_path / "bin" / "python"
    script = (repo_path / script_path).resolve()
    if not str(script).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not python_bin.exists():
        return {"success": False, "error": f"Python not found: {python_bin}"}
    if not script.exists():
        return {"success": False, "error": f"Script not found: {script_path}"}
    if "train" in script_path.lower():
        return {"success": False, "error": "Training scripts are blocked."}
    result = run_command([str(python_bin), str(script), "--help"], cwd=str(repo_path), timeout=600)
    return {"success": result["success"], "script_path": script_path, "result": result}

def tool_run_download_script(
    repo_path: str, script_path: str = "download.sh",
    timeout: int = 1800, expected_resources: dict = None, force: bool = False,
):
    # FIX: Handle None values from model
    if not script_path:
        script_path = "download.sh"
    if not timeout:
        timeout = 1800

    repo_path = Path(repo_path).resolve()
    script = (repo_path / script_path).resolve()

    if not str(script).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not script.exists() or not script.is_file():
        return {"success": False, "error": f"Script not found: {script_path}"}
    if script.suffix.lower() != ".sh" or script.name != "download.sh":
        return {"success": False, "error": "Only scripts named download.sh are allowed."}

    # ── GENERIC PRE-DOWNLOAD CHECK ──
    # Scan for existing checkpoint files BEFORE running download
    checkpoint_patterns = ["*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.bin", "*.h5"]
    existing_checkpoints = []
    for pattern in checkpoint_patterns:
        for f in repo_path.rglob(pattern):
            if ".git" not in f.parts:
                size_mb = f.stat().st_size / (1024 * 1024)
                if size_mb > 1:  # Only count files > 1MB as real checkpoints
                    existing_checkpoints.append({
                        "path": str(f.relative_to(repo_path)),
                        "size_mb": round(size_mb, 2),
                    })

    # If explicit expected_resources provided, verify them
    if expected_resources:
        # FIX: Filter out None values
        expected_resources = {k: v for k, v in expected_resources.items() if v is not None}
        if expected_resources:
            expected_resources = resolve_resource_paths(expected_resources, str(repo_path))
            if not force:
                before = tool_verify_resources(expected_resources)
                if before.get("success") and before.get("ready"):
                    return {
                        "success": True,
                        "status": "skipped_already_verified",
                        "verification": before,
                        "existing_checkpoints": existing_checkpoints,
                    }

    # If no expected_resources but checkpoints already exist, inform but still run
    # (some repos download configs or other files too)
    pre_download_state = {
        "existing_checkpoints_before_download": existing_checkpoints,
        "count": len(existing_checkpoints),
    }

    try:
        script_text = script.read_text(errors="ignore").lower()
    except Exception as e:
        return {"success": False, "error": f"Failed to read script: {e}"}

    for token in ["rm -rf /", "mkfs", "shutdown", "reboot", "sudo "]:
        if token in script_text:
            return {"success": False, "error": f"Blocked dangerous content: {token}"}

    safe_timeout = max(60, min(int(timeout), 7200))
    result = run_command(["bash", str(script)], cwd=str(repo_path), timeout=safe_timeout)

    # After download, rebuild the repo map to capture new files
    if result["success"]:
        repo_name = repo_path.name
        rebuild = tool_build_repo_map(str(repo_path))
        if rebuild.get("success"):
            _save_repo_map(repo_name, rebuild["repo_map"])

    # Post-download: scan again to see what's new
    post_checkpoints = []
    for pattern in checkpoint_patterns:
        for f in repo_path.rglob(pattern):
            if ".git" not in f.parts:
                size_mb = f.stat().st_size / (1024 * 1024)
                if size_mb > 1:
                    post_checkpoints.append({
                        "path": str(f.relative_to(repo_path)),
                        "size_mb": round(size_mb, 2),
                    })

    verification = None
    if expected_resources:
        verification = tool_verify_resources(expected_resources)

    return {
        "success": result["success"],
        "status": "success" if result["success"] else "failed",
        "result": result,
        "verification": verification,
        "pre_download_state": pre_download_state,
        "post_download_checkpoints": post_checkpoints,
        "new_files_count": len(post_checkpoints) - len(existing_checkpoints),
    }

def tool_verify_repo_resources(repo_path: str, resources: dict):
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    resolved = resolve_resource_paths(resources, str(repo_path))
    result = tool_verify_resources(resolved)
    result["repo_path"] = str(repo_path)
    result["resolved_resources"] = resolved
    return result


def tool_final_report(message: str):
    return {"success": True, "final": True, "message": message}


# ═══════════════════════════════════════════════════════════════
# DEPENDENCY MANAGEMENT
# ═══════════════════════════════════════════════════════════════

BLOCKED_PACKAGE_PATTERNS = ["git+", "http://", "https://", "-r", "--extra-index-url", "--find-links"]


def normalize_package_name(spec: str):
    return re.split(r"[<>=!~]", spec)[0].strip().lower().replace("_", "-")


def is_safe_package_spec(spec: str):
    lowered = spec.lower().strip()
    for bad in BLOCKED_PACKAGE_PATTERNS:
        if lowered.startswith(bad) or bad in lowered:
            return False
    return bool(re.match(r"^[A-Za-z0-9_.-]+([<>=!~]=?[A-Za-z0-9_.*+-]+)?$", spec.strip()))


def looks_like_package_spec(text: str):
    bad_tokens = {"README.md", "Apache 2.0", "_C.so", "build_ext"}
    if text in bad_tokens or "/" in text or "\\" in text or len(text) > 120:
        return False
    return bool(re.match(r"^[A-Za-z0-9_.-]+([<>=!~]=?.*)?$", text))


def extract_repo_declared_dependencies(repo_path: str):
    repo_path = Path(repo_path)
    deps = set()
    evidence = {}
    for req_file in ["requirements.txt", "setup.py", "pyproject.toml"]:
        path = repo_path / req_file
        if path.exists():
            text = path.read_text(errors="ignore")
            if req_file == "requirements.txt":
                for line in text.splitlines():
                    clean = line.strip()
                    if not clean or clean.startswith("#") or clean.startswith(("-r", "--", "git+", "http")):
                        continue
                    package = clean.split("#")[0].strip()
                    deps.add(package)
                    evidence[package] = req_file
            else:
                matches = re.findall(r'["\']([A-Za-z0-9_.-]+(?:[<>=!~]=?[^"\']*)?)["\']', text)
                for m in matches:
                    if looks_like_package_spec(m):
                        deps.add(m)
                        evidence[m] = req_file
    return {"dependencies": sorted(deps), "evidence": evidence}


def is_package_allowed(package: str, repo_path: str):
    if not is_safe_package_spec(package):
        return False, "Package spec is unsafe."
    repo_deps = extract_repo_declared_dependencies(repo_path)
    declared_bases = {normalize_package_name(d) for d in repo_deps["dependencies"]}
    if normalize_package_name(package) in declared_bases:
        return True, "Declared in repo dependencies."
    return False, "Package not found in repo-declared dependencies."


# ═══════════════════════════════════════════════════════════════
# TOOL MAP — Single source of truth, no duplicates
# ═══════════════════════════════════════════════════════════════

TOOL_MAP = {
    "inspect_repo_state": tool_inspect_repo_state,
    "read_file": tool_read_file,
    "build_repo_map": tool_build_and_store_repo_map,
    "resolve_path": tool_resolve_path,
    "query_repo_map": tool_query_repo_map,
    "create_venv": tool_create_venv,
    "upgrade_pip": tool_upgrade_pip,
    "install_requirements": tool_install_requirements,
    "install_editable": tool_install_editable,
    "install_pip_packages": tool_install_pip_packages,
    "pip_check": tool_pip_check,
    "test_import": tool_test_import,
    "run_script_help": tool_run_script_help,
    "run_download_script": tool_run_download_script,
    "verify_repo_resources": tool_verify_repo_resources,
    "verify_resources": tool_verify_resources,
    "analyze_python_script": tool_analyze_python_script,
    "search_repo": tool_search_repo,
    "final_report": tool_final_report,
}

TOOL_REQUIRED_ARGS = {
    "inspect_repo_state": ["repo_path"],
    "read_file": ["repo_path", "file_path"],
    "build_repo_map": ["repo_path"],
    "resolve_path": ["repo_path", "reference"],
    "query_repo_map": ["repo_path", "query"],
    "create_venv": ["repo_name"],
    "upgrade_pip": ["env_path"],
    "install_requirements": ["repo_path", "env_path"],
    "install_editable": ["repo_path", "env_path"],
    "install_pip_packages": ["env_path", "repo_path", "packages"],
    "pip_check": ["env_path"],
    "test_import": ["env_path", "repo_path", "import_name"],
    "run_script_help": ["repo_path", "env_path", "script_path"],
    "run_download_script": ["repo_path"],
    "verify_repo_resources": ["repo_path", "resources"],
    "verify_resources": ["resources"],
    "analyze_python_script": ["repo_path", "script_path"],
    "search_repo": ["repo_path", "query_terms"],
    "final_report": ["message"],
}


# ═══════════════════════════════════════════════════════════════
# VALIDATION
# ═══════════════════════════════════════════════════════════════

def validate_tool_call(tool_call: dict):
    if not isinstance(tool_call, dict):
        return False, "Tool call must be a JSON object."
    tool = tool_call.get("tool")
    args = tool_call.get("args", {})
    if tool not in TOOL_MAP:
        return False, f"Unknown tool: {tool}."
    if not isinstance(args, dict):
        return False, "args must be an object."
    if not tool_call.get("observation") and not tool_call.get("plan"):
        return False, "Must include 'observation' or 'plan'."
    for key in TOOL_REQUIRED_ARGS.get(tool, []):
        if key not in args:
            return False, f"Missing arg '{key}' for '{tool}'."
    if tool == "run_download_script" and args.get("force") is True:
        return False, "force=true not allowed."
    return True, ""


# ═══════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a coding agent for ML repositories. Select ONE tool per response.
Return raw JSON only with this structure:

{"observation":"what I know","plan":"what I will do and why","tool":"tool_name","args":{},"if_fails":"recovery plan"}

MANDATORY ORDER:
1. inspect_repo_state
2. read_file (README.md)
3. build_repo_map
4. resolve_path / query_repo_map
5. create_venv → upgrade_pip → install_editable
6. test_import (use package_roots from build_repo_map, NOT the pip package name)
7. run_download_script (if download.sh exists)
8. verify_repo_resources
9. final_report

TOOLS:
- inspect_repo_state: {repo_path}
- read_file: {repo_path, file_path}
- build_repo_map: {repo_path}
- resolve_path: {repo_path, reference, resource_type?}
- query_repo_map: {repo_path, query}
- create_venv: {repo_name}
- upgrade_pip: {env_path}
- install_requirements: {repo_path, env_path}
- install_editable: {repo_path, env_path}
- install_pip_packages: {env_path, repo_path, packages, index_url?}
- test_import: {env_path, repo_path, import_name}
- run_script_help: {repo_path, env_path, script_path}
- run_download_script: {repo_path, script_path?, expected_resources?}
- verify_repo_resources: {repo_path, resources}
- analyze_python_script: {repo_path, script_path}
- search_repo: {repo_path, query_terms}
- final_report: {message}

CRITICAL RULES:
- JSON only, no markdown
- One tool per response
- Never skip build_repo_map — it reveals the actual importable module names
- For test_import: use the 'importable_modules' or 'package_roots' from build_repo_map result (e.g. 'sam2'), NOT the pip package name (e.g. NOT 'medsam2')
- Never guess paths, use resolve_path
- Never repeat failed actions — change strategy immediately
- NEVER use run_script_help on .sh files (it runs python which fails on bash)
- To execute download.sh → use run_download_script
- To read download.sh → use read_file
- Do NOT call build_repo_map or install_editable more than once if it already succeeded
- run_download_script automatically checks for existing checkpoint files before downloading.
- If checkpoints already exist and expected_resources are verified, it skips the download.
- You do NOT need to manually check if files exist before calling run_download_script — the tool handles it.
- Only pass repo_path to run_download_script. Do NOT pass script_path=null or expected_resources=null.
- Correct usage: {"tool":"run_download_script","args":{"repo_path":"/path/to/repo"}}
"""


# ═══════════════════════════════════════════════════════════════
# AGENT LOOP
# ═══════════════════════════════════════════════════════════════

def compact_tool_result(result: dict, max_chars: int = 1200):
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= max_chars:
        return result
    compact = {
        "success": result.get("success"),
        "status": result.get("status"),
        "error": result.get("error"),
    }
    for key in ["env_path", "summary", "entry_points", "configs_found",
                "checkpoints_found", "config_references_in_scripts",
                "best_match", "resolved", "ready", "missing",
                "importable_modules", "package_roots"]:
        if key in result:
            compact[key] = result[key]
    if "content" in result:
        compact["content_preview"] = result["content"][:600]
    inner = result.get("result", {})
    if isinstance(inner, dict):
        compact["returncode"] = inner.get("returncode")
        compact["stdout_tail"] = (inner.get("stdout") or "")[-400:]
        compact["stderr_tail"] = (inner.get("stderr") or "")[-400:]
    return compact


def build_agent_messages(system_prompt, compact_report, trace, memory: AgentMemory, max_recent_steps=4):
    recent_steps = trace.get("steps", [])[-max_recent_steps:]
    step_summaries = []
    for step in recent_steps:
        summary = {
            "step": step.get("step"),
            "tool": step.get("tool"),
            "tool_result": compact_tool_result(step.get("tool_result", {})),
        }
        if not step.get("tool_result", {}).get("success"):
            summary["FAILED"] = True
            summary["error"] = step.get("tool_result", {}).get("error")
        step_summaries.append(summary)

    # Memory context — always injected, never lost
    memory_context = memory.to_context_string()

    return [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                "Goal: set up this repository and determine inference readiness.\n\n"
                f"{memory_context}\n\n"
                f"Repository report:\n{json.dumps(compact_report, ensure_ascii=False)}\n\n"
                f"Recent steps:\n{json.dumps(step_summaries, ensure_ascii=False)}\n\n"
                "Return next tool call as raw JSON: {observation, plan, tool, args, if_fails}"
            ),
        },
    ]


def update_memory_from_result(memory: AgentMemory, tool: str, args: dict, result: dict):
    """Update memory after each successful tool call."""
    if not result.get("success"):
        memory.add_error(tool, result.get("error", "unknown"))
        return

    if tool == "inspect_repo_state":
        memory.mark_completed("inspect_repo_state")
        if args.get("repo_path"):
            memory.set_repo_path(str(Path(args["repo_path"]).resolve()))
        important = result.get("important_files", {})
        memory.set_discovered("has_requirements_txt", important.get("requirements.txt", False))
        memory.set_discovered("has_setup_py", important.get("setup.py", False))
        memory.set_discovered("has_pyproject_toml", important.get("pyproject.toml", False))

    elif tool == "read_file" and "README" in args.get("file_path", "").upper():
        memory.mark_completed("read_readme")

    elif tool == "build_repo_map":
        memory.mark_completed("build_repo_map")
        memory.set_discovered("importable_modules", result.get("importable_modules", []))
        memory.set_discovered("package_roots", result.get("package_roots", []))
        memory.set_discovered("entry_points", result.get("entry_points", []))
        memory.set_discovered("shell_scripts", result.get("shell_scripts", []))
        memory.set_discovered("has_download_sh", "download.sh" in result.get("shell_scripts", []))
        configs = [c["path"] for c in result.get("configs_found", [])]
        memory.set_discovered("config_files", configs)
        checkpoints = [c["path"] for c in result.get("checkpoints_found", [])]
        memory.set_discovered("checkpoint_files", checkpoints)

    elif tool == "create_venv":
        memory.mark_completed("create_venv")
        env_path = result.get("env_path", "")
        if env_path:
            memory.set_env_path(env_path)

    elif tool == "upgrade_pip":
        memory.mark_completed("upgrade_pip")

    elif tool == "install_editable":
        memory.mark_completed("install_editable")

    elif tool == "install_requirements":
        memory.mark_completed("install_requirements")

    elif tool == "run_download_script":
        memory.mark_completed("run_download_script")
        post_ckpts = result.get("post_download_checkpoints", [])
        if post_ckpts:
            memory.set_discovered("checkpoint_files", [c["path"] for c in post_ckpts])


    elif tool == "test_import":
        import_name = args.get("import_name", "")
        memory.add_import_result(import_name, result.get("success", False))

    elif tool == "verify_repo_resources":
        if result.get("ready"):
            memory.mark_completed("verify_resources")


def _normalize_tool_args(tool: str, args: dict, repo_path: str, repo_name: str, memory: AgentMemory):
    """Normalize model-provided args so tools get absolute, canonical paths."""
    normalized = dict(args or {})

    # Canonical repo path
    canonical_repo = ""
    if repo_path:
        canonical_repo = str(Path(repo_path).resolve())
    elif memory.get_repo_path():
        canonical_repo = str(Path(memory.get_repo_path()).resolve())

    required_args = set(TOOL_REQUIRED_ARGS.get(tool, []))

    if "repo_path" in required_args and canonical_repo and (not normalized.get("repo_path")):
        normalized["repo_path"] = canonical_repo
    elif normalized.get("repo_path"):
        normalized["repo_path"] = str(Path(str(normalized["repo_path"])).expanduser().resolve())

    if "repo_name" in required_args and not normalized.get("repo_name"):
        normalized["repo_name"] = str(repo_name or "unknown_repo")

    # Canonical env path (workspace/envs/<safe_repo_name>)
    memory_env = memory.get_env_path() or ""
    fallback_env = str((WORKSPACE_ENVS / safe_name(str(repo_name or "unknown_repo"))).resolve())
    canonical_env = memory_env or fallback_env

    if tool in {"upgrade_pip", "install_requirements", "install_editable", "install_pip_packages", "pip_check", "test_import", "run_script_help"}:
        env_arg = normalized.get("env_path")
        if not env_arg:
            normalized["env_path"] = canonical_env
        else:
            normalized["env_path"] = str(Path(str(env_arg)).expanduser().resolve())

    # Remove nullable optional fields that commonly break tool internals.
    if tool == "run_download_script":
        if normalized.get("script_path") is None:
            normalized.pop("script_path", None)
        if normalized.get("expected_resources") is None:
            normalized.pop("expected_resources", None)
        if normalized.get("timeout") is None:
            normalized.pop("timeout", None)

    return normalized

def action_signature(action: dict):
    return json.dumps({"tool": action.get("tool"), "args": action.get("args", {})}, sort_keys=True)


def repeated_action_count(trace: dict, action: dict):
    sig = action_signature(action)
    count = 0
    for step in reversed(trace.get("steps", [])):
        if action_signature({"tool": step.get("tool"), "args": step.get("args", {})}) == sig:
            count += 1
        else:
            break
    return count


# FIX: Check if a tool already succeeded in the trace
def tool_already_succeeded(trace: dict, tool_name: str) -> bool:
    for step in trace.get("steps", []):
        if step.get("tool") == tool_name and step.get("tool_result", {}).get("success"):
            return True
    return False


def ask_agent_next_action(messages):
    response = client.chat.completions.create(
        model="local-model", messages=messages, temperature=0.0, max_tokens=500,
    )
    raw = response.choices[0].message.content.strip()
    try:
        return extract_json_from_model_output(raw), raw
    except Exception:
        # FIX: Repair message matches the SIMPLE format from system prompt
        repair_messages = messages + [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": (
                    "Invalid JSON. Return ONLY raw JSON with these keys: "
                    "observation, plan, tool, args, if_fails. "
                    "Example: {\"observation\":\"...\",\"plan\":\"...\",\"tool\":\"inspect_repo_state\",\"args\":{\"repo_path\":\"...\"},\"if_fails\":\"...\"}"
                ),
            },
        ]
        repair_response = client.chat.completions.create(
            model="local-model", messages=repair_messages, temperature=0.0, max_tokens=350,
        )
        repaired = repair_response.choices[0].message.content.strip()
        try:
            return extract_json_from_model_output(repaired), repaired
        except Exception:
            # FIX: Fallback uses the SIMPLE format matching system prompt
            return {
                "observation": "Model failed to return valid JSON after repair attempt.",
                "plan": "Stop safely and preserve context.",
                "tool": "final_report",
                "args": {"message": "Agent stopped: invalid JSON after retry."},
                "if_fails": "Manual intervention needed.",
            }, repaired


def should_finalize(memory: AgentMemory, trace: dict):
    """
    Deterministic stopping condition.
    If core setup + resource verification are done, stop asking the LLM
    and emit final_report.
    """

    setup_done = (
        memory.is_completed("inspect_repo_state")
        and memory.is_completed("read_readme")
        and memory.is_completed("build_repo_map")
        and memory.is_completed("create_venv")
        and memory.is_completed("upgrade_pip")
        and memory.is_completed("install_editable")
    )

    imports = getattr(memory, "state", {}).get("imports", {})
    import_ok = any(v is True for v in imports.values())

    download_done = memory.is_completed("run_download_script")
    resources_done = memory.is_completed("verify_resources")

    if setup_done and import_ok and resources_done:
        return True, (
            "Core setup is complete: repo inspected, README read, repo map built, "
            "venv created, pip upgraded, editable install completed, import test passed, "
            "and resources were verified. Stopping to avoid repeated actions."
        )

    if setup_done and import_ok and download_done:
        return True, (
            "Core setup and checkpoint download are complete. Resource verification was attempted. "
            "Stopping to avoid repeated setup loops. Inference should be handled by the next stage."
        )

    return False, ""


def run_agent(repo_report_path: str, max_steps: int = 20):

    
    repo_report = load_repo_report(repo_report_path)
    compact = compact_repo_report(repo_report)
    repo_name = compact.get("repo_name")
    repo_path = compact.get("repo_path")
    memory_repo_name = safe_name(str(repo_name or "unknown_repo"))
    memory = AgentMemory(MEMORY_DIR, memory_repo_name)
    if repo_path:
        memory.set_repo_path(str(repo_path))

    trace = {
        "repo_report_path": repo_report_path,
        "repo_name": repo_name,
        "repo_path": repo_path,
        "steps": [],
        "final_status": "unknown",
        "reasoning_chain": [],
    }

    stagnation_hits = 0
    consecutive_failures = 0

    for step_idx in range(1, max_steps + 1):
        messages = build_agent_messages(SYSTEM_PROMPT, compact, trace, memory, max_recent_steps=4)
        action, raw = ask_agent_next_action(messages)

        if not isinstance(action, dict):
            action = {}
        action_args = action.get("args", {})
        if not isinstance(action_args, dict):
            action_args = {}
        action["args"] = _normalize_tool_args(action.get("tool", ""), action_args, repo_path, repo_name, memory)

        # FIX: Extract reasoning safely — handle ANY format
        observation = action.get("observation", "")
        if isinstance(observation, dict):
            observation = observation.get("current_understanding", str(observation))
        if not observation:
            thinking = action.get("thinking", {})
            if isinstance(thinking, dict):
                observation = thinking.get("current_understanding", "")
            elif isinstance(thinking, str):
                observation = thinking

        plan = action.get("plan", "")
        if isinstance(plan, dict):
            plan = plan.get("reasoning", str(plan))
        if not plan:
            decision = action.get("decision", {})
            if isinstance(decision, dict):
                plan = decision.get("reasoning", "")
            elif isinstance(decision, str):
                plan = decision

        if_fails = action.get("if_fails", "")
        if isinstance(if_fails, dict):
            if_fails = if_fails.get("if_fails_then", str(if_fails))
        if not if_fails:
            fp = action.get("failure_plan", {})
            if isinstance(fp, dict):
                if_fails = fp.get("if_fails_then", "")
            elif isinstance(fp, str):
                if_fails = fp

        # Log reasoning
        trace["reasoning_chain"].append({
            "step": step_idx,
            "observation": str(observation)[:200],
            "plan": str(plan)[:200],
            "if_fails": str(if_fails)[:150],
        })

        # Print reasoning
        print(f"\n{'='*60}")
        print(f"[Step {step_idx}]")
        print(f"  📖 OBSERVATION: {str(observation)[:200]}")
        print(f"  📋 PLAN: {str(plan)[:200]}")
        print(f"  🔄 IF FAILS: {str(if_fails)[:150]}")
        print(f"  🔧 TOOL: {action.get('tool')} | ARGS: {list(action.get('args', {}).keys())}")
        print(f"{'='*60}")

        # Validate
        valid, reason = validate_tool_call(action)
        if not valid:
            tool_result = {"success": False, "error": reason}
            stagnation_hits += 1
            consecutive_failures += 1
            print(f"  ⚠ VALIDATION FAILED: {reason}")
        elif repeated_action_count(trace, action) >= 2:
            tool_result = {"success": False, "error": "Repeated action. Use a different tool or finalize."}
            stagnation_hits += 1
            consecutive_failures += 1
            print(f"  ⚠ REPEATED ACTION")
        else:
            tool = action["tool"]
            args = action.get("args", {})
            memory_step_alias = {
                "verify_repo_resources": "verify_resources",
            }
            memory_step_name = memory_step_alias.get(tool, tool)

            # FIX: Prevent re-running tools that already succeeded
            no_repeat_tools = {
                "build_repo_map",
                "install_editable",
                "create_venv",
                "upgrade_pip",
                "run_download_script",
                "verify_repo_resources",
            }
            if tool in no_repeat_tools and (
                tool_already_succeeded(trace, tool) or memory.is_completed(memory_step_name)
            ):
                tool_result = {
                    "success": True,
                    "status": "already_completed",
                    "note": f"{tool} already succeeded earlier. Move to next step.",
                }
                print(f"  ⏭ SKIPPED (already succeeded): {tool}")
            # FIX: Catch .sh files in run_script_help
            elif tool == "run_script_help" and args.get("script_path", "").endswith(".sh"):
                tool_result = {
                    "success": False,
                    "error": (
                        f"Cannot use run_script_help on '{args.get('script_path')}'. "
                        "Use 'run_download_script' for .sh files or 'read_file' to inspect."
                    ),
                }
                print(f"  🛑 CORRECTED: run_script_help cannot run .sh files.")
            else:
                tool_result = TOOL_MAP[tool](**args)

            update_memory_from_result(memory, tool, args, tool_result)

            if tool_result.get("success"):
                stagnation_hits = max(0, stagnation_hits - 1)
                consecutive_failures = 0
                print(f"  ✓ SUCCESS")
            else:
                consecutive_failures += 1
                print(f"  ✗ FAILED: {tool_result.get('error', 'unknown')[:100]}")

        if consecutive_failures >= 3:
            print(f"  🔄 FAILURE RECOVERY ACTIVE (consecutive: {consecutive_failures})")

        trace["steps"].append({
            "step": step_idx,
            "raw_model_output": raw,
            "tool": action.get("tool"),
            "args": action.get("args"),
            "tool_result": tool_result,
            "observation": str(observation)[:200],
            "plan": str(plan)[:200],
            "consecutive_failures_at_step": consecutive_failures,
        })

        if action.get("tool") == "final_report" or tool_result.get("final"):
            trace["final_status"] = "completed"
            trace["final_message"] = tool_result.get("message", "")
            return trace

        if stagnation_hits >= 5:
            trace["final_status"] = "stopped_stagnation"
            trace["final_message"] = f"Agent stopped. Last observation: {str(observation)[:200]}"
            return trace

    trace["final_status"] = "max_steps_reached"
    return trace


# ═══════════════════════════════════════════════════════════════
# REPORTING
# ═══════════════════════════════════════════════════════════════

def load_repo_report(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def compact_repo_report(repo_report: dict):
    return {
        "repo_name": repo_report.get("repo_name"),
        "repo_url": repo_report.get("repo_url"),
        "repo_path": repo_report.get("repo_path"),
        "clone_status": repo_report.get("clone_status"),
        "readme_found": repo_report.get("readme_found"),
        "dependency_files": repo_report.get("dependency_files", {}),
        "weights": repo_report.get("weights", {}),
        "commands": repo_report.get("commands", {}),
        "structure": {
            "likely_entrypoints": repo_report.get("structure", {}).get("likely_entrypoints", [])[:10],
        },
        "readiness_score": repo_report.get("readiness_score"),
    }


def write_reasoning_report(trace: dict, out_path: str):
    lines = [f"# Agent Reasoning Report: {trace.get('repo_name')}", ""]
    lines.append(f"Final status: **{trace.get('final_status')}**\n")
    if trace.get("final_message"):
        lines.append(f"## Result\n\n{trace['final_message']}\n")

    lines.append("## Reasoning Chain\n")
    for entry in trace.get("reasoning_chain", []):
        lines.append(f"### Step {entry['step']}")
        lines.append(f"- **Observation:** {entry.get('observation', 'N/A')}")
        lines.append(f"- **Plan:** {entry.get('plan', 'N/A')}")
        if entry.get("if_fails"):
            lines.append(f"- **If fails:** {entry['if_fails']}")
        lines.append("")

    lines.append("## Step Details\n")
    for step in trace.get("steps", []):
        result = step.get("tool_result", {})
        status = "✓" if result.get("success") else "✗"
        lines.append(f"### {status} Step {step['step']}: `{step['tool']}`\n")
        lines.append(f"**Observation:** {step.get('observation', 'N/A')}\n")
        lines.append(f"**Plan:** {step.get('plan', 'N/A')}\n")
        if not result.get("success"):
            lines.append(f"**Error:** {result.get('error', 'unknown')}\n")
        lines.append("---\n")

    Path(out_path).write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_report", required=True)
    parser.add_argument("--out", default="logs/agent_trace.json")
    parser.add_argument("--max_steps", type=int, default=20)
    args = parser.parse_args()

    result = run_agent(repo_report_path=args.repo_report, max_steps=args.max_steps)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\nSaved trace to {out_path}")

    md_out = out_path.with_name(out_path.stem + "_report.md")
    write_reasoning_report(result, str(md_out))
    print(f"Saved report to {md_out}")