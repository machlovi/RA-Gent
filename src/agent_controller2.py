"""
agent.py — Consolidated agentic loop for ML repository setup.
"""
import json
import re
import subprocess
import sys
import hashlib
from datetime import datetime, timezone
from pathlib import Path

from openai import OpenAI
from rag_agent.src.helper.tools import (
    tool_verify_resources,
    tool_verify_repo_resources,
    tool_analyze_python_script,
    tool_search_repo,
    tool_find_repo_files,
    tool_analyze_path_references,
    tool_resolve_candidate_resource,
    tool_inspect_directory_tree,
    resolve_resource_paths,
    tool_analyze_download_script,
    tool_post_download_scan
)
from rag_agent.src.helper.tool_resolve_from_map import *
from rag_agent.src.helper.tool_build_repo_map import tool_build_repo_map
from rag_agent.src.helper.agent_memory import AgentMemory

# ═══════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════
BASE_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_REPOS = BASE_DIR / "workspace" / "repos"
WORKSPACE_ENVS = BASE_DIR / "workspace" / "envs"
LOG_DIR = BASE_DIR / "logs"
MODEL_STATE_DIR = LOG_DIR / "model_states"
REPO_MAPS_DIR = BASE_DIR / "workspace" / "repo_maps"
MEMORY_DIR = BASE_DIR / "workspace" / "agent_memory"

for d in [WORKSPACE_REPOS, WORKSPACE_ENVS, LOG_DIR, MODEL_STATE_DIR, REPO_MAPS_DIR, MEMORY_DIR]:
    d.mkdir(parents=True, exist_ok=True)

client = OpenAI(base_url="http://127.0.0.1:8001/v1", api_key="not-needed")


# ═══════════════════════════════════════════════════════════════
# REPO MAP CACHE
# ═══════════════════════════════════════════════════════════════
_ACTIVE_REPO_MAP = {}


def _repo_map_path(repo_name: str) -> Path:
    return REPO_MAPS_DIR / f"{safe_name(repo_name)}.json"


def _load_repo_map(repo_name: str) -> dict:
    global _ACTIVE_REPO_MAP
    if _ACTIVE_REPO_MAP.get("repo_name") == repo_name:
        return _ACTIVE_REPO_MAP
    path = _repo_map_path(repo_name)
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
    path = _repo_map_path(repo_name)
    try:
        path.write_text(json.dumps(repo_map, indent=2, ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════
# UTILITIES
# ═══════════════════════════════════════════════════════════════
def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)


def run_command(cmd, cwd=None, timeout=3600):
    try:
        result = subprocess.run(cmd, cwd=cwd, text=True, capture_output=True, timeout=timeout)
        return {
            "cmd": cmd, "cwd": str(cwd) if cwd else "",
            "returncode": result.returncode, "success": result.returncode == 0,
            "stdout": result.stdout[-6000:], "stderr": result.stderr[-6000:],
        }
    except subprocess.TimeoutExpired as e:
        return {
            "cmd": cmd, "cwd": str(cwd) if cwd else "",
            "returncode": -1, "success": False,
            "stdout": (e.stdout or "")[-6000:], "stderr": (e.stderr or "")[-6000:],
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
    # Try to find the last complete JSON object (more robust than first)
    matches = list(re.finditer(r"\{", text))
    for m in reversed(matches):
        try:
            return json.loads(text[m.start():])
        except Exception:
            continue
    # Fallback: greedy match
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))
    raise ValueError("No valid JSON object found.")


# ═══════════════════════════════════════════════════════════════
# TOOL IMPLEMENTATIONS (local to agent)
# ═══════════════════════════════════════════════════════════════
def tool_inspect_repo_state(repo_path: str):
    repo_path = Path(repo_path)
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    important = {}
    for name in ["README.md", "readme.md", "requirements.txt", "environment.yml",
                 "environment.yaml", "pyproject.toml", "setup.py", "Dockerfile"]:
        important[name] = (repo_path / name).exists()
    py_files = []
    for p in repo_path.rglob("*.py"):
        if ".git" not in p.parts:
            py_files.append(str(p.relative_to(repo_path)))
        if len(py_files) >= 30:
            break
    return {"success": True, "repo_path": str(repo_path), "important_files": important, "sample_python_files": py_files}


def tool_read_file(repo_path: str, file_path: str, max_chars: int = 5000):
    repo_path = Path(repo_path).resolve()
    target = (repo_path / file_path).resolve()
    if not str(target).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not target.exists():
        return {"success": False, "error": f"File not found: {file_path}"}
    if not target.is_file():
        return {"success": False, "error": f"Not a file: {file_path}"}
    allowed_suffixes = {".md", ".txt", ".py", ".toml", ".yml", ".yaml", ".sh", ".cfg", ".ini", ".rst", ".json"}
    if target.suffix.lower() not in allowed_suffixes and target.name.lower() not in {"dockerfile", "makefile"}:
        return {"success": False, "error": f"File type not allowed: {target.suffix}"}
    try:
        text = target.read_text(errors="ignore")
    except Exception as e:
        return {"success": False, "error": str(e)}
    return {
        "success": True, "file_path": file_path,
        "chars_returned": min(len(text), max_chars), "truncated": len(text) > max_chars,
        "content": text[:max_chars],
    }


def tool_list_repo_files(repo_path: str, max_files: int = 200):
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    files = []
    allowed_suffixes = {".md", ".txt", ".py", ".toml", ".yml", ".yaml", ".sh", ".cfg", ".ini", ".rst", ".json"}
    for path in repo_path.rglob("*"):
        if ".git" in path.parts or not path.is_file():
            continue
        if path.suffix.lower() in allowed_suffixes or path.name.lower() in {"dockerfile", "makefile"}:
            files.append(str(path.relative_to(repo_path)))
        if len(files) >= max_files:
            break
    priority = [f for f in files if any(x in f.lower() for x in [
        "readme", "requirements", "environment", "pyproject", "setup.py",
        "install", "demo", "infer", "predict", "example"
    ])]
    normal = [f for f in files if f not in priority]
    return {"success": True, "priority_files": priority[:80], "other_files": normal[:120]}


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
    result = run_command([str(python_bin), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], timeout=1200)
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
    # Validate packages against repo declarations
    blocked = []
    for p in packages:
        allowed, _ = _is_package_allowed(p, repo_path)
        if not allowed:
            blocked.append(p)
    if blocked:
        return {"success": False, "error": f"Packages not in repo dependencies: {blocked}"}
    cmd = [str(pip_bin), "install"] + packages
    if index_url:
        allowed_indexes = {"https://download.pytorch.org/whl/cu124", "https://download.pytorch.org/whl/cu126"}
        if index_url not in allowed_indexes:
            return {"success": False, "error": f"Unapproved index_url: {index_url}"}
        cmd += ["--index-url", index_url]
    result = run_command(cmd, timeout=7200)
    return {"success": result["success"], "result": result}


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
    if not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", import_name):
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
    if script.suffix != ".py":
        return {"success": False, "error": "run_script_help only works on .py files. Use read_file for .sh files."}
    if "train" in script_path.lower():
        return {"success": False, "error": "Training scripts are blocked."}
    result = run_command([str(python_bin), str(script), "--help"], cwd=str(repo_path), timeout=600)
    return {"success": result["success"], "script_path": script_path, "result": result}

def tool_run_download_script(
    repo_path: str, script_path: str = "download.sh",
    timeout: int = 1800, expected_resources: dict = None, force: bool = False,
):
    """Smart download: analyze → snapshot → execute → scan → report."""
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

    # ── STEP 1: ANALYZE the script to understand what it will do ──
    analysis = tool_analyze_download_script(str(repo_path), script_path)
    script_understanding = {}
    if analysis.get("success"):
        script_understanding = {
            "tools_used": analysis.get("download_tools_detected", []),
            "urls": analysis.get("urls_found", [])[:5],
            "predicted_outputs": analysis.get("predicted_output_locations", []),
            "already_exist": analysis.get("files_already_exist", []),
        }
        # If all predicted outputs already exist, skip
        if analysis.get("files_already_exist") and not analysis.get("files_missing") and not force:
            return {
                "success": True,
                "status": "skipped_files_already_exist",
                "script_understanding": script_understanding,
                "existing_files": analysis["files_already_exist"],
            }

    # ── STEP 2: SNAPSHOT — what checkpoints exist before download ──
    pre_scan = tool_post_download_scan(str(repo_path))
    before_files = [f["relative_path"] for f in pre_scan.get("all_checkpoint_files", [])]

    # ── STEP 3: PRE-CHECK with expected_resources ──
    if expected_resources:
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
                        "script_understanding": script_understanding,
                    }

    # ── STEP 4: SAFETY CHECK ──
    try:
        script_text = script.read_text(errors="ignore").lower()
    except Exception as e:
        return {"success": False, "error": f"Failed to read script: {e}"}
    for token in ["rm -rf /", "mkfs", "shutdown", "reboot", "sudo "]:
        if token in script_text:
            return {"success": False, "error": f"Blocked dangerous content: {token}"}

    # ── STEP 5: EXECUTE ──
    safe_timeout = max(60, min(int(timeout), 7200))
    result = run_command(["bash", str(script)], cwd=str(repo_path), timeout=safe_timeout)

    # ── STEP 6: POST-SCAN — what appeared? ──
    post_scan = tool_post_download_scan(str(repo_path), before_files=before_files)

    # ── STEP 7: REBUILD REPO MAP with new files ──
    if result["success"]:
        repo_name = repo_path.name
        rebuild = tool_build_repo_map(str(repo_path))
        if rebuild.get("success"):
            _save_repo_map(repo_name, rebuild["repo_map"])

    # ── STEP 8: VERIFY expected resources ──
    verification = None
    if expected_resources:
        verification = tool_verify_resources(expected_resources)

    # ── STEP 9: BUILD COMPREHENSIVE REPORT ──
    return {
        "success": result["success"],
        "status": "success" if result["success"] else "failed",
        "script_understanding": script_understanding,
        "result": {
            "returncode": result.get("returncode"),
            "stdout_tail": result.get("stdout", "")[-800:],
            "stderr_tail": result.get("stderr", "")[-800:],
        },
        "pre_download_checkpoints": len(before_files),
        "post_download_checkpoints": post_scan.get("all_checkpoint_files", []),
        "newly_downloaded_files": post_scan.get("new_files", []),
        "new_files_count": post_scan.get("new_count", 0),
        "cache_directories": post_scan.get("cache_directories", []),
        "verification": verification,
    }

def tool_build_and_store_repo_map(repo_path: str):
    result = tool_build_repo_map(repo_path)
    if not result.get("success"):
        return result
    repo_map = result.get("repo_map", {})
    repo_name = repo_map.get("repo_name", Path(repo_path).name)
    _save_repo_map(repo_name, repo_map)
    return {
        "success": True,
        "repo_name": repo_name,
        "summary": repo_map.get("summary", {}),
        "entry_points": [ep.get("relative_path") for ep in repo_map.get("entry_points", [])[:20]],
        "configs_found": [c.get("relative_path") for c in repo_map.get("configs", [])[:50]],
        "checkpoints_found": [c.get("relative_path") for c in repo_map.get("checkpoints", [])[:30]],
        "config_references_in_scripts": repo_map.get("config_references_in_scripts", {}),
        "checkpoint_references_in_scripts": repo_map.get("checkpoint_references_in_scripts", {}),
        "package_roots": repo_map.get("package_roots", []),
        "shell_scripts": [s["relative_path"] for s in repo_map.get("shell_scripts", [])],
        "note": "Repo map cached. Use resolve_from_map for path lookups.",
    }


def tool_resolve_from_map_cached(repo_path: str, reference: str, resource_type: str = "any"):
    repo_name = Path(repo_path).resolve().name
    repo_map = _load_repo_map(repo_name)
    if not repo_map:
        return {"success": False, "error": "No cached repo map found. Call build_repo_map first."}
    return tool_resolve_from_map(repo_map=repo_map, reference=reference, resource_type=resource_type)


def tool_final_report(message: str):
    return {"success": True, "final": True, "message": message}


# ═══════════════════════════════════════════════════════════════
# DEPENDENCY VALIDATION
# ═══════════════════════════════════════════════════════════════
def _extract_repo_declared_dependencies(repo_path: str):
    repo_path = Path(repo_path)
    deps = set()
    for req_file in ["requirements.txt", "setup.py", "pyproject.toml"]:
        path = repo_path / req_file
        if not path.exists():
            continue
        text = path.read_text(errors="ignore")
        if req_file == "requirements.txt":
            for line in text.splitlines():
                clean = line.strip()
                if not clean or clean.startswith(("#", "-r", "--", "git+", "http")):
                    continue
                deps.add(clean.split("#")[0].strip())
        else:
            matches = re.findall(r'["\']([A-Za-z0-9_.-]+(?:[<>=!~]=?[^"\']*)?)["\']', text)
            for m in matches:
                if re.match(r"^[A-Za-z0-9_.-]+([<>=!~]=?.*)?$", m) and "/" not in m and len(m) < 80:
                    deps.add(m)
    return deps


def _is_package_allowed(package: str, repo_path: str):
    lowered = package.lower().strip()
    for bad in ["git+", "http://", "https://", "-r", "--extra-index-url"]:
        if bad in lowered:
            return False, "Unsafe spec"
    declared = _extract_repo_declared_dependencies(repo_path)
    pkg_base = re.split(r"[<>=!~]", package)[0].strip().lower().replace("_", "-")
    declared_bases = {re.split(r"[<>=!~]", d)[0].strip().lower().replace("_", "-") for d in declared}
    if pkg_base in declared_bases:
        return True, "In repo deps"
    return False, "Not in repo deps"


# ═══════════════════════════════════════════════════════════════
# TOOL REGISTRY
# ═══════════════════════════════════════════════════════════════
TOOL_MAP = {
    "inspect_repo_state": tool_inspect_repo_state,
    "list_repo_files": tool_list_repo_files,
    "read_file": tool_read_file,
    "build_repo_map": tool_build_and_store_repo_map,
    "resolve_from_map": tool_resolve_from_map_cached,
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
    "find_repo_files": tool_find_repo_files,
    "analyze_path_references": tool_analyze_path_references,
    "resolve_candidate_resource": tool_resolve_candidate_resource,
    "inspect_directory_tree": tool_inspect_directory_tree,
    "final_report": tool_final_report,
    "analyze_download_script": tool_analyze_download_script,
    "post_download_scan": tool_post_download_scan,
}

TOOL_REQUIRED_ARGS = {
    "inspect_repo_state": ["repo_path"],
    "list_repo_files": ["repo_path"],
    "read_file": ["repo_path", "file_path"],
    "build_repo_map": ["repo_path"],
    "resolve_from_map": ["repo_path", "reference"],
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
    "find_repo_files": ["repo_path", "patterns"],
    "analyze_path_references": ["repo_path", "script_path"],
    "resolve_candidate_resource": ["repo_path", "resource_value"],
    "inspect_directory_tree": ["repo_path"],
    "final_report": ["message"],
    "analyze_download_script": ["repo_path"],
    "post_download_scan": ["repo_path"],
}


# ═══════════════════════════════════════════════════════════════
# VALIDATION & NORMALIZATION
# ═══════════════════════════════════════════════════════════════
def validate_tool_call(tool_call: dict):
    if not isinstance(tool_call, dict):
        return False, "Tool call must be a JSON object."
    tool = tool_call.get("tool")
    args = tool_call.get("args", {})
    if tool not in TOOL_MAP:
        return False, f"Unknown tool: {tool}"
    if not isinstance(args, dict):
        return False, "args must be an object."
    if tool == "run_download_script" and args.get("force") is True:
        return False, "force=true is not allowed."
    # Require at least SOME reasoning (flexible about format)
    has_reasoning = bool(
        tool_call.get("observation") or tool_call.get("plan") or
        tool_call.get("decision") or tool_call.get("thinking")
    )
    if not has_reasoning:
        return False, "Must include 'observation' or 'plan'."
    # Check required args
    for key in TOOL_REQUIRED_ARGS.get(tool, []):
        if key not in args:
            return False, f"Missing arg '{key}' for '{tool}'."
    return True, ""

def _normalize_tool_args(tool: str, args: dict, repo_path: str, repo_name: str, memory: AgentMemory):
    """Normalize model-provided args to absolute canonical paths."""
    normalized = dict(args or {})

    # ── Fix common argument name mismatches from the model ──
    ARG_ALIASES = {
        "inspect_directory_tree": {"path": "dir_path", "directory": "dir_path", "dir": "dir_path"},
        "read_file": {"filepath": "file_path", "path": "file_path"},
        "run_download_script": {"script": "script_path"},
        "test_import": {"module": "import_name", "name": "import_name"},
        "find_repo_files": {"pattern": "patterns"},
    }
    
    aliases = ARG_ALIASES.get(tool, {})
    for wrong_name, correct_name in aliases.items():
        if wrong_name in normalized and correct_name not in normalized:
            normalized[correct_name] = normalized.pop(wrong_name)

    # ── Fix patterns as string → list ──
    if tool == "find_repo_files" and isinstance(normalized.get("patterns"), str):
        normalized["patterns"] = [normalized["patterns"]]

    # ── Fix resources as list → reject early (model sometimes sends a list) ──
    if tool in ("verify_repo_resources", "verify_resources"):
        res = normalized.get("resources")
        if isinstance(res, list):
            # Convert list of paths to dict with index keys
            normalized["resources"] = {f"resource_{i}": v for i, v in enumerate(res) if v}

    # Canonical repo path
    canonical_repo = ""
    if repo_path:
        canonical_repo = str(Path(repo_path).resolve())
    elif memory.get_repo_path():
        canonical_repo = str(Path(memory.get_repo_path()).resolve())

    required_args = set(TOOL_REQUIRED_ARGS.get(tool, []))

    if "repo_path" in required_args:
        if not normalized.get("repo_path"):
            normalized["repo_path"] = canonical_repo
        else:
            normalized["repo_path"] = str(Path(str(normalized["repo_path"])).expanduser().resolve())

    if "repo_name" in required_args and not normalized.get("repo_name"):
        normalized["repo_name"] = str(repo_name or "unknown_repo")

    # Env path
    canonical_env = memory.get_env_path() or str((WORKSPACE_ENVS / safe_name(str(repo_name or "unknown"))).resolve())
    if tool in {"upgrade_pip", "install_requirements", "install_editable", "install_pip_packages",
                "pip_check", "test_import", "run_script_help"}:
        if not normalized.get("env_path"):
            normalized["env_path"] = canonical_env
        else:
            normalized["env_path"] = str(Path(str(normalized["env_path"])).expanduser().resolve())

    # Clean nullable fields for run_download_script
    if tool == "run_download_script":
        for key in ["script_path", "expected_resources", "timeout"]:
            if normalized.get(key) is None:
                normalized.pop(key, None)

    return normalized

# ═══════════════════════════════════════════════════════════════
# MEMORY UPDATE
# ═══════════════════════════════════════════════════════════════
def update_memory_from_result(memory: AgentMemory, tool: str, args: dict, result: dict):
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

    elif tool == "read_file" and "readme" in (args.get("file_path") or "").lower():
        memory.mark_completed("read_readme")

    elif tool == "build_repo_map":
        memory.mark_completed("build_repo_map")
        memory.set_discovered("importable_modules", result.get("package_roots", []))
        memory.set_discovered("package_roots", result.get("package_roots", []))
        memory.set_discovered("entry_points", result.get("entry_points", []))
        memory.set_discovered("shell_scripts", result.get("shell_scripts", []))
        memory.set_discovered("has_download_sh", "download.sh" in result.get("shell_scripts", []))
        memory.set_discovered("config_files", result.get("configs_found", []))
        memory.set_discovered("checkpoint_files", result.get("checkpoints_found", []))

    elif tool == "create_venv":
        memory.mark_completed("create_venv")
        if result.get("env_path"):
            memory.set_env_path(result["env_path"])

    elif tool == "upgrade_pip":
        memory.mark_completed("upgrade_pip")

    elif tool == "install_editable":
        memory.mark_completed("install_editable")

    elif tool == "install_requirements":
        memory.mark_completed("install_requirements")

    elif tool == "run_download_script":
        memory.mark_completed("run_download_script")

    elif tool == "test_import":
        import_name = args.get("import_name", "")
        memory.add_import_result(import_name, True)

    elif tool in ("verify_repo_resources", "verify_resources"):
        ready = result.get("ready", False)
        missing = result.get("missing", [])
        memory.set_resource_verification(ready, missing)

    elif tool == "run_download_script":
        memory.mark_completed("run_download_script")
        # Store ALL discovered checkpoint locations
        post_ckpts = result.get("post_download_checkpoints", [])
        if post_ckpts:
            memory.set_discovered("checkpoint_files", [c["relative_path"] for c in post_ckpts])
            memory.set_discovered("checkpoint_absolute_paths", [c["absolute_path"] for c in post_ckpts])
        new_files = result.get("newly_downloaded_files", [])
        if new_files:
            memory.set_discovered("newly_downloaded", [f["relative_path"] for f in new_files])
        # Store script understanding for debugging
        understanding = result.get("script_understanding", {})
        if understanding:
            memory.set_discovered("download_tools_used", understanding.get("tools_used", []))



# ═══════════════════════════════════════════════════════════════
# DETERMINISTIC STOP CONDITION
# ═══════════════════════════════════════════════════════════════
def should_finalize(memory: AgentMemory) -> tuple:
    """Check if we can stop without asking the model."""
    setup_done = (
        memory.is_completed("build_repo_map")
        and memory.is_completed("create_venv")
        and memory.is_completed("upgrade_pip")
        and (memory.is_completed("install_editable") or memory.is_completed("install_requirements"))
    )
    import_ok = any(v is True for v in memory.data.get("import_results", {}).values())
    resources_ready = memory.data.get("resources", {}).get("last_verification_ready") is True

    if setup_done and import_ok and resources_ready:
        return True, (
            "Setup complete: venv created, packages installed, imports verified, "
            "resources confirmed. Ready for inference."
        )

    download_done = memory.is_completed("run_download_script")
    if setup_done and import_ok and download_done and memory.is_completed("verify_resources"):
        return True, "Setup and download complete. Resources verified."

    return False, ""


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
7. run_download_script (if download.sh exists) — automatically analyzes script and scans for files
8. verify_repo_resources (use absolute paths from run_download_script result)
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
- run_script_help: {repo_path, env_path, script_path} — PYTHON FILES ONLY
- run_download_script: {repo_path} — analyzes, executes, and scans automatically
- analyze_download_script: {repo_path} — understand download.sh without running it
- post_download_scan: {repo_path} — find checkpoint files after download
- verify_repo_resources: {repo_path, resources}
- analyze_python_script: {repo_path, script_path}
- search_repo: {repo_path, query_terms}
- final_report: {message}
CRITICAL RULES:
- JSON only, no markdown
- One tool per response
- Never skip build_repo_map
- For test_import: use 'package_roots' from build_repo_map (e.g. 'sam2'), NOT pip name
- Never guess paths, use resolve_path
- Never repeat failed actions
- NEVER use run_script_help on .sh files
- run_download_script AUTOMATICALLY: analyzes the script, takes before/after snapshot, reports ALL found files with absolute paths
- After run_download_script, use the 'post_download_checkpoints' or 'newly_downloaded_files' from the result for verify_repo_resources
- If run_download_script shows new_files_count=0 but success=true, check 'cache_directories' — files may be in ~/.cache/
- Only pass repo_path to run_download_script. Do NOT pass script_path=null or expected_resources=null.
- verify_repo_resources requires resources as a DICT: {"checkpoint": "/absolute/path/to/file.pt"}
"""



# ═══════════════════════════════════════════════════════════════
# AGENT LOOP
# ═══════════════════════════════════════════════════════════════
def compact_tool_result(result: dict, max_chars: int = 1200):
    text = json.dumps(result, ensure_ascii=False)
    if len(text) <= max_chars:
        return result
    compact = {"success": result.get("success"), "status": result.get("status"), "error": result.get("error")}
    for key in ["env_path", "ready", "missing", "important_files", "package_roots",
                "importable_modules", "entry_points", "configs_found", "checkpoints_found",
                "shell_scripts"]:
        if key in result:
            compact[key] = result[key]
    if "content" in result:
        compact["content_preview"] = result["content"][:600]
    if "verification" in result and isinstance(result["verification"], dict):
        compact["verification"] = {"ready": result["verification"].get("ready"), "missing": result["verification"].get("missing", [])}
    inner = result.get("result", {})
    if isinstance(inner, dict):
        compact["returncode"] = inner.get("returncode")
        compact["stdout_tail"] = (inner.get("stdout") or "")[-400:]
        compact["stderr_tail"] = (inner.get("stderr") or "")[-400:]
    return compact


def build_agent_messages(system_prompt, compact_report, trace, memory: AgentMemory,
                          repo_map_hint: str = "", max_recent_steps: int = 4):
    recent_steps = trace.get("steps", [])[-max_recent_steps:]
    step_summaries = []
    for step in recent_steps:
        step_summaries.append({
            "step": step.get("step"),
            "tool": step.get("tool"),
            "tool_result": compact_tool_result(step.get("tool_result", {})),
        })

    memory_context = memory.to_context_string()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": (
            "Goal: set up this repository and verify inference readiness.\n\n"
            f"{memory_context}\n\n"
            f"Repository report:\n{json.dumps(compact_report, ensure_ascii=False)}\n\n"
            f"Repo map:\n{repo_map_hint or 'not yet built'}\n\n"
            f"Recent steps:\n{json.dumps(step_summaries, ensure_ascii=False)}\n\n"
            "Return next tool call as raw JSON."
        )},
    ]


def ask_agent_next_action(messages):
    response = client.chat.completions.create(
        model="local-model", messages=messages, temperature=0.0, max_tokens=500,
    )
    raw = response.choices[0].message.content.strip()
    try:
        return extract_json_from_model_output(raw), raw
    except Exception:
        # Repair attempt
        repair_messages = messages + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": (
                "Invalid JSON. Return ONLY raw JSON with keys: "
                "observation, decision, evidence, tool, args, risk, verification_next"
            )},
        ]
        repair_response = client.chat.completions.create(
            model="local-model", messages=repair_messages, temperature=0.0, max_tokens=350,
        )
        repaired = repair_response.choices[0].message.content.strip()
        try:
            return extract_json_from_model_output(repaired), repaired
        except Exception:
            return {
                "observation": "Model failed to return valid JSON.",
                "decision": "Stop safely.",
                "evidence": ["parse failure"],
                "tool": "final_report",
                "args": {"message": "Agent stopped: invalid JSON after retry."},
                "risk": "Cannot continue without parseable output.",
                "verification_next": "Manual review needed.",
            }, repaired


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


def tool_succeeded_in_trace(trace: dict, tool_name: str) -> bool:
    for step in trace.get("steps", []):
        if step.get("tool") == tool_name and step.get("tool_result", {}).get("success"):
            return True
    return False


# ═══════════════════════════════════════════════════════════════
# MAIN AGENT
# ═══════════════════════════════════════════════════════════════
def run_agent(repo_report_path: str, max_steps: int = 20):
    repo_report = load_repo_report(repo_report_path)
    compact = compact_repo_report(repo_report)
    repo_name = compact.get("repo_name")
    repo_path = compact.get("repo_path")

    memory = AgentMemory(MEMORY_DIR, safe_name(str(repo_name or "unknown")))
    if repo_path:
        memory.set_repo_path(str(Path(repo_path).resolve()))

    trace = {
        "repo_report_path": repo_report_path,
        "repo_name": repo_name,
        "repo_path": repo_path,
        "steps": [],
        "final_status": "unknown",
    }

    # ── BOOTSTRAP: Build repo map at step 0 ──
    repo_map_hint = ""
    if repo_path:
        bootstrap_result = tool_build_and_store_repo_map(repo_path)
        trace["steps"].append({
            "step": 0, "tool": "build_repo_map",
            "args": {"repo_path": repo_path},
            "tool_result": bootstrap_result,
        })
        update_memory_from_result(memory, "build_repo_map", {"repo_path": repo_path}, bootstrap_result)
        if bootstrap_result.get("success"):
            repo_map_hint = json.dumps({
                "entry_points": bootstrap_result.get("entry_points", [])[:8],
                "configs_found": bootstrap_result.get("configs_found", [])[:12],
                "checkpoints_found": bootstrap_result.get("checkpoints_found", [])[:12],
                "package_roots": bootstrap_result.get("package_roots", []),
                "shell_scripts": bootstrap_result.get("shell_scripts", []),
            }, ensure_ascii=False)

    stagnation_hits = 0

    for step_idx in range(1, max_steps + 1):
        # ── Deterministic stop ──
        done, done_msg = should_finalize(memory)
        if done:
            trace["final_status"] = "completed"
            trace["final_message"] = done_msg
            trace["steps"].append({
                "step": step_idx, "tool": "final_report",
                "args": {"message": done_msg},
                "tool_result": {"success": True, "final": True, "message": done_msg},
            })
            return trace

        # ── Ask LLM ──
        messages = build_agent_messages(SYSTEM_PROMPT, compact, trace, memory, repo_map_hint)
        action, raw = ask_agent_next_action(messages)

        if not isinstance(action, dict):
            action = {}
        action["args"] = _normalize_tool_args(
            action.get("tool", ""), action.get("args", {}),
            repo_path, repo_name, memory,
        )

        # ── Validate ──
        valid, reason = validate_tool_call(action)

        if not valid:
            tool_result = {"success": False, "error": reason}
            stagnation_hits += 1
        elif repeated_action_count(trace, action) >= 2:
            tool_result = {"success": False, "error": "Repeated action. Change strategy or finalize."}
            stagnation_hits += 1
        elif action.get("tool") in {"build_repo_map", "run_download_script"} and tool_succeeded_in_trace(trace, action["tool"]):
            tool_result = {"success": True, "status": "already_completed", "note": f"{action['tool']} already succeeded."}
            # Don't count as stagnation if it's just a skip
        else:
            # ── Execute ──
            tool = action["tool"]
            args = action.get("args", {})
            print(f"\n[Step {step_idx}] {tool}")
            print(f"  Obs: {str(action.get('observation', ''))[:150]}")
            # print(f"  Dec: {str(action.get('decision', ''))[:150]}")
            plan = action.get('plan') or action.get('decision') or ''
            print(f"  Plan: {str(plan)[:150]}")

            tool_result = TOOL_MAP[tool](**args)
            update_memory_from_result(memory, tool, args, tool_result)

            if tool_result.get("success"):
                stagnation_hits = max(0, stagnation_hits - 1)
                print(f"  ✓ SUCCESS")
            else:
                stagnation_hits += 1
                print(f"  ✗ FAILED: {str(tool_result.get('error', ''))[:100]}")

        # ── Record step ──
        trace["steps"].append({
            "step": step_idx,
            "raw_model_output": raw,
            "tool": action.get("tool"),
            "args": action.get("args"),
            "observation": action.get("observation"),
            "decision": action.get("decision"),
            "tool_result": tool_result,
        })

        # ── Check for termination ──
        if action.get("tool") == "final_report" or tool_result.get("final"):
            trace["final_status"] = "completed"
            trace["final_message"] = tool_result.get("message", "")
            return trace

        if stagnation_hits >= 5:
            trace["final_status"] = "stopped_stagnation"
            trace["final_message"] = "Agent stopped due to repeated failures."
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
        "structure": {
            "likely_entrypoints": repo_report.get("structure", {}).get("likely_entrypoints", [])[:10],
        },
        "readiness_score": repo_report.get("readiness_score"),
    }


def write_reasoning_report(trace: dict, out_path: str):
    lines = [f"# Agent Report: {trace.get('repo_name')}", ""]
    lines.append(f"Status: **{trace.get('final_status')}**\n")
    if trace.get("final_message"):
        lines.append(f"## Result\n{trace['final_message']}\n")
    lines.append("## Steps\n")
    for step in trace.get("steps", []):
        result = step.get("tool_result", {})
        status = "✓" if result.get("success") else "✗"
        lines.append(f"- {status} Step {step['step']}: `{step['tool']}`")
        if not result.get("success") and result.get("error"):
            lines.append(f"  Error: {result['error'][:100]}")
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