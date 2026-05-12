"""
helper/tools.py — Canonical tool implementations.
All tool functions live here. The agent imports from this module.
"""
import ast
import json
import re
from pathlib import Path


# ═══════════════════════════════════════════════════════════════
# RESOURCE VERIFICATION
# ═══════════════════════════════════════════════════════════════

def resolve_resource_paths(resources: dict, repo_path: str):
    """Convert relative resource paths to absolute paths relative to repo_path."""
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


def tool_verify_resources(resources: dict):
    """
    Verify that required resources exist on disk.
    Returns: {success, checks, missing, ready}
    """
    if not isinstance(resources, dict):
        return {"success": False, "error": "resources must be a dictionary."}

    checks = {}
    missing = []

    file_like_keys = {"checkpoint", "cfg", "df_path"}
    input_dir_like_keys = {"imgs_path"}
    output_dir_like_keys = {"output_dir", "pred_save_dir"}

    for name, path in resources.items():
        if not path:
            checks[name] = {"provided": False, "exists": False}
            missing.append(name)
            continue

        p = Path(path).expanduser()
        is_non_empty_dir = False
        if p.exists() and p.is_dir():
            try:
                is_non_empty_dir = any(p.iterdir())
            except Exception:
                is_non_empty_dir = False

        checks[name] = {
            "path": str(p),
            "exists": p.exists(),
            "is_file": p.is_file(),
            "is_dir": p.is_dir(),
            "non_empty_dir": is_non_empty_dir,
        }

        # Output dirs don't need to exist yet
        if name in output_dir_like_keys:
            continue

        if not p.exists():
            missing.append(name)
            continue

        if name in file_like_keys and not p.is_file():
            missing.append(name)
            checks[name]["type_error"] = "expected_file"
            continue

        if name in input_dir_like_keys:
            if not p.is_dir():
                missing.append(name)
                checks[name]["type_error"] = "expected_directory"
                continue
            if not is_non_empty_dir:
                missing.append(name)
                checks[name]["type_error"] = "directory_is_empty"

    ready = len(missing) == 0
    return {
        "success": True,
        "checks": checks,
        "missing": missing,
        "ready": ready,
    }


def tool_verify_repo_resources(repo_path: str, resources: dict):
    """Verify resources with paths resolved relative to repo_path."""
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}

    resolved = resolve_resource_paths(resources, str(repo_path))
    result = tool_verify_resources(resolved)
    result["repo_path"] = str(repo_path)
    result["resolved_resources"] = resolved
    return result


# ═══════════════════════════════════════════════════════════════
# SCRIPT ANALYSIS
# ═══════════════════════════════════════════════════════════════

def tool_analyze_python_script(repo_path: str, script_path: str, max_chars: int = 12000):
    repo_path = Path(repo_path).resolve()
    script = (repo_path / script_path).resolve()

    if not str(script).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not script.exists():
        return {"success": False, "error": f"Script not found: {script_path}"}
    if not script.is_file() or script.suffix != ".py":
        return {"success": False, "error": "Only Python scripts are supported."}

    text = script.read_text(errors="ignore")
    try:
        tree = ast.parse(text)
    except Exception as e:
        return {"success": False, "error": f"AST parse failed: {e}"}

    imports = []
    argparse_args = []
    hardcoded_paths = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                arg_info = {"flags": [], "default": None, "required": None, "help": None}
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        arg_info["flags"].append(arg.value)
                for kw in node.keywords:
                    if kw.arg == "default" and isinstance(kw.value, ast.Constant):
                        arg_info["default"] = kw.value.value
                    if kw.arg == "required" and isinstance(kw.value, ast.Constant):
                        arg_info["required"] = kw.value.value
                    if kw.arg == "help" and isinstance(kw.value, ast.Constant):
                        arg_info["help"] = kw.value.value
                argparse_args.append(arg_info)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            lowered = s.lower()
            if any(x in lowered for x in [
                ".pth", ".pt", ".ckpt", ".yaml", ".yml", ".npz",
                ".csv", "/data", "checkpoint", "weights"
            ]):
                hardcoded_paths.append(s)

    script_type = "unknown"
    lower_text = text.lower()
    if any(x in lower_text for x in ["infer", "predict", "segmentation", "checkpoint"]):
        script_type = "inference_or_prediction"
    if any(x in lower_text for x in ["train(", "trainer", "optimizer", "loss.backward"]):
        script_type = "training_or_finetuning"

    return {
        "success": True,
        "script_path": script_path,
        "script_type": script_type,
        "imports": sorted(set(imports)),
        "argparse_args": argparse_args,
        "hardcoded_paths": sorted(set(hardcoded_paths))[:80],
        "content_preview": text[:max_chars],
        "truncated": len(text) > max_chars,
    }


# ═══════════════════════════════════════════════════════════════
# SEARCH & DISCOVERY
# ═══════════════════════════════════════════════════════════════

def tool_search_repo(repo_path: str, query_terms: list, max_results: int = 80):
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    if not isinstance(query_terms, list) or not query_terms:
        return {"success": False, "error": "query_terms must be a non-empty list."}

    allowed_suffixes = {".md", ".txt", ".py", ".toml", ".yml", ".yaml", ".json", ".rst"}
    results = []
    terms = [t.lower() for t in query_terms]

    for path in repo_path.rglob("*"):
        if ".git" in path.parts or not path.is_file():
            continue
        if path.suffix.lower() not in allowed_suffixes:
            continue
        try:
            text = path.read_text(errors="ignore")
        except Exception:
            continue
        lower = text.lower()
        if any(t in lower for t in terms):
            lines = text.splitlines()
            matches = []
            for i, line in enumerate(lines, start=1):
                if any(t in line.lower() for t in terms):
                    matches.append({"line": i, "text": line[:300]})
                if len(matches) >= 5:
                    break
            results.append({"file": str(path.relative_to(repo_path)), "matches": matches})
        if len(results) >= max_results:
            break

    return {"success": True, "query_terms": query_terms, "results": results}


def tool_find_repo_files(repo_path: str, patterns: list, max_results: int = 200):
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}
    if not isinstance(patterns, list) or not patterns:
        return {"success": False, "error": "patterns must be a non-empty list."}

    results = []
    for pattern in patterns:
        for path in repo_path.rglob(pattern):
            if ".git" in path.parts:
                continue
            if path.is_file():
                results.append({
                    "relative_path": str(path.relative_to(repo_path)),
                    "absolute_path": str(path.resolve()),
                    "size_mb": round(path.stat().st_size / (1024 * 1024), 3),
                    "suffix": path.suffix,
                })
            if len(results) >= max_results:
                break

    return {"success": True, "repo_path": str(repo_path), "patterns": patterns, "files": results}


def tool_analyze_path_references(repo_path: str, script_path: str):
    repo_path = Path(repo_path).resolve()
    script = (repo_path / script_path).resolve()

    if not str(script).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not script.exists():
        return {"success": False, "error": f"Script not found: {script_path}"}

    text = script.read_text(errors="ignore")
    try:
        tree = ast.parse(text)
    except Exception as e:
        return {"success": False, "error": f"AST parse failed: {e}", "content_preview": text[:3000]}

    argparse_args = []
    string_literals = []
    path_like_strings = []
    imports = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                arg_data = {"flags": [], "default": None, "required": None, "help": None}
                for a in node.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        arg_data["flags"].append(a.value)
                for kw in node.keywords:
                    if kw.arg in {"default", "required", "help"}:
                        if isinstance(kw.value, ast.Constant):
                            arg_data[kw.arg] = kw.value.value
                argparse_args.append(arg_data)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            s = node.value
            string_literals.append(s)
            lower = s.lower()
            if any(x in lower for x in [
                ".yaml", ".yml", ".json", ".pt", ".pth", ".ckpt",
                ".safetensors", ".npz", ".nii", ".nii.gz", ".csv",
                "config", "checkpoint", "weights", "imgs", "image", "data"
            ]):
                path_like_strings.append(s)

    return {
        "success": True,
        "script_path": script_path,
        "imports": sorted(set(imports)),
        "argparse_args": argparse_args,
        "path_like_strings": sorted(set(path_like_strings)),
        "num_string_literals": len(string_literals),
    }


def tool_resolve_candidate_resource(repo_path: str, resource_value: str, search_patterns: list = None):
    repo_path = Path(repo_path).resolve()
    candidates = []
    value_path = Path(str(resource_value)).expanduser()

    if value_path.is_absolute():
        candidates.append(value_path)
    candidates.append(repo_path / value_path)

    common_dirs = [
        repo_path, repo_path / "configs", repo_path / "config",
        repo_path / "checkpoints", repo_path / "weights",
        repo_path / "models", repo_path / "data", repo_path / "examples",
    ]
    for d in common_dirs:
        candidates.append(d / value_path.name)

    if search_patterns:
        for pattern in search_patterns:
            for p in repo_path.rglob(pattern):
                if ".git" not in p.parts:
                    candidates.append(p)

    seen = set()
    results = []
    for p in candidates:
        try:
            rp = p.resolve()
        except Exception:
            continue
        if str(rp) in seen:
            continue
        seen.add(str(rp))
        results.append({
            "path": str(rp),
            "exists": rp.exists(),
            "is_file": rp.is_file(),
            "is_dir": rp.is_dir(),
            "size_mb": round(rp.stat().st_size / (1024 * 1024), 3) if rp.exists() and rp.is_file() else None,
        })

    existing = [r for r in results if r["exists"]]
    return {
        "success": True,
        "resource_value": resource_value,
        "existing_candidates": existing,
        "checked_candidates": results[:50],
        "resolved": existing[0]["path"] if existing else None,
    }


def tool_inspect_directory_tree(repo_path: str, dir_path: str = ".", max_depth: int = 3, max_items: int = 200):
    repo_path = Path(repo_path).resolve()
    target = (repo_path / dir_path).resolve()

    if not str(target).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal outside repository."}
    if not target.exists():
        return {"success": False, "error": f"Directory does not exist: {dir_path}"}

    items = []
    base_depth = len(target.parts)
    for p in target.rglob("*"):
        if ".git" in p.parts:
            continue
        depth = len(p.parts) - base_depth
        if depth > max_depth:
            continue
        items.append({
            "relative_path": str(p.relative_to(repo_path)),
            "type": "dir" if p.is_dir() else "file",
            "size_mb": round(p.stat().st_size / (1024 * 1024), 3) if p.is_file() else None,
        })
        if len(items) >= max_items:
            break

    return {
        "success": True,
        "repo_path": str(repo_path),
        "dir_path": str(target.relative_to(repo_path)),
        "items": items,
    }

def tool_analyze_download_script(repo_path: str, script_path: str = "download.sh"):
    """
    Parse download.sh to understand what it downloads and where files go.
    Works generically with wget, curl, gdown, huggingface-cli, git-lfs, aws s3.
    """
    repo_path = Path(repo_path).resolve()
    script = (repo_path / script_path).resolve()

    if not str(script).startswith(str(repo_path)):
        return {"success": False, "error": "Blocked path traversal."}
    if not script.exists():
        return {"success": False, "error": f"Script not found: {script_path}"}

    try:
        text = script.read_text(errors="ignore")
    except Exception as e:
        return {"success": False, "error": str(e)}

    lines = text.splitlines()

    # Detect download tools used
    tools_found = []
    tool_checks = [
        ("wget", "wget"), ("curl", "curl"), ("gdown", "gdown"),
        ("huggingface", "huggingface-cli"), ("hf_hub_download", "huggingface-python"),
        ("git lfs", "git-lfs"), ("aws s3", "aws-s3"), ("gsutil", "gsutil"),
        ("aria2c", "aria2"), ("python", "python-script"),
    ]
    text_lower = text.lower()
    for token, name in tool_checks:
        if token in text_lower:
            tools_found.append(name)

    # Extract URLs
    urls = re.findall(r'(https?://[^\s"\'<>\\)]+)', text)
    urls = list(dict.fromkeys([u.rstrip("'\"\\);,") for u in urls]))  # dedupe

    # Extract output paths
    output_paths = []
    current_dir = "."

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # Track cd
        cd_match = re.match(r'cd\s+["\']?([^"\';\s&]+)', stripped)
        if cd_match:
            current_dir = cd_match.group(1)
            if current_dir.startswith("$"):
                current_dir = "."  # Can't resolve variables

        # Track mkdir
        mkdir_match = re.search(r'mkdir\s+(?:-p\s+)?["\']?([^"\';\s&]+)', stripped)

        # wget -O <path>
        match = re.search(r'wget\s+.*?-O\s+["\']?([^"\';\s&]+)', stripped)
        if match:
            output_paths.append({"tool": "wget", "output": match.group(1), "context_dir": current_dir})
            continue

        # wget -P <dir>
        match = re.search(r'wget\s+.*?-P\s+["\']?([^"\';\s&]+)', stripped)
        if match:
            out_dir = match.group(1)
            for url in re.findall(r'(https?://[^\s"\'<>]+)', stripped):
                fname = url.rstrip("/").split("/")[-1].split("?")[0]
                if fname and "." in fname:
                    output_paths.append({"tool": "wget", "output": f"{out_dir}/{fname}", "context_dir": current_dir})
            continue

        # wget <url> (no -O, saves to cwd with url filename)
        if re.match(r'wget\s+', stripped):
            for url in re.findall(r'(https?://[^\s"\'<>]+)', stripped):
                fname = url.rstrip("/").split("/")[-1].split("?")[0]
                if fname and "." in fname and len(fname) < 100:
                    output_paths.append({"tool": "wget", "output": fname, "context_dir": current_dir})
            continue

        # curl -o <path>
        match = re.search(r'curl\s+.*?-o\s+["\']?([^"\';\s&]+)', stripped, re.IGNORECASE)
        if match:
            output_paths.append({"tool": "curl", "output": match.group(1), "context_dir": current_dir})
            continue

        # gdown --output <path> or gdown -O <path>
        match = re.search(r'gdown\s+.*?(?:--output|-O)\s+["\']?([^"\';\s&]+)', stripped)
        if match:
            output_paths.append({"tool": "gdown", "output": match.group(1), "context_dir": current_dir})
            continue

        # huggingface-cli download ... --local-dir <path>
        match = re.search(r'huggingface-cli\s+download\s+.*?--local-dir\s+["\']?([^"\';\s&]+)', stripped)
        if match:
            output_paths.append({"tool": "huggingface-cli", "output": match.group(1), "context_dir": current_dir, "is_dir": True})
            continue

        # python -c "from huggingface_hub import hf_hub_download..."
        match = re.search(r'hf_hub_download\(.*?local_dir=["\']([^"\']+)', stripped)
        if match:
            output_paths.append({"tool": "huggingface-python", "output": match.group(1), "context_dir": current_dir, "is_dir": True})

    # Resolve expected locations
    expected_locations = []
    for entry in output_paths:
        raw = entry["output"]
        ctx = entry.get("context_dir", ".")

        # Skip shell variables we can't resolve
        if "$" in raw and not raw.startswith("./"):
            expected_locations.append({
                "predicted_path": raw,
                "absolute_path": None,
                "exists": None,
                "note": "Contains shell variable — cannot predict exact path",
                "tool": entry["tool"],
            })
            continue

        # Resolve path
        if Path(raw).is_absolute():
            resolved = raw
        elif ctx != "." and not raw.startswith("/"):
            resolved = str(repo_path / ctx / raw)
        else:
            resolved = str(repo_path / raw.lstrip("./"))

        resolved_path = Path(resolved).resolve()
        expected_locations.append({
            "predicted_path": raw,
            "absolute_path": str(resolved_path),
            "exists": resolved_path.exists(),
            "is_file": resolved_path.is_file() if resolved_path.exists() else None,
            "size_mb": round(resolved_path.stat().st_size / (1024*1024), 2) if resolved_path.exists() and resolved_path.is_file() else None,
            "tool": entry["tool"],
        })

    # Infer what the script downloads (from URLs)
    expected_filenames = []
    for url in urls:
        fname = url.rstrip("/").split("/")[-1].split("?")[0]
        if fname and "." in fname and len(fname) < 100:
            expected_filenames.append(fname)

    return {
        "success": True,
        "script_path": script_path,
        "download_tools_detected": tools_found,
        "urls_found": urls[:20],
        "expected_filenames_from_urls": expected_filenames[:20],
        "predicted_output_locations": expected_locations,
        "files_already_exist": [e for e in expected_locations if e.get("exists")],
        "files_missing": [e for e in expected_locations if e.get("exists") is False],
        "script_content_preview": text[:2000],
    }


def tool_post_download_scan(repo_path: str, before_files: list = None):
    """
    Scan repo for checkpoint files. Compare with before_files to find new ones.
    Also checks common cache directories.
    """
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}

    patterns = ["*.pt", "*.pth", "*.ckpt", "*.safetensors", "*.bin", "*.h5", "*.onnx"]
    min_size_mb = 1.0

    found = []
    for pattern in patterns:
        for f in repo_path.rglob(pattern):
            if ".git" in f.parts:
                continue
            try:
                size_mb = f.stat().st_size / (1024 * 1024)
            except Exception:
                continue
            if size_mb >= min_size_mb:
                found.append({
                    "relative_path": str(f.relative_to(repo_path)),
                    "absolute_path": str(f),
                    "size_mb": round(size_mb, 2),
                    "name": f.name,
                })

    # Check common cache dirs
    cache_info = []
    home = Path.home()
    for cache_dir in [home / ".cache" / "huggingface", home / ".cache" / "torch" / "hub"]:
        if cache_dir.exists():
            try:
                cache_size = sum(f.stat().st_size for f in cache_dir.rglob("*") if f.is_file()) / (1024*1024)
                cache_info.append({"dir": str(cache_dir), "total_size_mb": round(cache_size, 1)})
            except Exception:
                cache_info.append({"dir": str(cache_dir), "exists": True})

    # Diff against before
    new_files = found
    if before_files:
        before_set = set(before_files)
        new_files = [f for f in found if f["relative_path"] not in before_set]

    return {
        "success": True,
        "all_checkpoint_files": found,
        "new_files": new_files,
        "total_count": len(found),
        "new_count": len(new_files),
        "cache_directories": cache_info,
    }

