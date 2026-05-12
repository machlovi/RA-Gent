import re
import json
from pathlib import Path
from collections import defaultdict


def tool_build_repo_map(repo_path: str, max_depth: int = 8, max_files: int = 500):
    """
    Build a complete structural map of ANY repo.
    Generic — not tied to any specific repo structure.
    Works for MedSAM2, nnUNet, MONAI, TotalSegmentator, or any unknown repo.
    
    Returns:
        - Full directory tree
        - All config files (any depth)
        - All weight/checkpoint files
        - All scripts categorized by purpose
        - Config references found inside scripts
        - A resolution map for fuzzy path lookups
        - Entry point candidates
        - Package structure detection
    """
    repo_path = Path(repo_path).resolve()
    if not repo_path.exists():
        return {"success": False, "error": f"Repo path does not exist: {repo_path}"}

    repo_map = {
        "repo_path": str(repo_path),
        "repo_name": repo_path.name,
        "tree": {},
        "configs": [],
        "checkpoints": [],
        "scripts": [],
        "data_files": [],
        "docker_files": [],
        "dependency_files": [],
        "shell_scripts": [],
        "notebooks": [],
        "directories": [],
        "entry_points": [],
        "package_roots": [],
        "config_references_in_scripts": {},
        "checkpoint_references_in_scripts": {},
        "path_resolution_map": {},
        "summary": {},
    }

    # ─────────────────────────────────────────────
    # 1. FULL DIRECTORY TREE
    # ─────────────────────────────────────────────
    all_files = []
    all_dirs = set()

    SKIP_DIRS = {
        ".git", "__pycache__", ".eggs", "*.egg-info",
        "node_modules", ".tox", ".mypy_cache", ".pytest_cache",
        "wandb", "mlruns", ".ipynb_checkpoints",
    }

    for path in repo_path.rglob("*"):
        # Skip hidden/cache directories
        if any(skip in path.parts for skip in SKIP_DIRS):
            continue
        if ".git" in path.parts:
            continue

        rel = str(path.relative_to(repo_path))

        if path.is_dir():
            depth = len(path.relative_to(repo_path).parts)
            if depth <= max_depth:
                all_dirs.add(rel)
        elif path.is_file():
            all_files.append({
                "relative_path": rel,
                "name": path.name,
                "stem": path.stem,
                "suffix": path.suffix.lower(),
                "parent": str(path.parent.relative_to(repo_path)),
                "size_bytes": path.stat().st_size,
            })
            if len(all_files) >= max_files:
                break

    repo_map["directories"] = sorted(all_dirs)

    # ─────────────────────────────────────────────
    # 2. CATEGORIZE ALL FILES
    # ─────────────────────────────────────────────

    CONFIG_SUFFIXES = {".yaml", ".yml", ".json", ".cfg", ".ini", ".toml", ".conf"}
    CHECKPOINT_SUFFIXES = {".pt", ".pth", ".ckpt", ".safetensors", ".bin", ".h5", ".hdf5", ".onnx", ".engine"}
    SCRIPT_SUFFIXES = {".py"}
    NOTEBOOK_SUFFIXES = {".ipynb"}
    SHELL_SUFFIXES = {".sh", ".bash"}
    DATA_SUFFIXES = {".npy", ".npz", ".nii", ".nii.gz", ".dcm", ".mha", ".nrrd", ".csv", ".tsv", ".parquet"}
    DOCKER_NAMES = {"dockerfile", "docker-compose.yml", "docker-compose.yaml", ".dockerignore"}
    DEPENDENCY_NAMES = {
        "requirements.txt", "setup.py", "setup.cfg", "pyproject.toml",
        "environment.yml", "environment.yaml", "conda.yml", "Pipfile",
        "Pipfile.lock", "poetry.lock",
    }

    for f in all_files:
        suffix = f["suffix"]
        name_lower = f["name"].lower()
        rel = f["relative_path"]

        entry = {
            "relative_path": rel,
            "name": f["name"],
            "stem": f["stem"],
            "parent": f["parent"],
            "size_mb": round(f["size_bytes"] / (1024 * 1024), 3),
        }

        # Configs
        if suffix in CONFIG_SUFFIXES:
            repo_map["configs"].append(entry)

        # Checkpoints
        elif suffix in CHECKPOINT_SUFFIXES:
            repo_map["checkpoints"].append(entry)

        # Python scripts
        elif suffix in SCRIPT_SUFFIXES:
            # Categorize by name
            category = _categorize_script(name_lower, rel)
            entry["category"] = category
            repo_map["scripts"].append(entry)

        # Notebooks
        elif suffix in NOTEBOOK_SUFFIXES:
            repo_map["notebooks"].append(entry)

        # Shell scripts
        elif suffix in SHELL_SUFFIXES:
            repo_map["shell_scripts"].append(entry)

        # Data files
        elif suffix in DATA_SUFFIXES or name_lower.endswith(".nii.gz"):
            repo_map["data_files"].append(entry)

        # Docker
        if name_lower in DOCKER_NAMES:
            repo_map["docker_files"].append(entry)

        # Dependency files
        if name_lower in DEPENDENCY_NAMES:
            repo_map["dependency_files"].append(entry)

    # ─────────────────────────────────────────────
    # 3. DETECT PACKAGE ROOTS (dirs with __init__.py)
    # ─────────────────────────────────────────────
    init_files = [f for f in all_files if f["name"] == "__init__.py"]
    package_roots = set()
    for init in init_files:
        package_roots.add(init["parent"])
    repo_map["package_roots"] = sorted(package_roots)

    # ─────────────────────────────────────────────
    # 4. IDENTIFY ENTRY POINTS
    # ─────────────────────────────────────────────
    entry_keywords = [
        "infer", "predict", "demo", "eval", "evaluate", "test",
        "run", "main", "app", "serve", "segment", "detect",
    ]
    for script in repo_map["scripts"]:
        name_lower = script["name"].lower()
        if any(kw in name_lower for kw in entry_keywords):
            repo_map["entry_points"].append(script)
        # Also check if it's at root level (common for entry points)
        elif script["parent"] in {".", ""}:
            if script["category"] in {"inference", "demo", "evaluation", "main"}:
                repo_map["entry_points"].append(script)

    # ─────────────────────────────────────────────
    # 5. SCAN SCRIPTS FOR CONFIG/CHECKPOINT REFERENCES
    # ─────────────────────────────────────────────
    scripts_to_scan = repo_map["entry_points"][:15] + [
        s for s in repo_map["scripts"] if s["category"] in {"inference", "demo"}
    ][:10]

    # Deduplicate
    seen_paths = set()
    unique_scripts = []
    for s in scripts_to_scan:
        if s["relative_path"] not in seen_paths:
            seen_paths.add(s["relative_path"])
            unique_scripts.append(s)

    for script_info in unique_scripts:
        script_path = repo_path / script_info["relative_path"]
        try:
            content = script_path.read_text(errors="ignore")
        except Exception:
            continue

        # Find config references
        config_refs = _extract_path_references(content, CONFIG_SUFFIXES)
        if config_refs:
            repo_map["config_references_in_scripts"][script_info["relative_path"]] = config_refs

        # Find checkpoint references
        ckpt_refs = _extract_path_references(content, CHECKPOINT_SUFFIXES)
        if ckpt_refs:
            repo_map["checkpoint_references_in_scripts"][script_info["relative_path"]] = ckpt_refs

    # ─────────────────────────────────────────────
    # 6. BUILD PATH RESOLUTION MAP
    # ─────────────────────────────────────────────
    resolution_map = {}

    # Map every config by multiple keys for fuzzy lookup
    for cfg in repo_map["configs"]:
        rel = cfg["relative_path"]
        name = cfg["name"].lower()
        stem = cfg["stem"].lower()

        resolution_map[name] = rel
        resolution_map[stem] = rel
        resolution_map[rel.lower()] = rel

        # Also map by partial path segments
        # e.g., "sam2.1/sam2.1_hiera_tiny.yaml" -> full path
        parts = Path(rel).parts
        if len(parts) >= 2:
            partial = str(Path(*parts[-2:]))
            resolution_map[partial.lower()] = rel
        if len(parts) >= 3:
            partial = str(Path(*parts[-3:]))
            resolution_map[partial.lower()] = rel

    # Same for checkpoints
    for ckpt in repo_map["checkpoints"]:
        rel = ckpt["relative_path"]
        name = ckpt["name"].lower()
        stem = ckpt["stem"].lower()
        resolution_map[name] = rel
        resolution_map[stem] = rel

    repo_map["path_resolution_map"] = resolution_map

    # ─────────────────────────────────────────────
    # 7. SUMMARY
    # ─────────────────────────────────────────────
    repo_map["summary"] = {
        "total_files_scanned": len(all_files),
        "total_directories": len(all_dirs),
        "total_configs": len(repo_map["configs"]),
        "total_checkpoints": len(repo_map["checkpoints"]),
        "total_scripts": len(repo_map["scripts"]),
        "total_notebooks": len(repo_map["notebooks"]),
        "total_shell_scripts": len(repo_map["shell_scripts"]),
        "total_data_files": len(repo_map["data_files"]),
        "total_entry_points": len(repo_map["entry_points"]),
        "total_package_roots": len(repo_map["package_roots"]),
        "config_directories": sorted(set(c["parent"] for c in repo_map["configs"])),
        "checkpoint_directories": sorted(set(c["parent"] for c in repo_map["checkpoints"])),
        "has_setup_py": any(f["name"] == "setup.py" for f in all_files),
        "has_pyproject_toml": any(f["name"] == "pyproject.toml" for f in all_files),
        "has_requirements_txt": any(f["name"] == "requirements.txt" for f in all_files),
        "has_dockerfile": len(repo_map["docker_files"]) > 0,
        "has_download_sh": any(f["name"] == "download.sh" for f in all_files),
    }

    return {
        "success": True,
        "repo_map": repo_map,
    }


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def _categorize_script(name_lower: str, rel_path: str) -> str:
    """Categorize a Python script by its likely purpose."""
    categories = {
        "inference": ["infer", "predict", "segment", "detect", "deploy"],
        "training": ["train", "finetune", "fine_tune", "distill"],
        "evaluation": ["eval", "evaluate", "benchmark", "metric", "score"],
        "demo": ["demo", "app", "gradio", "streamlit", "gui"],
        "setup": ["setup", "install", "download", "prepare", "preprocess"],
        "utility": ["util", "helper", "tool", "common", "misc", "io_"],
        "testing": ["test_", "_test", "tests"],
        "config": ["config", "cfg", "setting"],
        "data": ["dataset", "dataloader", "data_", "loader"],
        "model": ["model", "network", "backbone", "encoder", "decoder"],
        "main": ["main", "run", "launch", "start"],
    }
    for category, keywords in categories.items():
        if any(kw in name_lower for kw in keywords):
            return category
    # Check parent directory
    rel_lower = rel_path.lower()
    if "example" in rel_lower or "examples" in rel_lower:
        return "example"
    if "scripts" in rel_lower:
        return "script"
    return "other"


def _extract_path_references(content: str, target_suffixes: set) -> list:
    """
    Extract file path references from Python source code.
    Looks for strings that reference files with given suffixes.
    """
    refs = set()

    # Pattern 1: Quoted strings containing paths with target suffixes
    suffix_pattern = "|".join(re.escape(s) for s in target_suffixes)
    pattern = rf'["\']([^"\']*(?:{suffix_pattern}))["\']'
    matches = re.findall(pattern, content, re.IGNORECASE)
    refs.update(matches)

    # Pattern 2: argparse defaults
    default_pattern = rf'default\s*=\s*["\']([^"\']*(?:{suffix_pattern}))["\']'
    matches = re.findall(default_pattern, content, re.IGNORECASE)
    refs.update(matches)

    # Pattern 3: os.path.join or Path() constructions
    # e.g., os.path.join("configs", "model.yaml")
    join_pattern = r'(?:os\.path\.join|Path)\s*\(([^)]+)\)'
    join_matches = re.findall(join_pattern, content)
    for jm in join_matches:
        # Extract quoted parts
        parts = re.findall(r'["\']([^"\']+)["\']', jm)
        if parts:
            joined = "/".join(parts)
            for suf in target_suffixes:
                if joined.lower().endswith(suf):
                    refs.add(joined)
                    break

    # Pattern 4: Variable assignments with paths
    # e.g., config_path = "configs/model.yaml"
    assign_pattern = rf'(?:config|cfg|ckpt|checkpoint|weight|model)[\w_]*\s*=\s*["\']([^"\']*(?:{suffix_pattern}))["\']'
    matches = re.findall(assign_pattern, content, re.IGNORECASE)
    refs.update(matches)

    # Clean up results
    cleaned = []
    for ref in refs:
        ref = ref.strip()
        if len(ref) > 3 and len(ref) < 300:
            if not ref.startswith("http"):
                cleaned.append(ref)

    return sorted(set(cleaned))