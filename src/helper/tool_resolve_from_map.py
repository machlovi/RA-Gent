import re
from pathlib import Path


def tool_resolve_from_map(repo_map: dict, reference: str, resource_type: str = "any"):
    """
    Given a repo_map (from tool_build_repo_map) and a reference string,
    find the actual file path.
    
    Works for:
    - Exact paths
    - Partial paths
    - Filenames only
    - Fuzzy stem matches
    - Token-based matching
    
    Args:
        repo_map: output from tool_build_repo_map
        reference: the path/name the script expects
        resource_type: "config", "checkpoint", or "any"
    """
    repo_path = Path(repo_map["repo_path"]).resolve()
    reference_lower = reference.lower().strip().strip("'\"")
    resolution_map = repo_map.get("path_resolution_map", {})
    candidates = []

    # ─── Strategy 1: Direct resolution map lookup ───
    if reference_lower in resolution_map:
        match = resolution_map[reference_lower]
        candidates.append({
            "relative_path": match,
            "absolute_path": str(repo_path / match),
            "strategy": "resolution_map_exact",
            "confidence": "high",
        })

    # ─── Strategy 2: Check if file exists directly ───
    direct = repo_path / reference
    if direct.exists():
        candidates.append({
            "relative_path": str(direct.relative_to(repo_path)),
            "absolute_path": str(direct),
            "strategy": "direct_path",
            "confidence": "high",
        })

    # ─── Strategy 3: Filename match across all files ───
    ref_name = Path(reference).name.lower()
    ref_stem = Path(reference).stem.lower()

    search_list = repo_map.get("configs", []) + repo_map.get("checkpoints", [])
    if resource_type == "config":
        search_list = repo_map.get("configs", [])
    elif resource_type == "checkpoint":
        search_list = repo_map.get("checkpoints", [])

    for item in search_list:
        if item["name"].lower() == ref_name:
            candidates.append({
                "relative_path": item["relative_path"],
                "absolute_path": str(repo_path / item["relative_path"]),
                "strategy": "name_match",
                "confidence": "high",
            })
        elif item["stem"].lower() == ref_stem:
            candidates.append({
                "relative_path": item["relative_path"],
                "absolute_path": str(repo_path / item["relative_path"]),
                "strategy": "stem_match",
                "confidence": "high",
            })

    # ─── Strategy 4: Token-based fuzzy matching ───
    if not candidates:
        tokens = re.split(r'[/_.\-\\]', reference_lower)
        tokens = [t for t in tokens if len(t) > 2]
        # Remove generic tokens
        generic = {"yaml", "yml", "json", "cfg", "config", "configs", "pt", "pth", "ckpt", "checkpoint"}
        tokens = [t for t in tokens if t not in generic]

        if tokens:
            for item in search_list:
                item_path_lower = item["relative_path"].lower()
                match_count = sum(1 for t in tokens if t in item_path_lower)
                if match_count >= max(1, len(tokens) * 0.5):
                    confidence = "high" if match_count == len(tokens) else "medium"
                    candidates.append({
                        "relative_path": item["relative_path"],
                        "absolute_path": str(repo_path / item["relative_path"]),
                        "strategy": "fuzzy_token",
                        "matched_tokens": match_count,
                        "total_tokens": len(tokens),
                        "confidence": confidence,
                    })

    # ─── Strategy 5: Partial path suffix match ───
    if not candidates:
        ref_parts = Path(reference_lower).parts
        for item in search_list:
            item_parts = Path(item["relative_path"].lower()).parts
            # Check if reference is a suffix of actual path
            if len(ref_parts) <= len(item_parts):
                if item_parts[-len(ref_parts):] == ref_parts:
                    candidates.append({
                        "relative_path": item["relative_path"],
                        "absolute_path": str(repo_path / item["relative_path"]),
                        "strategy": "path_suffix_match",
                        "confidence": "medium",
                    })

    # Deduplicate and sort
    seen = set()
    unique = []
    for c in candidates:
        if c["relative_path"] not in seen:
            seen.add(c["relative_path"])
            unique.append(c)

    confidence_order = {"high": 0, "medium": 1, "low": 2}
    unique.sort(key=lambda c: confidence_order.get(c.get("confidence", "low"), 3))

    return {
        "success": True,
        "original_reference": reference,
        "resource_type": resource_type,
        "best_match": unique[0] if unique else None,
        "all_candidates": unique[:15],
        "resolved": len(unique) > 0,
    }