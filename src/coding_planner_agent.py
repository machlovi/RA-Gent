import json
import re
from pathlib import Path
from openai import OpenAI


client = OpenAI(
    base_url="http://127.0.0.1:8001/v1",  # Qwen Coder server
    api_key="not-needed",
)


ALLOWED_ENV_TYPES = {"venv", "conda", "docker", "apptainer", "unknown"}

ALLOWED_ACTIONS = {
    "create_venv",
    "pip_install_requirements",
    "pip_install_editable",
    "conda_env_create",
    "pip_check",
    "import_test",
    "manual_review",
}

BLOCKED_COMMAND_TOKENS = {
    "sudo",
    "rm",
    "curl",
    "wget",
    "bash",
    "sh",
    "train.py",
}


def compact_repo_report(repo_report: dict):
    return {
        "repo_name": repo_report.get("repo_name"),
        "repo_url": repo_report.get("repo_url"),
        "repo_path": repo_report.get("repo_path"),
        "clone_status": repo_report.get("clone_status"),
        "readme_found": repo_report.get("readme_found"),
        "files_read": repo_report.get("files_read", []),
        "dependency_files": repo_report.get("dependency_files", {}),
        "weights": repo_report.get("weights", {}),
        "commands": repo_report.get("commands", {}),
        "structure": {
            "likely_entrypoints": repo_report.get("structure", {}).get("likely_entrypoints", [])[:20],
            "notebooks": repo_report.get("structure", {}).get("notebooks", [])[:10],
            "sample_python_files": repo_report.get("structure", {}).get("sample_python_files", [])[:30],
        },
        "readiness_score": repo_report.get("readiness_score"),
        "context_preview": repo_report.get("raw_context_preview", "")[:2500],
    }


def extract_json_from_model_output(text: str):
    text = text.strip()

    # Remove Markdown fence like ```json ... ```
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except Exception:
        pass

    # Fallback: extract first JSON object from messy output
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(0))

    raise ValueError("No valid JSON object found in model output.")


def validate_plan(plan: dict):
    errors = []
    warnings = []

    env_type = plan.get("environment_type", "unknown")

    if env_type not in ALLOWED_ENV_TYPES:
        errors.append(f"Invalid environment_type: {env_type}")

    dependency_steps = plan.get("dependency_steps", [])

    if not isinstance(dependency_steps, list):
        errors.append("dependency_steps must be a list.")
        dependency_steps = []

    for step in dependency_steps:
        action = step.get("action")
        command = step.get("command", [])

        if action not in ALLOWED_ACTIONS:
            errors.append(f"Invalid action: {action}")

        if not isinstance(command, list):
            errors.append(f"Command must be a list for action: {action}")
            continue

        command_text = " ".join(str(x) for x in command).lower()

        for blocked in BLOCKED_COMMAND_TOKENS:
            if blocked in command_text:
                errors.append(f"Blocked command token '{blocked}' found in command: {command}")

        if action == "create_venv":
            if not ("-m" in command and "venv" in command):
                errors.append(f"Invalid create_venv command: {command}")

        if action == "pip_install_requirements":
            if not ("install" in command and "-r" in command):
                errors.append(f"Invalid pip_install_requirements command: {command}")

        if action == "pip_install_editable":
            if not ("install" in command and "-e" in command):
                errors.append(f"Invalid pip_install_editable command: {command}")

        if action == "conda_env_create":
            if not (
                len(command) >= 4
                and command[0] == "conda"
                and command[1] == "env"
                and command[2] == "create"
                and "-f" in command
            ):
                errors.append(f"Invalid conda_env_create command: {command}")

        if action == "pip_check":
            if not ("pip" in command_text and "check" in command_text):
                errors.append(f"Invalid pip_check command: {command}")

        if action == "import_test":
            if not ("python" in command_text and "-c" in command_text and "import" in command_text):
                errors.append(f"Invalid import_test command: {command}")

    plan["validation"] = {
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }

    return plan


def make_fallback_plan(repo_report: dict):
    """
    Deterministic fallback if Qwen returns invalid/unsafe output.
    This avoids blocking the pipeline.
    """
    compact = compact_repo_report(repo_report)

    repo_name = compact.get("repo_name") or "unknown_repo"
    repo_path = compact.get("repo_path") or ""
    deps = compact.get("dependency_files", {})

    steps = [
        {
            "step": 1,
            "action": "create_venv",
            "command": ["python", "-m", "venv", f"workspace/envs/{repo_name}"],
            "allowed": True,
            "reason": "Create an isolated Python virtual environment.",
        }
    ]

    if deps.get("has_requirements"):
        steps.append(
            {
                "step": 2,
                "action": "pip_install_requirements",
                "command": ["pip", "install", "-r", "requirements.txt"],
                "allowed": True,
                "reason": "requirements.txt was detected in the repository.",
            }
        )
    elif deps.get("has_environment_yml"):
        steps.append(
            {
                "step": 2,
                "action": "conda_env_create",
                "command": ["conda", "env", "create", "-f", "environment.yml"],
                "allowed": True,
                "reason": "environment.yml was detected in the repository.",
            }
        )
    else:
        steps.append(
            {
                "step": 2,
                "action": "manual_review",
                "command": [],
                "allowed": False,
                "reason": "No requirements.txt or environment.yml was detected.",
            }
        )

    steps.append(
        {
            "step": len(steps) + 1,
            "action": "pip_check",
            "command": ["python", "-m", "pip", "check"],
            "allowed": True,
            "reason": "Check dependency conflicts after installation.",
        }
    )

    weights = compact.get("weights", {})
    possible_weight_urls = weights.get("possible_weight_urls", [])

    plan = {
        "repo_name": repo_name,
        "repo_path": repo_path,
        "summary": "Fallback safe setup plan generated from repo inspection metadata.",
        "environment_type": "venv" if deps.get("has_requirements") else "conda" if deps.get("has_environment_yml") else "unknown",
        "dependency_steps": steps,
        "weight_plan": {
            "weights_required": bool(weights.get("has_weight_mentions")),
            "official_weight_urls": possible_weight_urls,
            "needs_manual_weight_review": bool(weights.get("has_weight_mentions")),
            "reason": "Weights/checkpoints were detected in repo text; verify URLs before downloading.",
        },
        "safe_test_plan": {
            "import_tests": [],
            "possible_inference_commands": compact.get("commands", {}).get("inference_commands", []),
            "needs_manual_approval_before_inference": True,
        },
        "risks": [
            "This fallback plan does not run inference.",
            "Weight URLs require manual or verifier approval before download.",
            "Training commands are intentionally excluded.",
        ],
        "ready_for_env_setup": True,
        "planner_source": "fallback",
    }

    return validate_plan(plan)


def make_coding_plan(repo_report: dict):
    compact = compact_repo_report(repo_report)

    prompt = f"""
You are a careful coding/setup planner for ML GitHub repositories.

You are given a repository inspection report. Your job is to create a safe setup plan.

Repository report:
{json.dumps(compact, indent=2, ensure_ascii=False)}

Return JSON only. Do not wrap it in Markdown fences.

Allowed environment_type values:
- "venv"
- "conda"
- "docker"
- "apptainer"
- "unknown"

Allowed dependency action values:
- "create_venv"
- "pip_install_requirements"
- "pip_install_editable"
- "conda_env_create"
- "pip_check"
- "import_test"
- "manual_review"

Valid command examples:
- ["python", "-m", "venv", "workspace/envs/MedSAM2"]
- ["pip", "install", "-r", "requirements.txt"]
- ["pip", "install", "-e", "."]
- ["conda", "env", "create", "-f", "environment.yml"]
- ["python", "-m", "pip", "check"]
- ["python", "-c", "import torch"]

Invalid command examples:
- ["conda", "env_create", "-n", "medsam2"]
- ["bash", "install.sh"]
- ["python", "train.py"]
- ["sudo", "..."]
- ["rm", "-rf", "..."]

Return this exact JSON structure:

{{
  "repo_name": "...",
  "repo_path": "...",
  "summary": "...",
  "environment_type": "venv",
  "dependency_steps": [
    {{
      "step": 1,
      "action": "create_venv",
      "command": ["python", "-m", "venv", "workspace/envs/REPO_NAME"],
      "allowed": true,
      "reason": "..."
    }}
  ],
  "weight_plan": {{
    "weights_required": true,
    "official_weight_urls": [],
    "needs_manual_weight_review": true,
    "reason": "..."
  }},
  "safe_test_plan": {{
    "import_tests": [],
    "possible_inference_commands": [],
    "needs_manual_approval_before_inference": true
  }},
  "risks": [],
  "ready_for_env_setup": true
}}

Rules:
- Do not invent commands.
- Use only evidence from README, dependency files, docs, examples, or detected commands.
- Do not include training commands.
- Do not include sudo, rm, curl, wget, bash, sh, or unknown shell scripts.
- If weights are needed but not clearly available, set needs_manual_weight_review to true.
- Prefer "venv" if requirements.txt exists.
- Prefer "conda" if environment.yml exists.
- If you are uncertain, use action "manual_review".
""".strip()

    response = client.chat.completions.create(
        model="local-model",
        messages=[
            {
                "role": "system",
                "content": "You are a safe coding planner. Return raw valid JSON only. No Markdown."
            },
            {
                "role": "user",
                "content": prompt
            },
        ],
        temperature=0.0,
        max_tokens=700,
    )

    raw = response.choices[0].message.content.strip()

    try:
        plan = extract_json_from_model_output(raw)
        plan["planner_source"] = "qwen_coder"
        return validate_plan(plan)
    except Exception:
        fallback = make_fallback_plan(repo_report)
        fallback["qwen_error"] = "Model did not return valid or parseable JSON."
        fallback["qwen_raw_output"] = raw
        return fallback


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_report", required=True)
    parser.add_argument("--out", default="logs/coding_plan.json")
    args = parser.parse_args()

    with open(args.repo_report, "r", encoding="utf-8") as f:
        repo_report = json.load(f)

    plan = make_coding_plan(repo_report)

    print(json.dumps(plan, indent=2, ensure_ascii=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)

    print(f"\nSaved coding plan to {out_path}")