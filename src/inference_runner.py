import json
import subprocess
from pathlib import Path


def run_command(cmd, cwd=None, timeout=3600):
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


def verify_path_exists(path, label):
    p = Path(path)
    if not p.exists():
        return {
            "success": False,
            "error": f"{label} does not exist: {path}",
        }

    return {
        "success": True,
        "path": str(p),
    }


def run_script_help(repo_path, env_path, script_path):
    repo_path = Path(repo_path).resolve()
    env_path = Path(env_path).resolve()
    script = (repo_path / script_path).resolve()
    python_bin = env_path / "bin" / "python"

    if not script.exists():
        return {
            "success": False,
            "error": f"Script not found: {script}",
        }

    cmd = [str(python_bin), str(script), "--help"]

    return run_command(cmd, cwd=str(repo_path), timeout=600)


def run_approved_inference(
    repo_path,
    env_path,
    script_path,
    args,
    output_dir,
    timeout=3600,
):
    """
    Runs an approved inference script with controlled arguments.

    This does NOT allow arbitrary shell commands.
    """
    repo_path = Path(repo_path).resolve()
    env_path = Path(env_path).resolve()
    output_dir = Path(output_dir).resolve()

    script = (repo_path / script_path).resolve()
    python_bin = env_path / "bin" / "python"

    if not str(script).startswith(str(repo_path)):
        return {
            "success": False,
            "error": "Script path escapes repository.",
        }

    if not script.exists():
        return {
            "success": False,
            "error": f"Script not found: {script}",
        }

    if "train" in script_path.lower():
        return {
            "success": False,
            "error": "Training scripts are blocked.",
        }

    if not python_bin.exists():
        return {
            "success": False,
            "error": f"Python not found in env: {python_bin}",
        }

    output_dir.mkdir(parents=True, exist_ok=True)

    if not isinstance(args, list):
        return {
            "success": False,
            "error": "args must be a list.",
        }

    blocked_tokens = {";", "&&", "|", "`", "$(", "rm", "sudo", "bash", "sh"}

    for x in args:
        sx = str(x)
        if any(tok in sx for tok in blocked_tokens):
            return {
                "success": False,
                "error": f"Blocked unsafe argument token: {sx}",
            }

    cmd = [str(python_bin), str(script)] + [str(x) for x in args]

    result = run_command(
        cmd,
        cwd=str(repo_path),
        timeout=timeout,
    )

    return {
        "success": result["success"],
        "script_path": script_path,
        "output_dir": str(output_dir),
        "result": result,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_path", required=True)
    parser.add_argument("--env_path", required=True)
    parser.add_argument("--script_path", required=True)
    parser.add_argument("--args_json", default="[]")
    parser.add_argument("--output_dir", default="workspace/outputs/inference_run")
    parser.add_argument("--help_only", action="store_true")
    parser.add_argument("--out", default="logs/inference_report.json")

    args = parser.parse_args()

    if args.help_only:
        report = run_script_help(
            repo_path=args.repo_path,
            env_path=args.env_path,
            script_path=args.script_path,
        )
    else:
        inference_args = json.loads(args.args_json)

        report = run_approved_inference(
            repo_path=args.repo_path,
            env_path=args.env_path,
            script_path=args.script_path,
            args=inference_args,
            output_dir=args.output_dir,
        )

    print(json.dumps(report, indent=2, ensure_ascii=False))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved inference report to {out_path}")