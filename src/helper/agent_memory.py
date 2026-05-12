"""
helper/agent_memory.py — Persistent memory for the agent.
"""
import json
from pathlib import Path
from datetime import datetime, timezone


class AgentMemory:
    """
    Persistent memory for the agent.
    Stores discovered facts, completed steps, and key paths.
    Prevents the model from repeating work or guessing paths.
    """

    def __init__(self, memory_dir: Path, repo_name: str):
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self.repo_name = repo_name
        self.path = self.memory_dir / f"{repo_name}_memory.json"
        self.data = self._load()

    def _load(self) -> dict:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return self._empty()

    def _empty(self) -> dict:
        return {
            "repo_name": self.repo_name,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "last_updated_utc": "",
            "paths": {
                "repo_path": "",
                "env_path": "",
                "python_bin": "",
                "pip_bin": "",
            },
            "discovered": {
                "importable_modules": [],
                "package_roots": [],
                "entry_points": [],
                "config_files": [],
                "checkpoint_files": [],
                "shell_scripts": [],
                "has_requirements_txt": False,
                "has_setup_py": False,
                "has_pyproject_toml": False,
                "has_download_sh": False,
                "missing_resources": [],
            },
            "completed": {
                "inspect_repo_state": False,
                "read_readme": False,
                "build_repo_map": False,
                "create_venv": False,
                "upgrade_pip": False,
                "install_editable": False,
                "install_requirements": False,
                "run_download_script": False,
                "test_import_success": False,
                "verify_resources": False,
            },
            "import_results": {},
            "resources": {
                "checkpoints_verified": [],
                "configs_verified": [],
                "missing": [],
                "last_verification_ready": None,
            },
            "errors": [],
        }

    def save(self):
        self.data["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            self.path.write_text(
                json.dumps(self.data, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    # ── SETTERS ──

    def set_repo_path(self, repo_path: str):
        self.data["paths"]["repo_path"] = repo_path
        self.save()

    def set_env_path(self, env_path: str):
        self.data["paths"]["env_path"] = env_path
        self.data["paths"]["python_bin"] = str(Path(env_path) / "bin" / "python")
        self.data["paths"]["pip_bin"] = str(Path(env_path) / "bin" / "pip")
        self.save()

    def mark_completed(self, step_name: str):
        if step_name in self.data["completed"]:
            self.data["completed"][step_name] = True
            self.save()

    def set_discovered(self, key: str, value):
        # Allow dynamic keys — don't silently drop unknown keys
        self.data["discovered"][key] = value
        self.save()

    def get_discovered(self, key: str, default=None):
        return self.data["discovered"].get(key, default)

    def add_import_result(self, module: str, success: bool):
        self.data["import_results"][module] = success
        if success:
            self.data["completed"]["test_import_success"] = True
        self.save()

    def add_verified_resource(self, resource_type: str, path: str):
        key = f"{resource_type}s_verified"
        if key in self.data["resources"]:
            if path not in self.data["resources"][key]:
                self.data["resources"][key].append(path)
                self.save()

    def set_resource_verification(self, ready: bool, missing: list = None):
        self.data["resources"]["last_verification_ready"] = ready
        if missing is not None:
            self.data["resources"]["missing"] = missing
        if ready:
            self.data["completed"]["verify_resources"] = True
        self.save()

    def add_error(self, tool: str, error: str):
        entry = {"tool": tool, "error": error[:200]}
        self.data["errors"] = self.data["errors"][-4:] + [entry]
        self.save()

    # ── GETTERS ──

    def get_env_path(self) -> str:
        return self.data["paths"].get("env_path", "")

    def get_repo_path(self) -> str:
        return self.data["paths"].get("repo_path", "")

    def is_completed(self, step_name: str) -> bool:
        return self.data["completed"].get(step_name, False)

    def get_importable_modules(self) -> list:
        return self.data["discovered"].get("importable_modules", [])

    # ── CONTEXT FOR LLM ──

    def to_context_string(self) -> str:
        """Generate compact string to inject into LLM prompt."""
        lines = ["=== AGENT MEMORY ==="]

        paths = self.data["paths"]
        if paths["repo_path"]:
            lines.append(f"REPO: {paths['repo_path']}")
        if paths["env_path"]:
            lines.append(f"ENV: {paths['env_path']}")

        completed = [k for k, v in self.data["completed"].items() if v]
        if completed:
            lines.append(f"DONE: {', '.join(completed)}")

        remaining = [k for k, v in self.data["completed"].items() if not v]
        if remaining:
            lines.append(f"TODO: {', '.join(remaining)}")

        disc = self.data["discovered"]
        if disc.get("importable_modules"):
            lines.append(f"IMPORT_MODULES: {disc['importable_modules']}")
        if disc.get("checkpoint_files"):
            lines.append(f"CHECKPOINTS: {disc['checkpoint_files'][:5]}")
        if disc.get("config_files"):
            lines.append(f"CONFIGS: {disc['config_files'][:5]}")
        if disc.get("shell_scripts"):
            lines.append(f"SCRIPTS: {disc['shell_scripts']}")
        lines.append(f"HAS_DOWNLOAD_SH: {disc.get('has_download_sh', False)}")

        if self.data["import_results"]:
            lines.append(f"IMPORTS: {self.data['import_results']}")

        res = self.data["resources"]
        if res.get("last_verification_ready") is not None:
            lines.append(f"RESOURCES_READY: {res['last_verification_ready']}")
        if res.get("missing"):
            lines.append(f"MISSING: {res['missing']}")

        if self.data["errors"]:
            lines.append(f"ERRORS: {self.data['errors'][-2:]}")

        lines.append("=== END MEMORY ===")
        return "\n".join(lines)