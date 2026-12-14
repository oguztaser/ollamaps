"""Modular external AI app & terminal registry, detection, install, and launch."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


@dataclass
class AppDefinition:
    id: str
    name: str
    icon: str
    description: str
    category: str
    executables: List[str]
    extra_paths: List[str] = field(default_factory=list)
    install_method: str = "npm"  # npm | powershell | builtin
    install_command: str = ""
    launch_command: str = ""
    is_gui: bool = False
    npm_package: str = ""


def _common_extra_bins() -> List[str]:
    home = Path.home()
    appdata = Path(os.environ.get("APPDATA", str(home / "AppData" / "Roaming")))
    localappdata = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
    return [
        str(appdata / "npm"),
        str(home / ".local" / "bin"),
        str(home / ".hermes" / "bin"),
        str(localappdata / "GitHubCopilotCLI"),
        str(localappdata / "Programs" / "Hermes Desktop"),
        str(localappdata / "Programs"),
    ]


class AppManager:
    """Manages all 14 required AI developer tools and Terminal (Normal)."""

    def __init__(self):
        self.registry: List[AppDefinition] = self._build_registry()

    def _build_registry(self) -> List[AppDefinition]:
        localappdata = os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))
        return [
            AppDefinition(
                id="claude-code",
                name="Claude Code",
                icon="terminal-square",
                description="Anthropic's agentic coding CLI for repository editing and terminal tasks.",
                category="Agent CLI",
                executables=["claude", "claude.cmd", "claude.exe"],
                install_method="npm",
                npm_package="@anthropic-ai/claude-code",
                install_command="npm install -g @anthropic-ai/claude-code",
                launch_command="claude",
            ),
            AppDefinition(
                id="codex-cli",
                name="Codex CLI",
                icon="code-2",
                description="OpenAI's local terminal coding agent CLI.",
                category="Agent CLI",
                executables=["codex", "codex.cmd", "codex.exe"],
                install_method="npm",
                npm_package="@openai/codex",
                install_command="npm install -g @openai/codex",
                launch_command="codex",
            ),
            AppDefinition(
                id="openclaw",
                name="OpenClaw",
                icon="bot",
                description="Open-source autonomous personal AI assistant and daemon CLI.",
                category="Agent CLI",
                executables=["openclaw", "openclaw.cmd", "openclaw.exe"],
                install_method="npm",
                npm_package="openclaw@latest",
                install_command="npm install -g openclaw@latest --allow-scripts=openclaw",
                launch_command="openclaw",
            ),
            AppDefinition(
                id="opencode",
                name="OpenCode",
                icon="square-terminal",
                description="Open-source terminal AI coding assistant supporting local Ollama models.",
                category="Agent CLI",
                executables=["opencode", "opencode.cmd", "opencode.exe"],
                install_method="npm",
                npm_package="opencode-ai",
                install_command="npm install -g opencode-ai",
                launch_command="opencode",
            ),
            AppDefinition(
                id="hermes-agent",
                name="Hermes Agent",
                icon="sparkles",
                description="Nous Research's terminal-first autonomous AI agent.",
                category="Agent CLI",
                executables=["hermes", "hermes.exe", "hermes.cmd"],
                install_method="powershell",
                install_command='powershell -ExecutionPolicy Bypass -Command "iex (irm https://hermes-agent.nousresearch.com/install.ps1)"',
                launch_command="hermes",
            ),
            AppDefinition(
                id="hermes-desktop",
                name="Hermes Desktop",
                icon="monitor",
                description="Nous Research's native desktop GUI client for Hermes Agent.",
                category="Desktop App",
                executables=["Hermes Desktop.exe", "hermes-desktop.exe", "hermes-desktop"],
                extra_paths=[
                    str(Path(localappdata) / "Programs" / "Hermes Desktop" / "Hermes Desktop.exe"),
                    str(Path(localappdata) / "Hermes Desktop" / "Hermes Desktop.exe"),
                ],
                install_method="powershell",
                install_command="hermes desktop",
                launch_command="hermes desktop",
                is_gui=True,
            ),
            AppDefinition(
                id="droid",
                name="Droid",
                icon="cpu",
                description="Factory AI's terminal software engineering agent CLI.",
                category="Agent CLI",
                executables=["droid", "droid.exe", "droid.cmd"],
                install_method="powershell",
                install_command='powershell -ExecutionPolicy Bypass -Command "irm https://app.factory.ai/cli/windows | iex"',
                launch_command="droid",
            ),
            AppDefinition(
                id="pi",
                name="Pi",
                icon="command",
                description="Minimalist coding agent harness CLI by Earendil Works.",
                category="Agent CLI",
                executables=["pi", "pi.cmd", "pi.exe"],
                install_method="powershell",
                install_command='powershell -ExecutionPolicy Bypass -Command "irm https://pi.dev/install.ps1 | iex"',
                launch_command="pi",
            ),
            AppDefinition(
                id="cline",
                name="Cline",
                icon="layers",
                description="Autonomous coding agent CLI for editing, commands, and workflows.",
                category="Agent CLI",
                executables=["cline", "cline.cmd", "cline.exe"],
                install_method="npm",
                npm_package="cline",
                install_command="npm install -g cline",
                launch_command="cline",
            ),
            AppDefinition(
                id="copilot-cli",
                name="Copilot CLI",
                icon="git-branch",
                description="GitHub Copilot terminal assistant CLI.",
                category="Agent CLI",
                executables=["copilot", "copilot.exe", "copilot.cmd"],
                extra_paths=[str(Path(localappdata) / "GitHubCopilotCLI" / "copilot.exe")],
                install_method="npm",
                npm_package="@github/copilot",
                install_command="npm install -g @github/copilot",
                launch_command="copilot",
            ),
            AppDefinition(
                id="oh-my-pi",
                name="Oh My Pi",
                icon="terminal",
                description="Batteries-included coding agent fork of Pi.",
                category="Agent CLI",
                executables=["omp", "omp.cmd", "omp.exe"],
                install_method="npm",
                npm_package="@oh-my-pi/pi-coding-agent",
                install_command="npm install -g @oh-my-pi/pi-coding-agent",
                launch_command="omp",
            ),
            AppDefinition(
                id="deepseek-harness",
                name="DeepSeek Harness",
                icon="workflow",
                description="DeepSeek AI coding harness and local web runner (dsh).",
                category="Agent CLI",
                executables=["dsh", "dsh.cmd", "dsh.exe"],
                install_method="npm",
                npm_package="@deepseek-ai/dsh",
                install_command="npm install -g @deepseek-ai/dsh",
                launch_command="dsh web",
            ),
            AppDefinition(
                id="qwen-code",
                name="Qwen Code",
                icon="braces",
                description="Alibaba Qwen open-source agentic coding CLI.",
                category="Agent CLI",
                executables=["qwen", "qwen.cmd", "qwen.exe", "qwen-code", "qwen-code.cmd"],
                install_method="npm",
                npm_package="@qwen-code/qwen-code@latest",
                install_command="npm install -g @qwen-code/qwen-code@latest",
                launch_command="qwen",
            ),
            AppDefinition(
                id="terminal",
                name="Terminal (Normal)",
                icon="square-chevron-right",
                description="Standard Windows terminal shell (Windows Terminal / PowerShell / CMD).",
                category="System",
                executables=["wt.exe", "powershell.exe", "cmd.exe"],
                install_method="builtin",
                install_command="",
                launch_command="wt.exe" if shutil.which("wt.exe") else "powershell.exe",
                is_gui=True,
            ),
        ]

    def _find_executable(self, app: AppDefinition) -> Optional[str]:
        for exe in app.executables:
            found = shutil.which(exe)
            if found:
                return found
        for p_str in app.extra_paths:
            p = Path(p_str)
            if p.exists() and p.is_file():
                return str(p)
        for base in _common_extra_bins():
            base_path = Path(base)
            if not base_path.exists():
                continue
            for exe in app.executables:
                candidate = base_path / exe
                if candidate.exists() and candidate.is_file():
                    return str(candidate)
        return None

    def get_app(self, app_id: str) -> Optional[AppDefinition]:
        for app in self.registry:
            if app.id == app_id:
                return app
        return None

    def list_apps(self) -> List[Dict[str, Any]]:
        npm_available = shutil.which("npm") is not None
        items: List[Dict[str, Any]] = []
        for app in self.registry:
            exe_path = self._find_executable(app)
            installed = exe_path is not None
            # Special case: Hermes Desktop can also be launched via `hermes desktop` if hermes CLI exists
            if app.id == "hermes-desktop" and not installed:
                hermes_cli = self._find_executable(self.get_app("hermes-agent"))  # type: ignore[arg-type]
                launch_cmd = "hermes desktop" if hermes_cli else app.launch_command
            elif app.id == "terminal":
                launch_cmd = exe_path or "powershell.exe"
            else:
                launch_cmd = f'"{exe_path}"' if (exe_path and " " in exe_path) else (exe_path or app.launch_command)

            items.append(
                {
                    "id": app.id,
                    "name": app.name,
                    "icon": app.icon,
                    "description": app.description,
                    "category": app.category,
                    "installed": installed,
                    "executable_path": exe_path or "",
                    "install_method": app.install_method,
                    "install_command": app.install_command,
                    "launch_command": launch_cmd if installed else app.launch_command,
                    "npm_available": npm_available,
                    "can_install": app.install_method != "builtin",
                }
            )
        return items

    def install_app(
        self,
        app_id: str,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        app = self.get_app(app_id)
        if not app:
            return {"ok": False, "error": f"Unknown app id: {app_id}"}
        if app.install_method == "builtin":
            return {"ok": True, "message": f"{app.name} is built into Windows."}
        if app.install_method == "npm" and not shutil.which("npm"):
            return {"ok": False, "error": "Node.js / npm was not found on PATH. Install Node.js first."}

        cmd = app.install_command
        if app.id == "hermes-desktop" and not shutil.which("hermes"):
            return {
                "ok": False,
                "error": "Install Hermes Agent first or download Hermes Desktop from https://hermes-agent.nousresearch.com",
            }

        try:
            proc = subprocess.Popen(
                cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            output_lines: List[str] = []
            if proc.stdout:
                for line in proc.stdout:
                    cleaned = line.rstrip("\r\n")
                    output_lines.append(cleaned)
                    if log_cb:
                        log_cb(cleaned)
            rc = proc.wait(timeout=600)
            if rc == 0:
                return {"ok": True, "message": f"Installed {app.name}.", "output": "\n".join(output_lines[-40:])}
            return {
                "ok": False,
                "error": f"Installation exited with code {rc}.",
                "output": "\n".join(output_lines[-40:]),
            }
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def install_custom_npm(self, package_name: str) -> Dict[str, Any]:
        clean_pkg = (package_name or "").strip()
        if not clean_pkg or any(ch in clean_pkg for ch in ";&|`$><\n\r"):
            return {"ok": False, "error": "Invalid npm package name."}
        npm_exec = shutil.which("npm")
        if not npm_exec:
            return {"ok": False, "error": "npm was not found on PATH."}
        res = subprocess.run(
            [npm_exec, "install", "-g", clean_pkg],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if res.returncode == 0:
            return {"ok": True, "message": f"Installed '{clean_pkg}' globally."}
        return {"ok": False, "error": (res.stderr or res.stdout or "npm install failed").strip()}

    def launch_app(self, app_id: str, working_dir: Optional[str] = None) -> Dict[str, Any]:
        app = self.get_app(app_id)
        if not app:
            return {"ok": False, "error": f"Unknown app id: {app_id}"}

        cwd = working_dir if (working_dir and Path(working_dir).is_dir()) else str(Path.cwd())
        exe_path = self._find_executable(app)
        if not exe_path:
            return {"ok": False, "error": f"{app.name} is not installed on this system."}

        try:
            if os.name == "nt":
                if app.id == "terminal":
                    if Path(exe_path).name.lower() == "wt.exe":
                        subprocess.Popen([exe_path, "-d", cwd])
                    else:
                        subprocess.Popen(
                            [exe_path],
                            cwd=cwd,
                            creationflags=subprocess.CREATE_NEW_CONSOLE,
                        )
                    return {"ok": True, "message": f"Launched {app.name} ({exe_path})."}

                if app.is_gui:
                    subprocess.Popen([exe_path], cwd=cwd)
                    return {"ok": True, "message": f"Launched {app.name}."}

                # Launch CLI tool inside a real Windows terminal window
                cmd_line = app.launch_command
                wt = shutil.which("wt.exe")
                if wt:
                    subprocess.Popen([wt, "-d", cwd, "cmd.exe", "/k", cmd_line])
                else:
                    subprocess.Popen(
                        ["cmd.exe", "/k", cmd_line],
                        cwd=cwd,
                        creationflags=subprocess.CREATE_NEW_CONSOLE,
                    )
                return {"ok": True, "message": f"Launched {app.name} in a new terminal window."}
            else:
                subprocess.Popen([exe_path], cwd=cwd)
                return {"ok": True, "message": f"Launched {app.name}."}
        except Exception as exc:
            return {"ok": False, "error": f"Failed to launch {app.name}: {exc}"}
