"""Preserved & upgraded V2 InteractiveCLI using V3 modular backend services."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ollamaps_v3.backend.app_manager import AppManager
from ollamaps_v3.backend.hardware_monitor import HardwareMonitor
from ollamaps_v3.backend.hf_manager import HuggingFaceManager
from ollamaps_v3.backend.image_engine import ImageEngine
from ollamaps_v3.backend.model_manager import ModelManager
from ollamaps_v3.backend.ollama_manager import OllamaManager
from ollamaps_v3.backend.prompt_enhancement import PromptEnhancer
from ollamaps_v3.backend.reference_manager import ReferenceManager
from ollamaps_v3.backend.settings_manager import SettingsManager
from ollamaps_v3.backend.storage_manager import StorageManager


class Colors:
    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    WARNING = "\033[93m"
    FAIL = "\033[91m"
    ENDC = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"


def get_key() -> str:
    if os.name == "nt":
        import msvcrt

        key = msvcrt.getch()
        if key in (b"\x00", b"\xe0"):
            key = msvcrt.getch()
            if key == b"H":
                return "UP"
            if key == b"P":
                return "DOWN"
            if key == b"K":
                return "LEFT"
            if key == b"M":
                return "RIGHT"
        elif key == b"\r":
            return "ENTER"
        elif key == b"\x1b":
            return "ESC"
        elif key == b"\x03":
            raise KeyboardInterrupt
        return key.decode("utf-8", errors="ignore")
    else:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old_settings = termios.tcgetattr(fd)
        try:
            tty.setraw(sys.stdin.fileno())
            ch = sys.stdin.read(1)
            if ch == "\x1b":
                ch2 = sys.stdin.read(1)
                if ch2 == "[":
                    ch3 = sys.stdin.read(1)
                    if ch3 == "A":
                        return "UP"
                    if ch3 == "B":
                        return "DOWN"
                    if ch3 == "D":
                        return "LEFT"
                    if ch3 == "C":
                        return "RIGHT"
                return "ESC"
            elif ch in ("\r", "\n"):
                return "ENTER"
            elif ch == "\x03":
                raise KeyboardInterrupt
            return ch
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


class V3Context:
    """Shared service container for CLI commands."""

    def __init__(self):
        self.settings = SettingsManager()
        self.storage = StorageManager(self.settings)
        self.hardware = HardwareMonitor(self.settings)
        self.ollama = OllamaManager(self.settings)
        self.hf = HuggingFaceManager(self.settings, self.storage, self.hardware)
        self.models = ModelManager(self.settings, self.ollama, self.hf, self.hardware)
        self.refs = ReferenceManager()
        self.enhancer = PromptEnhancer(self.ollama)
        self.image_engine = ImageEngine(self.settings, self.models, self.refs, self.hardware)
        self.apps = AppManager()


def run_cli_image_session(
    ctx: V3Context,
    repo_id: str,
    mode: str = "normal",
    enhancer_model: Optional[str] = None,
) -> tuple[bool, str]:
    clean_repo = repo_id.strip().strip("/")
    if clean_repo.startswith("http://") or clean_repo.startswith("https://"):
        return False, "Pass a Hugging Face repo ID (e.g. stabilityai/sdxl-turbo), not a full URL."

    meta = ctx.hf.fetch_model_metadata(clean_repo)
    local_snap = ctx.models.resolve_local_snapshot(clean_repo)
    if not local_snap and not meta.get("ok"):
        return False, meta.get("error", "Invalid Hugging Face image repository.")

    if mode not in ("normal", "advanced"):
        mode = "normal"
    if mode == "advanced" and not enhancer_model:
        active_models = [m["name"] for m in ctx.ollama.get_all_models() if m["status"] == "useful"]
        if active_models:
            enhancer_model = active_models[0]
        else:
            print(f"{Colors.WARNING}No active Ollama LLM found; switching to Normal mode.{Colors.ENDC}")
            mode = "normal"

    is_fast = any(k in clean_repo.lower() for k in ("turbo", "schnell", "lightning", "lcm"))
    steps = 4 if is_fast else 20
    guidance = 0.0 if ("turbo" in clean_repo.lower() or "schnell" in clean_repo.lower()) else 7.5
    auto_open = True

    print(f"{Colors.CYAN}{Colors.BOLD}OLLAMAPS IMAGE STUDIO (v3.0){Colors.ENDC}")
    print(f"Target Repo: {clean_repo} | Mode: {mode.upper()} | Output: {ctx.settings.get('storage', 'image_output_dir')}")
    print("Commands: /mode | /steps <n> | /open | /bye\n")

    while True:
        try:
            raw_prompt = input(f"{Colors.CYAN}{Colors.BOLD}Prompt > {Colors.ENDC}").strip()
            if not raw_prompt:
                continue
            if raw_prompt.lower() in ("/bye", "/exit", "exit", "quit"):
                break
            if raw_prompt.lower() == "/mode":
                if mode == "normal":
                    active_models = [m["name"] for m in ctx.ollama.get_all_models() if m["status"] == "useful"]
                    if not active_models:
                        print(f"{Colors.FAIL}No active Ollama LLM found!{Colors.ENDC}")
                        continue
                    enhancer_model = enhancer_model or active_models[0]
                    mode = "advanced"
                    print(f"{Colors.HEADER}Switched to Advanced Mode ({enhancer_model}){Colors.ENDC}")
                else:
                    mode = "normal"
                    print(f"{Colors.GREEN}Switched to Normal Mode{Colors.ENDC}")
                continue
            if raw_prompt.lower().startswith("/steps "):
                try:
                    steps = max(1, int(raw_prompt.split()[1]))
                    print(f"{Colors.GREEN}Steps updated: {steps}{Colors.ENDC}")
                except ValueError:
                    print(f"{Colors.FAIL}Invalid step count.{Colors.ENDC}")
                continue
            if raw_prompt.lower() == "/open":
                auto_open = not auto_open
                print(f"{Colors.GREEN}Auto-open: {'ON' if auto_open else 'OFF'}{Colors.ENDC}")
                continue

            final_prompt = raw_prompt
            if mode == "advanced" and enhancer_model:
                enh = ctx.enhancer.enhance(raw_prompt, enhancer_model, target="image")
                if enh.get("ok"):
                    final_prompt = enh["enhanced_prompt"]
                    print(f"{Colors.WARNING}Enhanced Prompt: {final_prompt}{Colors.ENDC}")
                else:
                    print(f"{Colors.WARNING}{enh.get('error')}{Colors.ENDC}")

            res = ctx.image_engine.generate(
                prompt=final_prompt,
                model_id=clean_repo,
                steps=steps,
                guidance_scale=guidance,
            )
            if res.get("ok"):
                out = res["outputs"][0]
                print(f"{Colors.GREEN}Saved ({res.get('offload_mode')}): {out['path']}{Colors.ENDC}\n")
                if auto_open and os.name == "nt":
                    os.startfile(out["path"])
            else:
                print(f"{Colors.FAIL}{res.get('error')}{Colors.ENDC}\n")
        except KeyboardInterrupt:
            print()
            break
    return True, f"Image generation session completed for '{clean_repo}'."


class InteractiveCLI:
    """Preserved V2 InteractiveCLI backed by Ollamaps V3 services."""

    def __init__(self, ctx: V3Context, launch_gui_cb=None):
        self.ctx = ctx
        self.manager = ctx.ollama
        self.launch_gui_cb = launch_gui_cb
        self.status_message = ""
        self.status_is_error = False

    def clear_screen(self):
        os.system("cls" if os.name == "nt" else "clear")

    def print_banner(self, breadcrumb: str = "Home"):
        self.clear_screen()
        server_online = self.manager.check_server_status()
        srv_badge = f"{Colors.GREEN}* ONLINE{Colors.ENDC}" if server_online else f"{Colors.FAIL}* OFFLINE{Colors.ENDC}"
        print(f"{Colors.CYAN}{Colors.BOLD}============================================================{Colors.ENDC}")
        print(f"{Colors.CYAN}{Colors.BOLD}               OLLAMAPS CLI TOOL v3.0.0                     {Colors.ENDC}")
        print(f"{Colors.CYAN}{Colors.BOLD}============================================================{Colors.ENDC}")
        print(f" Ollama Server: {srv_badge}  |  Location: {Colors.WARNING}{breadcrumb}{Colors.ENDC}")
        print(f"{Colors.DIM}{'-' * 60}{Colors.ENDC}")
        if self.status_message:
            color = Colors.FAIL if self.status_is_error else Colors.GREEN
            print(f"\n {color}{Colors.BOLD}> {self.status_message}{Colors.ENDC}\n")
            self.status_message = ""

    def select_menu(self, title: str, options: List[str], breadcrumb: str) -> int:
        selected_idx = 0
        while True:
            self.print_banner(breadcrumb)
            print(f"\n {Colors.BOLD}{title}{Colors.ENDC}\n")
            for idx, option in enumerate(options):
                if idx == selected_idx:
                    print(f"   {Colors.CYAN}{Colors.BOLD}> {option}{Colors.ENDC}")
                else:
                    print(f"     {option}")
            print(f"\n{Colors.DIM}{'-' * 60}{Colors.ENDC}")
            print(f"{Colors.DIM} [Up/Down] Navigate   [Enter] Select   [ESC/q] Back / Exit{Colors.ENDC}")
            key = get_key()
            if key == "UP":
                selected_idx = (selected_idx - 1) % len(options)
            elif key == "DOWN":
                selected_idx = (selected_idx + 1) % len(options)
            elif key == "ENTER":
                return selected_idx
            elif key in ("ESC", "q", "Q"):
                return -1

    def run(self):
        while True:
            options = [
                "Launch Desktop GUI (PyWebView)",
                "Launch Ollama Chat (Terminal)",
                "Image Generation Studio (HF Repo)",
                "Hugging Face GGUF Pull & Register",
                "Settings (Models & Instructions)",
                "Apps & CLI SDK Manager",
                "List All Models (Quick View)",
                "Exit",
            ]
            choice = self.select_menu("Main Menu:", options, "Home")
            if choice == 0 and self.launch_gui_cb:
                self.launch_gui_cb()
                break
            elif choice == 1:
                self.menu_launch_ollama()
            elif choice == 2:
                self.menu_image_generation()
            elif choice == 3:
                self.menu_huggingface()
            elif choice == 4:
                self.menu_settings()
            elif choice == 5:
                self.menu_sdk_manager()
            elif choice == 6:
                self.menu_quick_list()
            elif choice in (7, -1):
                self.clear_screen()
                print(f"{Colors.CYAN}Ollamaps v3.0.0 closed.{Colors.ENDC}")
                break

    def menu_launch_ollama(self):
        models = [m for m in self.manager.get_all_models() if m["status"] == "useful"]
        if not models:
            self.status_message = "No active (useful) models found."
            self.status_is_error = True
            return
        options = [m["name"] for m in models] + ["Back"]
        choice = self.select_menu("Select active Ollama model:", options, "Home > Launch Ollama")
        if choice != -1 and choice < len(models):
            self.manager.run_ollama_chat(models[choice]["name"])
            self.status_message = f"Ended session for '{models[choice]['name']}'."
            self.status_is_error = False

    def menu_image_generation(self):
        presets = [
            {"name": "SDXL Turbo (Fast - 4 Steps)", "repo": "stabilityai/sdxl-turbo"},
            {"name": "Stable Diffusion v1.5", "repo": "stable-diffusion-v1-5/stable-diffusion-v1-5"},
            {"name": "FLUX.1 Schnell", "repo": "black-forest-labs/FLUX.1-schnell"},
        ]
        options = [f"{p['name']:<34} ({p['repo']})" for p in presets]
        options.append("Enter Custom Hugging Face Repo (owner/repo)")
        options.append("Back")
        choice = self.select_menu("Select Image Model:", options, "Home > Image Studio")
        if choice == -1 or choice == len(presets) + 1:
            return
        if choice == len(presets):
            self.print_banner("Home > Image Studio > Custom")
            repo = input("Repo ID (owner/repo): ").strip()
            if not repo:
                return
        else:
            repo = presets[choice]["repo"]

        mode_choice = self.select_menu(
            f"Select Mode ({repo}):",
            ["Normal Mode (Direct Prompt)", "Advanced Mode (Ollama LLM Enhancer)", "Back"],
            "Home > Image Studio > Mode",
        )
        if mode_choice in (2, -1):
            return
        mode = "normal"
        enhancer = None
        if mode_choice == 1:
            active = [m for m in self.manager.get_all_models() if m["status"] == "useful"]
            if not active:
                self.status_message = "No active Ollama LLM found for Advanced Mode."
                self.status_is_error = True
                return
            m_choice = self.select_menu(
                "Select Enhancer LLM:",
                [m["name"] for m in active] + ["Back"],
                "Home > Image Studio > Enhancer",
            )
            if m_choice == -1 or m_choice == len(active):
                return
            mode = "advanced"
            enhancer = active[m_choice]["name"]
        ok, msg = run_cli_image_session(self.ctx, repo, mode=mode, enhancer_model=enhancer)
        self.status_message = msg
        self.status_is_error = not ok

    def menu_huggingface(self):
        self.print_banner("Home > Hugging Face GGUF")
        print("\n Pull a GGUF repo directly into Ollama (e.g. bartowski/Llama-3.2-3B-Instruct-GGUF)\n")
        repo = input(" Hugging Face Repo ID (blank to cancel): ").strip()
        if not repo:
            return
        alias = input(" Optional Ollama Alias: ").strip()
        ok, msg = self.manager.pull_from_huggingface(repo, alias or None)
        self.status_message = msg
        self.status_is_error = not ok
        input("\nPress Enter to return...")

    def menu_settings(self):
        while True:
            choice = self.select_menu(
                "Settings:",
                ["Models (Useful/Useless & Instructions)", "Storage & Paths Info", "Back"],
                "Home > Settings",
            )
            if choice == 0:
                self.menu_models()
            elif choice == 1:
                self.status_message = f"Models: {self.manager.models_dir} | Quarantine: {self.manager.quarantine_dir}"
                self.status_is_error = False
            elif choice in (2, -1):
                break

    def menu_models(self):
        while True:
            models = self.manager.get_all_models()
            if not models:
                self.status_message = "No Ollama models found."
                self.status_is_error = True
                return
            options = [
                f"{m['name']:<32} [{'ACTIVE / USEFUL' if m['status'] == 'useful' else 'DISABLED / USELESS'}]"
                for m in models
            ] + ["Back"]
            choice = self.select_menu("Manage Model:", options, "Home > Settings > Models")
            if choice == -1 or choice == len(models):
                break
            self.menu_model_action(models[choice])

    def menu_model_action(self, model: Dict[str, Any]):
        model_name = model["name"]
        while True:
            cur = next((m["status"] for m in self.manager.get_all_models() if m["name"] == model_name), model["status"])
            if cur == "useful":
                options = ["Make useless (Disable)", "Edit Instructions (SYSTEM prompt)", "Run Model", "Back"]
            else:
                options = ["Make useful (Restore)", "Back"]
            choice = self.select_menu(f"Model: {model_name} ({cur.upper()})", options, f"Home > Models > {model_name}")
            if cur == "useful":
                if choice == 0:
                    ok, msg = self.manager.make_useless(model_name)
                    self.status_message, self.status_is_error = msg, not ok
                elif choice == 1:
                    self.menu_edit_instructions(model_name)
                elif choice == 2:
                    self.manager.run_ollama_chat(model_name)
                elif choice in (3, -1):
                    break
            else:
                if choice == 0:
                    ok, msg = self.manager.make_useful(model_name)
                    self.status_message, self.status_is_error = msg, not ok
                elif choice in (1, -1):
                    break

    def menu_edit_instructions(self, model_name: str):
        self.print_banner(f"Home > Models > {model_name} > Instructions")
        current_sys = self.manager.get_model_system_prompt(model_name)
        print(f"\nModel: {model_name}\nCurrent Instructions:\n{current_sys or '(none)'}\n")
        print("Enter new instructions (type END on its own line to save, CANCEL to abort):")
        lines: List[str] = []
        while True:
            line = input()
            if line.strip() == "END":
                break
            if line.strip() == "CANCEL":
                self.status_message = "Cancelled."
                return
            lines.append(line)
        new_prompt = "\n".join(lines).strip()
        if not new_prompt:
            self.status_message = "Empty instructions; no changes made."
            self.status_is_error = True
            return
        target = input("Save as new model name (leave blank to overwrite): ").strip()
        ok, msg = self.manager.update_model_instructions(model_name, new_prompt, target or None)
        self.status_message, self.status_is_error = msg, not ok

    def menu_sdk_manager(self):
        while True:
            apps = [a for a in self.ctx.apps.list_apps() if a["can_install"]]
            options = [f"{a['name']:<24} [{'INSTALLED' if a['installed'] else 'NOT INSTALLED'}]" for a in apps]
            options.append("Install Custom NPM Package")
            options.append("Back")
            choice = self.select_menu("Apps & CLI SDK Manager:", options, "Home > Apps")
            if choice == -1 or choice == len(apps) + 1:
                break
            if choice == len(apps):
                pkg = input("\nNPM package name: ").strip()
                if pkg:
                    res = self.ctx.apps.install_custom_npm(pkg)
                    self.status_message = res.get("message") or res.get("error", "")
                    self.status_is_error = not res.get("ok")
            else:
                sel = apps[choice]
                ans = input(f"\nInstall '{sel['name']}' using `{sel['install_command']}`? [y/N]: ").strip().lower()
                if ans in ("y", "yes", "e", "evet"):
                    res = self.ctx.apps.install_app(sel["id"], log_cb=print)
                    self.status_message = res.get("message") or res.get("error", "")
                    self.status_is_error = not res.get("ok")
                    input("\nPress Enter to continue...")

    def menu_quick_list(self):
        self.print_banner("Home > Quick List")
        for m in self.manager.get_all_models():
            print(f" - {m['name']:<35} [{m['status'].upper()}]")
        input("\nPress Enter to continue...")


def print_help() -> None:
    print(
        """
ollamaps v3.0.0 - Local AI Desktop Platform & CLI

Usage:
  ollamaps --gui                               Launch the PyWebView Desktop Application
  ollamaps                                     Launch interactive terminal menu
  ollamaps run <model>                         Start Ollama chat in terminal
  ollamaps run <owner/repo> [--advanced]       Run Hugging Face image generation in terminal
  ollamaps hf <repo> [alias]                   Pull Hugging Face GGUF model into Ollama
  ollamaps instruct <model>                    Edit model SYSTEM instructions
  ollamaps sdk                                 Open CLI SDK / Apps manager
  ollamaps make useless <model>                Quarantine an Ollama model
  ollamaps make useful <model>                 Restore a quarantined Ollama model
  ollamaps list                                List active and quarantined models
  ollamaps --help                              Show this help message
"""
    )
