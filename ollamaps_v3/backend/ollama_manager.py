"""Core Ollama management, API streaming chat, and Modelfile operations."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple


def normalize_ollama_url(raw_host: Optional[str] = None) -> str:
    """Normalize OLLAMA_HOST values (e.g. '0.0.0.0:11434' -> 'http://127.0.0.1:11434')."""
    val = (raw_host or os.environ.get("OLLAMA_HOST", "") or "http://127.0.0.1:11434").strip()
    if not val:
        return "http://127.0.0.1:11434"
    if "://" not in val:
        val = f"http://{val}"
    val = val.replace("://0.0.0.0", "://127.0.0.1").replace("://[::]", "://127.0.0.1")
    return val.rstrip("/")


class ConversationStore:
    """Persistent conversation history stored under ~/.ollamaps/conversations.json."""

    def __init__(self, path: Optional[Path] = None):
        self.path = path or (Path.home() / ".ollamaps" / "conversations.json")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save(self, items: List[Dict[str, Any]]) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    def list_conversations(self) -> List[Dict[str, Any]]:
        items = self._load()
        items.sort(key=lambda c: c.get("updated_at", ""), reverse=True)
        return items

    def get_conversation(self, conv_id: str) -> Optional[Dict[str, Any]]:
        for conv in self._load():
            if conv.get("id") == conv_id:
                return conv
        return None

    def create_conversation(self, title: str = "New Chat", model: str = "") -> Dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        conv = {
            "id": str(uuid.uuid4()),
            "title": title.strip() or "New Chat",
            "model": model,
            "created_at": now,
            "updated_at": now,
            "messages": [],
        }
        items = self._load()
        items.insert(0, conv)
        self._save(items)
        return conv

    def append_message(
        self,
        conv_id: str,
        role: str,
        content: str,
        model: str = "",
        attachments: Optional[List[Dict[str, Any]]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        items = self._load()
        now = datetime.now(timezone.utc).isoformat()
        for conv in items:
            if conv.get("id") == conv_id:
                msg: Dict[str, Any] = {
                    "id": str(uuid.uuid4()),
                    "role": role,
                    "content": content,
                    "timestamp": now,
                }
                if attachments:
                    msg["attachments"] = attachments
                if metadata:
                    msg["metadata"] = metadata
                conv.setdefault("messages", []).append(msg)
                if model:
                    conv["model"] = model
                if conv.get("title") in ("", "New Chat") and role == "user" and content.strip():
                    conv["title"] = content.strip().splitlines()[0][:48]
                conv["updated_at"] = now
                self._save(items)
                return conv
        return None

    def delete_conversation(self, conv_id: str) -> bool:
        items = self._load()
        new_items = [c for c in items if c.get("id") != conv_id]
        if len(new_items) == len(items):
            return False
        self._save(new_items)
        return True



class _ThinkTagFilter:
    """Strips <think>...</think> blocks from streaming LLM output, handling split tags."""

    OPEN_TAG = "<think>"
    CLOSE_TAG = "</think>"

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._skip_leading_ws = False

    def feed(self, text: str) -> str:
        if not text:
            return ""
        self._buf += text
        out: List[str] = []

        while self._buf:
            if self._in_think:
                idx = self._buf.find(self.CLOSE_TAG)
                if idx != -1:
                    self._buf = self._buf[idx + len(self.CLOSE_TAG):]
                    self._in_think = False
                    self._skip_leading_ws = True
                    continue
                keep = self._partial_suffix_len(self._buf, self.CLOSE_TAG)
                self._buf = self._buf[-keep:] if keep else ""
                break
            else:
                idx = self._buf.find(self.OPEN_TAG)
                if idx != -1:
                    if idx > 0:
                        out.append(self._emit(self._buf[:idx]))
                    self._buf = self._buf[idx + len(self.OPEN_TAG):]
                    self._in_think = True
                    continue
                keep = self._partial_suffix_len(self._buf, self.OPEN_TAG)
                if keep:
                    emit_part = self._buf[:-keep]
                    self._buf = self._buf[-keep:]
                    if emit_part:
                        out.append(self._emit(emit_part))
                    break
                out.append(self._emit(self._buf))
                self._buf = ""

        return "".join(out)

    def flush(self) -> str:
        if self._in_think or not self._buf:
            self._buf = ""
            return ""
        res = self._emit(self._buf)
        self._buf = ""
        return res

    def _emit(self, chunk: str) -> str:
        if self._skip_leading_ws:
            chunk = chunk.lstrip("\r\n")
            if chunk:
                self._skip_leading_ws = False
        return chunk

    @staticmethod
    def _partial_suffix_len(text: str, tag: str) -> int:
        max_k = min(len(text), len(tag) - 1)
        for k in range(max_k, 0, -1):
            if text.endswith(tag[:k]):
                return k
        return 0


class OllamaManager:
    """Manages Ollama models, manifests (v1 & v2), quarantine, Modelfiles, and chat API."""

    def __init__(self, settings_manager=None):
        self.settings = settings_manager
        self.quarantine_dir = Path.home() / ".ollamaps" / "quarantine"
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        self.conversations = ConversationStore()

    @property
    def models_dir(self) -> Path:
        if self.settings:
            configured = str(self.settings.get("storage", "ollama_models_dir", "")).strip()
            if configured:
                return Path(configured)
        env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
        if env_dir:
            return Path(env_dir)
        return Path.home() / ".ollama" / "models"

    @property
    def manifests_dirs(self) -> List[Path]:
        """Return active manifest directories prioritizing manifests-v2 before manifests."""
        dirs: List[Path] = []
        v2 = self.models_dir / "manifests-v2"
        v1 = self.models_dir / "manifests"
        if v2.exists():
            dirs.append(v2)
        if v1.exists():
            dirs.append(v1)
        if not dirs:
            dirs.append(v2 if (self.models_dir / "metadata").exists() else v1)
        return dirs

    @property
    def primary_manifests_dir(self) -> Path:
        return self.manifests_dirs[0]

    @property
    def api_url(self) -> str:
        if self.settings:
            net = self.settings.get("network") or {}
            host = net.get("host", "127.0.0.1") or "127.0.0.1"
            port = int(net.get("port", 11434) or 11434)
            env_host = os.environ.get("OLLAMA_HOST", "").strip()
            if env_host:
                return normalize_ollama_url(env_host)
            return normalize_ollama_url(f"http://{host}:{port}")
        return normalize_ollama_url()

    def _detect_default_registry(self, manifests_dir: Path) -> str:
        if (manifests_dir / "ollama.com").exists():
            return "ollama.com"
        if (manifests_dir / "registry.ollama.ai").exists():
            return "registry.ollama.ai"
        return "ollama.com" if manifests_dir.name == "manifests-v2" else "registry.ollama.ai"

    def _parse_model_name(self, model_name: str, manifests_dir: Path) -> Tuple[str, str, str]:
        registry = self._detect_default_registry(manifests_dir)
        namespace = "library"

        if ":" in model_name:
            name_part, tag = model_name.rsplit(":", 1)
        else:
            name_part, tag = model_name, "latest"

        parts = name_part.split("/")
        if len(parts) == 1:
            model = parts[0]
        elif len(parts) == 2:
            namespace, model = parts[0], parts[1]
        else:
            registry, namespace, model = parts[0], parts[1], "/".join(parts[2:])

        return registry, namespace, f"{model}/{tag}"

    def _find_manifest_paths(self, model_name: str) -> Tuple[Optional[Path], Path, Path]:
        """Locate active manifest across manifests-v2 / manifests and corresponding quarantine path."""
        for mdir in self.manifests_dirs:
            registry, namespace, model_tag = self._parse_model_name(model_name, mdir)
            for reg in (registry, "ollama.com", "registry.ollama.ai"):
                rel_path = Path(reg) / namespace / model_tag
                candidate = mdir / rel_path
                if candidate.exists():
                    return candidate, self.quarantine_dir / rel_path, mdir

        # Default target if restoring from quarantine
        default_dir = self.primary_manifests_dir
        registry, namespace, model_tag = self._parse_model_name(model_name, default_dir)
        for reg in (registry, "ollama.com", "registry.ollama.ai"):
            rel_path = Path(reg) / namespace / model_tag
            q_candidate = self.quarantine_dir / rel_path
            if q_candidate.exists():
                target_mdir = (
                    (self.models_dir / "manifests-v2")
                    if reg == "ollama.com" and (self.models_dir / "manifests-v2").exists()
                    else default_dir
                )
                return target_mdir / rel_path, q_candidate, target_mdir

        rel_path = Path(registry) / namespace / model_tag
        return None, self.quarantine_dir / rel_path, default_dir

    def _extract_display_name(self, rel: Path) -> Optional[str]:
        parts = rel.parts
        if len(parts) < 4:
            return None
        reg, ns = parts[0], parts[1]
        model_name = "/".join(parts[2:-1])
        tag = parts[-1]
        if reg in ("registry.ollama.ai", "ollama.com"):
            return f"{model_name}:{tag}" if ns == "library" else f"{ns}/{model_name}:{tag}"
        return f"{reg}/{ns}/{model_name}:{tag}"

    def _get_api_models_meta(self) -> Dict[str, Dict[str, Any]]:
        """Fetch live models with sizes and details from Ollama HTTP API (/api/tags)."""
        result: Dict[str, Dict[str, Any]] = {}
        try:
            req = urllib.request.Request(f"{self.api_url}/api/tags", method="GET")
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                for m in data.get("models", []):
                    name = (m.get("name") or "").strip()
                    if name:
                        result[name] = m
            if result:
                return result
        except Exception:
            pass

        # CLI fallback if HTTP API is offline
        try:
            res = subprocess.run(
                ["ollama", "list"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if res.returncode == 0:
                for line in res.stdout.splitlines()[1:]:
                    parts = line.split()
                    if parts:
                        result[parts[0].strip()] = {"name": parts[0].strip()}
        except Exception:
            pass
        return result

    def get_all_models(self) -> List[Dict[str, Any]]:
        """List active ('useful') and quarantined ('useless') Ollama models across v2/v1 manifests."""
        models: Dict[str, Dict[str, Any]] = {}
        api_meta = self._get_api_models_meta()

        # If API is online, prefer manifests-v2 if it exists, and mark models present in API first
        for mdir in self.manifests_dirs:
            if not mdir.exists():
                continue
            for root, _, files in os.walk(mdir):
                for file in files:
                    full_path = Path(root) / file
                    display_name = self._extract_display_name(full_path.relative_to(mdir))
                    if not display_name or display_name in models:
                        continue
                    # Only treat legacy manifests/ entries as active if API knows them OR manifests-v2 doesn't exist
                    if mdir.name == "manifests" and (self.models_dir / "manifests-v2").exists():
                        if api_meta and display_name not in api_meta:
                            continue
                    meta = api_meta.get(display_name, {})
                    models[display_name] = {
                        "name": display_name,
                        "status": "useful",
                        "path": str(full_path),
                        "manifest_store": mdir.name,
                        "size_bytes": int(meta.get("size", 0) or 0),
                        "modified_at": meta.get("modified_at", ""),
                        "details": meta.get("details", {}),
                    }

        for name, meta in api_meta.items():
            if name not in models:
                models[name] = {
                    "name": name,
                    "status": "useful",
                    "path": "ollama-api",
                    "manifest_store": "api",
                    "size_bytes": int(meta.get("size", 0) or 0),
                    "modified_at": meta.get("modified_at", ""),
                    "details": meta.get("details", {}),
                }

        if self.quarantine_dir.exists():
            for root, _, files in os.walk(self.quarantine_dir):
                for file in files:
                    full_path = Path(root) / file
                    display_name = self._extract_display_name(full_path.relative_to(self.quarantine_dir))
                    if not display_name:
                        continue
                    if display_name not in models:
                        models[display_name] = {
                            "name": display_name,
                            "status": "useless",
                            "path": str(full_path),
                            "manifest_store": "quarantine",
                            "size_bytes": 0,
                            "modified_at": "",
                            "details": {},
                        }

        return sorted(models.values(), key=lambda x: x["name"].lower())

    def make_useless(self, model_name: str) -> Tuple[bool, str]:
        """Temporarily quarantine an active Ollama model without deleting blobs."""
        active_path, quarantine_path, base_dir = self._find_manifest_paths(model_name)
        if quarantine_path.exists() and (not active_path or not active_path.exists()):
            return False, f"'{model_name}' is already disabled (useless)."
        if not active_path or not active_path.exists():
            return False, f"Model '{model_name}' was not found in {self.models_dir}."

        subprocess.run(
            ["ollama", "stop", model_name],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        try:
            quarantine_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(active_path), str(quarantine_path))
            self._cleanup_empty_dirs(active_path.parent, base_dir)
            return True, f"Disabled '{model_name}' (moved manifest to quarantine)."
        except PermissionError:
            return False, "Permission error while moving model manifest."
        except Exception as exc:
            return False, f"Failed to disable '{model_name}': {exc}"

    def make_useful(self, model_name: str) -> Tuple[bool, str]:
        """Restore a quarantined Ollama model."""
        active_path, quarantine_path, _ = self._find_manifest_paths(model_name)
        if active_path and active_path.exists():
            return False, f"'{model_name}' is already active (useful)."
        if not quarantine_path.exists():
            return False, f"'{model_name}' was not found in quarantine."
        if active_path is None:
            rel = quarantine_path.relative_to(self.quarantine_dir)
            active_path = self.primary_manifests_dir / rel

        try:
            active_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(quarantine_path), str(active_path))
            self._cleanup_empty_dirs(quarantine_path.parent, self.quarantine_dir)
            return True, f"Restored '{model_name}' to active models."
        except PermissionError:
            return False, "Permission error while restoring model manifest."
        except Exception as exc:
            return False, f"Failed to restore '{model_name}': {exc}"

    def _cleanup_empty_dirs(self, current_dir: Path, stop_dir: Path) -> None:
        while current_dir != stop_dir and current_dir.exists():
            try:
                if not any(current_dir.iterdir()):
                    current_dir.rmdir()
                    current_dir = current_dir.parent
                else:
                    break
            except Exception:
                break

    def check_server_status(self) -> bool:
        try:
            req = urllib.request.Request(self.api_url, method="GET")
            with urllib.request.urlopen(req, timeout=1.5) as resp:
                return resp.status == 200
        except Exception:
            return False

    def get_model_details(self, model_name: str) -> Dict[str, Any]:
        """Inspect model metadata, capabilities, and native context window via /api/show."""
        info: Dict[str, Any] = {
            "name": model_name,
            "context_length": 8192,
            "capabilities": ["completion"],
            "supports_vision": False,
            "family": "",
            "parameter_size": "",
            "quantization": "",
            "system_prompt": "",
        }
        try:
            payload = json.dumps({"model": model_name}).encode("utf-8")
            req = urllib.request.Request(
                f"{self.api_url}/api/show",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                details = data.get("details") or {}
                model_info = data.get("model_info") or {}
                caps = data.get("capabilities") or ["completion"]

                ctx = None
                for k, v in model_info.items():
                    if k.endswith(".context_length") and isinstance(v, (int, float)):
                        ctx = int(v)
                        break

                info["context_length"] = ctx or 8192
                info["capabilities"] = list(caps)
                info["supports_vision"] = "vision" in caps or any("vision" in k for k in model_info)
                info["family"] = details.get("family", "")
                info["parameter_size"] = details.get("parameter_size", "")
                info["quantization"] = details.get("quantization_level", "")
                info["system_prompt"] = (data.get("system") or "").strip()
        except Exception:
            info["system_prompt"] = self.get_model_system_prompt(model_name)
        return info

    def pull_from_huggingface(self, hf_repo: str, alias: Optional[str] = None) -> Tuple[bool, str]:
        """Pull a GGUF repo from Hugging Face into Ollama via hf.co/<repo>."""
        clean_repo = hf_repo.strip()
        if clean_repo.startswith("https://huggingface.co/"):
            clean_repo = clean_repo.replace("https://huggingface.co/", "")
        if not clean_repo.startswith("hf.co/"):
            clean_repo = f"hf.co/{clean_repo}"

        try:
            res = subprocess.run(
                ["ollama", "pull", clean_repo],
                encoding="utf-8",
                errors="replace",
            )
            if res.returncode != 0:
                return False, f"Ollama pull failed (exit {res.returncode}). Ensure the repo contains GGUF files."

            if alias and alias.strip():
                alias_name = alias.strip()
                cp_res = subprocess.run(
                    ["ollama", "cp", clean_repo, alias_name],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if cp_res.returncode == 0:
                    return True, f"Pulled '{clean_repo}' and saved alias '{alias_name}'."
                return True, f"Pulled '{clean_repo}', but alias '{alias_name}' creation failed."

            return True, f"Successfully added '{clean_repo}' to Ollama."
        except FileNotFoundError:
            return False, "'ollama' executable was not found on PATH."
        except Exception as exc:
            return False, f"Error pulling model: {exc}"

    def pull_from_huggingface_streaming(
        self,
        hf_repo: str,
        alias: Optional[str] = None,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Tuple[bool, str]:
        """Pull an HF GGUF model via Ollama /api/pull with live progress."""
        clean_repo = hf_repo.strip()
        if clean_repo.startswith("https://huggingface.co/"):
            clean_repo = clean_repo.replace("https://huggingface.co/", "")
        if not clean_repo.startswith("hf.co/"):
            clean_repo = f"hf.co/{clean_repo}"

        payload = json.dumps({"model": clean_repo, "stream": True}).encode("utf-8")
        try:
            req = urllib.request.Request(
                f"{self.api_url}/api/pull",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3600) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    try:
                        evt = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if evt.get("error"):
                        return False, str(evt["error"])
                    if progress_cb:
                        progress_cb(evt)

            if alias and alias.strip():
                alias_name = alias.strip()
                cp_res = subprocess.run(
                    ["ollama", "cp", clean_repo, alias_name],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                if cp_res.returncode == 0:
                    return True, f"Pulled '{clean_repo}' and created alias '{alias_name}'."
            return True, f"Successfully pulled '{clean_repo}' into Ollama."
        except Exception as exc:
            return False, f"Pull failed: {exc}"

    def delete_model(self, model_name: str) -> Tuple[bool, str]:
        """Delete an Ollama model using 'ollama rm'."""
        try:
            res = subprocess.run(
                ["ollama", "rm", model_name],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if res.returncode == 0:
                return True, f"Deleted Ollama model '{model_name}'."
            return False, (res.stderr or res.stdout or f"ollama rm failed ({res.returncode})").strip()
        except Exception as exc:
            return False, f"Failed to delete '{model_name}': {exc}"

    def get_model_system_prompt(self, model_name: str) -> str:
        try:
            res = subprocess.run(
                ["ollama", "show", "--system", model_name],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            return res.stdout.strip() if res.returncode == 0 else ""
        except Exception:
            return ""

    def update_model_instructions(
        self, model_name: str, new_instructions: str, target_name: Optional[str] = None
    ) -> Tuple[bool, str]:
        final_model_name = target_name.strip() if (target_name and target_name.strip()) else model_name
        try:
            res = subprocess.run(
                ["ollama", "show", "--modelfile", model_name],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
            )
            if res.returncode != 0:
                return False, f"Could not read Modelfile for '{model_name}': {res.stderr.strip()}"

            lines = res.stdout.splitlines()
            filtered_lines: List[str] = []
            in_system_block = False
            for line in lines:
                stripped = line.strip()
                if stripped.startswith("SYSTEM "):
                    if '"""' in stripped and stripped.count('"""') == 1:
                        in_system_block = True
                    continue
                if in_system_block:
                    if '"""' in stripped:
                        in_system_block = False
                    continue
                if stripped.startswith("#"):
                    continue
                filtered_lines.append(line)

            safe_prompt = new_instructions.replace('"""', '\\"\\"\\"')
            filtered_lines.append(f'\nSYSTEM """\n{safe_prompt}\n"""')
            new_modelfile_content = "\n".join(filtered_lines)

            with tempfile.NamedTemporaryFile("w", suffix=".Modelfile", delete=False, encoding="utf-8") as tmp:
                tmp.write(new_modelfile_content)
                tmp_path = tmp.name

            try:
                create_res = subprocess.run(
                    ["ollama", "create", final_model_name, "-f", tmp_path],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                )
                if create_res.returncode == 0:
                    return True, f"Updated instructions (SYSTEM prompt) for '{final_model_name}'."
                return False, f"Failed to update model: {create_res.stderr.strip()}"
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
        except FileNotFoundError:
            return False, "'ollama' command was not found."
        except Exception as exc:
            return False, f"Failed to update instructions: {exc}"

    def run_ollama_chat(self, model_name: str) -> None:
        """Launch interactive terminal chat with Ollama."""
        os.system("cls" if os.name == "nt" else "clear")
        print(f"Launching Ollama: {model_name}")
        print("Type '/bye' or press Ctrl+D to return to Ollamaps.\n")
        try:
            subprocess.run(["ollama", "run", model_name])
        except FileNotFoundError:
            print("'ollama' command not found!")
            input("Press Enter to continue...")
        except KeyboardInterrupt:
            pass

    def chat_stream(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        num_ctx: Optional[int] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Generator[Dict[str, Any], None, None]:
        """Stream chat tokens from Ollama /api/chat honoring model context length limits."""
        details = self.get_model_details(model)
        model_max_ctx = int(details.get("context_length") or 8192)
        desired_ctx = int(num_ctx or (self.settings.get("chat", "context_length", 16384) if self.settings else 16384))
        effective_ctx = max(1024, min(desired_ctx, model_max_ctx))

        body = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": effective_ctx},
        }
        req = urllib.request.Request(
            f"{self.api_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        think_filter = _ThinkTagFilter()
        with urllib.request.urlopen(req, timeout=300) as resp:
            for raw_line in resp:
                if cancel_check and cancel_check():
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))
                msg = chunk.get("message") or {}
                clean_tok = think_filter.feed(msg.get("content", ""))
                is_done = bool(chunk.get("done", False))
                if is_done:
                    clean_tok += think_filter.flush()
                yield {
                    "token": clean_tok,
                    "done": is_done,
                    "effective_ctx": effective_ctx,
                    "model_max_ctx": model_max_ctx,
                }
