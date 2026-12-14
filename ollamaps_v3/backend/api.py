"""Validated PyWebView JavaScript API bridge, background jobs, and local media server."""

from __future__ import annotations

import mimetypes
import os
import shutil
import threading
import urllib.parse
import uuid
import webbrowser
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ollamaps_v3.backend.agent_runner import AgentRunner, should_auto_use_agent
from ollamaps_v3.backend.app_manager import AppManager
from ollamaps_v3.backend.hardware_monitor import HardwareMonitor
from ollamaps_v3.backend.hf_manager import HuggingFaceManager
from ollamaps_v3.backend.image_engine import ImageEngine
from ollamaps_v3.backend.model3d_engine import Model3DEngine
from ollamaps_v3.backend.model_manager import ModelManager
from ollamaps_v3.backend.ollama_manager import OllamaManager
from ollamaps_v3.backend.prompt_enhancement import PromptEnhancer, detect_generation_intent
from ollamaps_v3.backend.reference_manager import ReferenceManager
from ollamaps_v3.backend.settings_manager import SettingsManager
from ollamaps_v3.backend.storage_manager import StorageManager
from ollamaps_v3.backend.video_engine import VideoEngine
from ollamaps_v3.backend.web_search import WebSearchProvider


def _require_str(val: Any, name: str, allow_empty: bool = False, max_len: int = 16000) -> str:
    if val is None:
        if allow_empty:
            return ""
        raise ValueError(f"'{name}' is required.")
    if not isinstance(val, str):
        raise ValueError(f"'{name}' must be a string.")
    if not allow_empty and not val.strip():
        raise ValueError(f"'{name}' cannot be empty.")
    if len(val) > max_len:
        raise ValueError(f"'{name}' exceeds max length ({max_len}).")
    return val


def _require_dict(val: Any, name: str) -> Dict[str, Any]:
    if not isinstance(val, dict):
        raise ValueError(f"'{name}' must be a JSON object.")
    return val


class JobManager:
    """Thread-safe background job tracker for streaming and long-running tasks."""

    def __init__(self):
        self._lock = threading.RLock()
        self._jobs: Dict[str, Dict[str, Any]] = {}

    def start_job(self, kind: str, target: Callable[[str, Callable[[Dict[str, Any]], None], Callable[[], bool]], Dict[str, Any]]) -> str:
        job_id = str(uuid.uuid4())
        cancel_ev = threading.Event()
        with self._lock:
            self._jobs[job_id] = {
                "id": job_id,
                "kind": kind,
                "status": "running",
                "progress": 0,
                "message": "Starting...",
                "tokens": "",
                "logs": [],
                "result": None,
                "error": "",
                "cancel_event": cancel_ev,
            }

        def update_cb(patch: Dict[str, Any]) -> None:
            with self._lock:
                job = self._jobs.get(job_id)
                if not job:
                    return
                if "append_token" in patch:
                    job["tokens"] += str(patch.pop("append_token"))
                if "append_log" in patch:
                    job["logs"].append(str(patch.pop("append_log")))
                    job["logs"] = job["logs"][-200:]
                job.update(patch)

        def runner() -> None:
            try:
                res = target(job_id, update_cb, cancel_ev.is_set)
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        job["result"] = res
                        if cancel_ev.is_set() or (isinstance(res, dict) and res.get("cancelled")):
                            job["status"] = "cancelled"
                        elif isinstance(res, dict) and res.get("ok") is False:
                            job["status"] = "failed"
                            job["error"] = str(res.get("error") or "Operation failed.")
                        else:
                            job["status"] = "completed"
                            job["progress"] = 100
            except Exception as exc:
                with self._lock:
                    job = self._jobs.get(job_id)
                    if job:
                        job["status"] = "failed"
                        job["error"] = str(exc)

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        return job_id

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return {k: v for k, v in job.items() if k != "cancel_event"}

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job and isinstance(job.get("cancel_event"), threading.Event):
                job["cancel_event"].set()
                return True
        return False


class LocalAppServer:
    """Serves frontend static assets and validated generated image/video files over 127.0.0.1."""

    def __init__(self, frontend_dir: Path, settings_manager: SettingsManager):
        self.frontend_dir = frontend_dir.resolve()
        self.settings = settings_manager
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.port: int = 0

    def start(self) -> str:
        frontend_dir = self.frontend_dir
        settings = self.settings

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):  # noqa: A002
                return

            def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _serve_file_with_range(self, file_path: Path) -> None:
                size = file_path.stat().st_size
                ctype, _ = mimetypes.guess_type(str(file_path))
                ext = file_path.suffix.lower()
                if ext == ".glb":
                    ctype = "model/gltf-binary"
                elif ext == ".gltf":
                    ctype = "model/gltf+json"
                elif ext == ".obj":
                    ctype = "text/plain; charset=utf-8"
                ctype = ctype or "application/octet-stream"
                range_hdr = self.headers.get("Range")
                if range_hdr and range_hdr.startswith("bytes="):
                    spec = range_hdr[6:].split(",", 1)[0]
                    start_s, end_s = spec.split("-", 1)
                    start = int(start_s) if start_s else 0
                    end = int(end_s) if end_s else size - 1
                    end = min(end, size - 1)
                    if start > end or start < 0:
                        self.send_error(416)
                        return
                    length = end - start + 1
                    with open(file_path, "rb") as f:
                        f.seek(start)
                        data = f.read(length)
                    self.send_response(206)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                    self.send_header("Content-Length", str(length))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    data = file_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                req_path = urllib.parse.unquote(parsed.path)

                if (
                    req_path.startswith("/media/images/")
                    or req_path.startswith("/media/videos/")
                    or req_path.startswith("/media/models3d/")
                ):
                    if req_path.startswith("/media/videos/"):
                        rel_name = req_path[len("/media/videos/"):]
                        storage_key = "video_output_dir"
                    elif req_path.startswith("/media/models3d/"):
                        rel_name = req_path[len("/media/models3d/"):]
                        storage_key = "model3d_output_dir"
                    else:
                        rel_name = req_path[len("/media/images/"):]
                        storage_key = "image_output_dir"
                    base_dir = Path(settings.get("storage", storage_key)).resolve()
                    target = (base_dir / Path(rel_name).name).resolve()
                    if target.parent != base_dir or not target.exists() or not target.is_file():
                        self._send_bytes(404, b"Not found", "text/plain")
                        return
                    self._serve_file_with_range(target)
                    return

                rel = "index.html" if req_path in ("/", "") else req_path.lstrip("/")
                target = (frontend_dir / rel).resolve()
                if frontend_dir not in target.parents and target != frontend_dir:
                    self._send_bytes(403, b"Forbidden", "text/plain")
                    return
                if not target.exists() or not target.is_file():
                    self._send_bytes(404, b"Not found", "text/plain")
                    return
                ctype, _ = mimetypes.guess_type(str(target))
                if target.suffix == ".js":
                    ctype = "application/javascript; charset=utf-8"
                elif target.suffix == ".css":
                    ctype = "text/css; charset=utf-8"
                elif target.suffix == ".html":
                    ctype = "text/html; charset=utf-8"
                self._send_bytes(200, target.read_bytes(), ctype or "application/octet-stream")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


class OllamapsAPI:
    """Validated PyWebView Python <-> JS API bridge."""

    def __init__(self, frontend_dir: Optional[Path] = None):
        self.settings = SettingsManager()
        self.storage = StorageManager(self.settings)
        self.storage.ensure_output_dirs()
        self.hardware = HardwareMonitor(self.settings)
        self.ollama = OllamaManager(self.settings)
        self.hf = HuggingFaceManager(self.settings, self.storage, self.hardware)
        self.models = ModelManager(self.settings, self.ollama, self.hf, self.hardware)
        self.refs = ReferenceManager()
        self.enhancer = PromptEnhancer(self.ollama)
        self.image_engine = ImageEngine(self.settings, self.models, self.refs, self.hardware)
        self.video_engine = VideoEngine(self.settings, self.models, self.refs, self.hardware)
        self.model3d_engine = Model3DEngine(self.settings, self.models, self.refs, self.hardware)
        self.image_engine.attach_video_engine(self.video_engine)
        self.image_engine.attach_model3d_engine(self.model3d_engine)
        self.video_engine.attach_image_engine(self.image_engine)
        self.model3d_engine.attach_image_engine(self.image_engine)
        self.model3d_engine.attach_video_engine(self.video_engine)
        self.web_search = WebSearchProvider()
        self.apps = AppManager()
        self.agent = AgentRunner(self.settings, self.ollama, self.web_search, self.hardware)
        self.jobs = JobManager()
        self._window = None
        self._server: Optional[LocalAppServer] = None
        self.base_url: str = ""
        if frontend_dir is not None:
            self._server = LocalAppServer(frontend_dir, self.settings)

    def bind_window(self, window) -> None:
        self._window = window

    def start_server(self) -> str:
        if self._server and not self.base_url:
            self.base_url = self._server.start()
        return self.base_url

    def shutdown(self) -> None:
        self.image_engine.unload()
        self.video_engine.unload()
        self.model3d_engine.unload()
        if self._server:
            self._server.stop()

    def _media_url(self, kind: str, file_path: str) -> str:
        name = Path(file_path).name
        if self.base_url:
            return f"{self.base_url}/media/{kind}/{urllib.parse.quote(name)}"
        return Path(file_path).as_uri()

    # --- Jobs ---
    def get_job(self, job_id: str) -> Dict[str, Any]:
        jid = _require_str(job_id, "job_id")
        job = self.jobs.get_job(jid)
        return {"ok": True, "job": job} if job else {"ok": False, "error": "Job not found."}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        jid = _require_str(job_id, "job_id")
        return {"ok": self.jobs.cancel_job(jid)}

    # --- System & Hardware ---
    def get_system_overview(self, include_storage: bool = False) -> Dict[str, Any]:
        return {
            "ok": True,
            "ollama_online": self.ollama.check_server_status(),
            "ollama_url": self.ollama.api_url,
            "hardware": self.hardware.get_snapshot(include_storage=bool(include_storage)),
            "settings": self.settings.get_all(),
        }

    def get_hardware_snapshot(self, force_storage: bool = False) -> Dict[str, Any]:
        snap = self.hardware.get_snapshot(include_storage=False)
        snap["storage"] = self.hardware.get_storage_breakdown(force_refresh=bool(force_storage))
        return {"ok": True, "hardware": snap}

    # --- Settings ---
    def get_settings(self) -> Dict[str, Any]:
        return {"ok": True, "settings": self.settings.get_all()}

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        valid_patch = _require_dict(patch, "patch")
        try:
            updated = self.settings.update(valid_patch)
            return {"ok": True, "settings": updated}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def reset_settings(self) -> Dict[str, Any]:
        return {"ok": True, "settings": self.settings.reset_to_defaults()}

    def validate_model_location(self, path_str: str) -> Dict[str, Any]:
        clean = _require_str(path_str, "path_str")
        return self.storage.validate_model_location(clean)

    def browse_directory(self, initial_dir: str = "") -> Dict[str, Any]:
        if not self._window:
            return {"ok": False, "error": "Desktop window is not attached."}
        try:
            import webview

            res = self._window.create_file_dialog((getattr(getattr(webview, "FileDialog", None), "FOLDER", None) or webview.FOLDER_DIALOG), directory=initial_dir or str(Path.home()))
            if res and len(res) > 0:
                return {"ok": True, "path": str(res[0])}
            return {"ok": False, "cancelled": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def browse_file(self, kind: str = "any") -> Dict[str, Any]:
        if not self._window:
            return {"ok": False, "error": "Desktop window is not attached."}
        try:
            import webview

            filters = {
                "image": ("Image Files (*.png;*.jpg;*.jpeg;*.webp)",),
                "video": ("Video Files (*.mp4;*.mov;*.avi;*.mkv;*.webm)",),
                "model3d": ("3D Models (*.glb;*.gltf;*.obj;*.ply)",),
                "text": ("Text & Code (*.txt;*.md;*.json;*.py;*.csv;*.log)",),
            }.get(kind, ("All Files (*.*)",))
            res = self._window.create_file_dialog((getattr(getattr(webview, "FileDialog", None), "OPEN", None) or webview.OPEN_DIALOG), allow_multiple=False, file_types=filters)
            if res and len(res) > 0:
                return {"ok": True, "path": str(res[0]), "name": Path(res[0]).name}
            return {"ok": False, "cancelled": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def save_output_copy(self, source_path: str, kind: str = "image") -> Dict[str, Any]:
        src = Path(_require_str(source_path, "source_path"))
        if not src.exists():
            return {"ok": False, "error": "Generated output file was not found."}
        if not self._window:
            return {"ok": False, "error": "Desktop window is not attached."}
        try:
            import webview

            res = self._window.create_file_dialog(
                (getattr(getattr(webview, "FileDialog", None), "SAVE", None) or webview.SAVE_DIALOG),
                directory=str(Path.home() / "Downloads"),
                save_filename=src.name,
            )
            if res:
                dest = Path(res[0] if isinstance(res, (list, tuple)) else res)
                shutil.copy2(src, dest)
                return {"ok": True, "path": str(dest)}
            return {"ok": False, "cancelled": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def apply_network_config(self) -> Dict[str, Any]:
        """Return instructions / environment status for exposing Ollama to the network."""
        net = self.settings.get("network")
        expose = bool(net.get("expose_to_network", False))
        host = "0.0.0.0" if expose else "127.0.0.1"
        port = int(net.get("port", 11434))
        bind_val = f"{host}:{port}"
        os.environ["OLLAMA_HOST"] = bind_val
        if net.get("allowed_origins"):
            os.environ["OLLAMA_ORIGINS"] = str(net["allowed_origins"])
        return {
            "ok": True,
            "expose_to_network": expose,
            "ollama_host_env": bind_val,
            "message": (
                f"Applied OLLAMA_HOST={bind_val} for Ollamaps sessions. "
                "Restart the Ollama background daemon if you need external LAN clients to connect immediately."
            ),
        }

    # --- Apps ---
    def list_apps(self) -> Dict[str, Any]:
        return {"ok": True, "apps": self.apps.list_apps()}

    def launch_app(self, app_id: str) -> Dict[str, Any]:
        aid = _require_str(app_id, "app_id")
        return self.apps.launch_app(aid)

    def install_app(self, app_id: str) -> Dict[str, Any]:
        aid = _require_str(app_id, "app_id")
        job_id = self.jobs.start_job(
            "app_install",
            lambda _jid, cb, _cancel: self.apps.install_app(aid, log_cb=lambda line: cb({"append_log": line, "message": line})),
        )
        return {"ok": True, "job_id": job_id}

    def install_custom_npm(self, package_name: str) -> Dict[str, Any]:
        pkg = _require_str(package_name, "package_name", max_len=200)
        return self.apps.install_custom_npm(pkg)

    # --- Models & Ollama ---
    def list_models(self, category: str = "all", query: str = "") -> Dict[str, Any]:
        cat = _require_str(category, "category", allow_empty=True) or "all"
        q = _require_str(query, "query", allow_empty=True)
        return {"ok": True, "models": self.models.list_all_models(category=cat, query=q)}

    def get_ollama_model_details(self, model_name: str) -> Dict[str, Any]:
        name = _require_str(model_name, "model_name")
        return {"ok": True, "details": self.ollama.get_model_details(name)}

    def make_model_useless(self, model_name: str) -> Dict[str, Any]:
        ok, msg = self.ollama.make_useless(_require_str(model_name, "model_name"))
        return {"ok": ok, "message": msg}

    def make_model_useful(self, model_name: str) -> Dict[str, Any]:
        ok, msg = self.ollama.make_useful(_require_str(model_name, "model_name"))
        return {"ok": ok, "message": msg}

    def update_model_instructions(self, model_name: str, instructions: str, target_name: str = "") -> Dict[str, Any]:
        m = _require_str(model_name, "model_name")
        inst = _require_str(instructions, "instructions", allow_empty=True)
        tgt = _require_str(target_name, "target_name", allow_empty=True)
        ok, msg = self.ollama.update_model_instructions(m, inst, tgt or None)
        return {"ok": ok, "message": msg}

    def delete_model(self, backend: str, model_id: str, local_path: str = "") -> Dict[str, Any]:
        b = _require_str(backend, "backend")
        mid = _require_str(model_id, "model_id")
        if b == "ollama":
            ok, msg = self.ollama.delete_model(mid)
            return {"ok": ok, "message": msg}
        if b == "diffusers":
            lp = _require_str(local_path, "local_path")
            return self.hf.delete_local_model(mid, lp)
        return {"ok": False, "error": f"Unsupported model backend: {b}"}

    def open_model_directory(self, path_str: str) -> Dict[str, Any]:
        return self.models.open_model_directory(_require_str(path_str, "path_str"))

    def pull_hf_gguf(self, repo_id: str, alias: str = "") -> Dict[str, Any]:
        repo = _require_str(repo_id, "repo_id")
        al = _require_str(alias, "alias", allow_empty=True)
        job_id = self.jobs.start_job(
            "hf_gguf_pull",
            lambda _jid, cb, _cancel: (
                lambda res: {"ok": res[0], "message": res[1], "error": "" if res[0] else res[1]}
            )(
                self.ollama.pull_from_huggingface_streaming(
                    repo,
                    alias=al or None,
                    progress_cb=lambda evt: cb(
                        {
                            "message": evt.get("status", "Downloading..."),
                            "progress": round(
                                (evt.get("completed", 0) / evt["total"]) * 100, 1
                            )
                            if evt.get("total")
                            else 0,
                        }
                    ),
                )
            ),
        )
        return {"ok": True, "job_id": job_id}

    # --- Hugging Face Hub ---
    def hf_search(self, query: str = "", task: str = "all", limit: int = 12) -> Dict[str, Any]:
        q = _require_str(query, "query", allow_empty=True, max_len=200)
        t = _require_str(task, "task", allow_empty=True) or "all"
        return self.hf.search_models(query=q, task=t, limit=int(limit))

    def hf_inspect_model(self, repo_id: str) -> Dict[str, Any]:
        return self.hf.fetch_model_metadata(_require_str(repo_id, "repo_id"))

    def hf_download_model(self, repo_id: str, confirmed: bool = False) -> Dict[str, Any]:
        repo = _require_str(repo_id, "repo_id")
        if not confirmed:
            # Synchronous pre-check so confirmation dialog appears immediately
            meta = self.hf.fetch_model_metadata(repo)
            if not meta.get("ok"):
                return meta
            space = meta["storage_check"]
            if not space["sufficient"]:
                return {"ok": False, "error": space["warning"], "storage_check": space}
            if space["requires_confirmation"]:
                return {
                    "ok": False,
                    "needs_confirmation": True,
                    "message": space["warning"],
                    "storage_check": space,
                    "metadata": meta,
                }

        job_id = self.jobs.start_job(
            "hf_download",
            lambda _jid, cb, _cancel: self.hf.start_download(
                repo,
                confirmed=True,
                progress_cb=lambda st: cb(
                    {
                        "repo_id": st.get("repo_id", repo),
                        "progress": st.get("progress_pct", 0),
                        "message": f"Downloading {st.get('current_file', '')} ({st.get('progress_pct', 0)}%)",
                        "current_file": st.get("current_file", ""),
                        "downloaded_bytes": st.get("downloaded_bytes", 0),
                        "total_bytes": st.get("total_bytes", 0),
                        "speed_bps": st.get("speed_bps", 0),
                    }
                ),
            ),
        )
        return {"ok": True, "job_id": job_id}

    def hf_cancel_download(self, repo_id: str) -> Dict[str, Any]:
        return {"ok": self.hf.cancel_download(_require_str(repo_id, "repo_id"))}

    def hf_import_local_model(self, folder_path: str, repo_id: str = "") -> Dict[str, Any]:
        fp = _require_str(folder_path, "folder_path")
        rid = _require_str(repo_id, "repo_id", allow_empty=True)
        return self.hf.import_local_model(fp, repo_id=rid)

    def hf_set_token(self, token: str = "") -> Dict[str, Any]:
        tok = _require_str(token, "token", allow_empty=True, max_len=500)
        return self.hf.set_hf_token(tok)

    def open_external_url(self, url: str) -> Dict[str, Any]:
        u = _require_str(url, "url", max_len=2000).strip()
        if not (u.startswith("https://") or u.startswith("http://")):
            return {"ok": False, "error": "Only http/https URLs are supported."}
        webbrowser.open(u)
        return {"ok": True}

    def get_agent_status(self) -> Dict[str, Any]:
        return self.agent.get_status()

    def install_google_adk(self) -> Dict[str, Any]:
        job_id = self.jobs.start_job(
            "install_adk",
            lambda _jid, cb, _cancel: self.agent.install_google_adk(progress_cb=cb),
        )
        return {"ok": True, "job_id": job_id}

    # --- Chat & Prompt Enhancement ---
    def list_conversations(self) -> Dict[str, Any]:
        return {"ok": True, "conversations": self.ollama.conversations.list_conversations()}

    def create_conversation(self, title: str = "New Chat", model: str = "") -> Dict[str, Any]:
        t = _require_str(title, "title", allow_empty=True, max_len=200)
        m = _require_str(model, "model", allow_empty=True, max_len=200)
        return {"ok": True, "conversation": self.ollama.conversations.create_conversation(t or "New Chat", m)}

    def delete_conversation(self, conv_id: str) -> Dict[str, Any]:
        return {"ok": self.ollama.conversations.delete_conversation(_require_str(conv_id, "conv_id"))}

    def detect_intent(self, prompt: str) -> Dict[str, Any]:
        return {"ok": True, "intent": detect_generation_intent(_require_str(prompt, "prompt", allow_empty=True))}

    def enhance_prompt(
        self,
        raw_prompt: str,
        model_name: str,
        target: str = "image",
        text_references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        raw = _require_str(raw_prompt, "raw_prompt")
        m = _require_str(model_name, "model_name", allow_empty=True)
        tgt = _require_str(target, "target")
        refs = [str(x) for x in (text_references or [])][:5]
        return self.enhancer.enhance(raw, m, target=tgt, text_references=refs)

    def send_chat_message(
        self,
        conv_id: str,
        model: str,
        prompt: str,
        image_attachments: Optional[List[Dict[str, Any]]] = None,
        file_attachments: Optional[List[Dict[str, Any]]] = None,
        use_web_search: bool = False,
        mode: str = "chat",
    ) -> Dict[str, Any]:
        cid = _require_str(conv_id, "conv_id")
        m = _require_str(model, "model")
        text = _require_str(prompt, "prompt")

        conv = self.ollama.conversations.get_conversation(cid)
        if not conv:
            return {"ok": False, "error": "Conversation not found."}

        images_b64: List[str] = []
        stored_attachments: List[Dict[str, Any]] = []
        for att in (image_attachments or [])[:4]:
            b64 = self.refs.image_to_base64(att.get("path"), att.get("data_url"))
            if b64:
                images_b64.append(b64)
                stored_attachments.append({"kind": "image", "name": att.get("name", "image")})

        file_context_parts: List[str] = []
        for fatt in (file_attachments or [])[:4]:
            if fatt.get("content"):
                file_context_parts.append(f"[Attached file: {fatt.get('name', 'file')}]\n{str(fatt['content'])[:8000]}")
                stored_attachments.append({"kind": "file", "name": fatt.get("name", "file")})
            elif fatt.get("path"):
                r = self.refs.read_text_reference(file_path=fatt["path"])
                if r.get("ok"):
                    file_context_parts.append(f"[Attached file: {r.get('name', 'file')}]\n{r['content'][:8000]}")
                    stored_attachments.append({"kind": "file", "name": r.get("name", "file")})

        search_results: List[Dict[str, str]] = []
        cloud_enabled = bool(self.settings.get("cloud", "web_search_enabled", False))
        if use_web_search and cloud_enabled:
            sr = self.web_search.search(text, max_results=int(self.settings.get("cloud", "max_results", 5)))
            if sr.get("ok"):
                search_results = sr["results"]

        self.ollama.conversations.append_message(
            cid,
            "user",
            text,
            model=m,
            attachments=stored_attachments or None,
        )

        # Build API message list from conversation history
        updated_conv = self.ollama.conversations.get_conversation(cid) or conv
        api_messages: List[Dict[str, Any]] = []
        for idx, msg in enumerate(updated_conv.get("messages", [])):
            entry: Dict[str, Any] = {"role": msg["role"], "content": msg["content"]}
            if idx == len(updated_conv["messages"]) - 1 and msg["role"] == "user":
                extra = ""
                if file_context_parts:
                    extra += "\n\n" + "\n\n".join(file_context_parts)
                if search_results:
                    sr_txt = "\n".join(f"- {r['title']} ({r['url']}): {r['snippet']}" for r in search_results)
                    extra += f"\n\n[Web search results for context]\n{sr_txt}"
                if extra:
                    entry["content"] = entry["content"] + extra
                if images_b64:
                    entry["images"] = images_b64
            api_messages.append(entry)

        ctx_len = int(self.settings.get("chat", "context_length", 16384))

        req_mode = (mode or "chat").strip().lower()
        use_agent = req_mode == "agent" or (req_mode == "auto" and should_auto_use_agent(text))

        def _run_chat(_jid: str, cb: Callable[[Dict[str, Any]], None], cancel_check: Callable[[], bool]) -> Dict[str, Any]:
            full_reply = []
            eff_ctx = ctx_len
            max_ctx = ctx_len
            engine_used = "ollama"
            if use_agent:
                cb({"message": "Running Agent..."})
                agent_res = self.agent.run(
                    m,
                    text,
                    api_messages[:-1],
                    num_ctx=ctx_len,
                    progress_cb=cb,
                    cancel_check=cancel_check,
                )
                joined = agent_res.get("content", "")
                engine_used = agent_res.get("engine", "agent")
            else:
                for chunk in self.ollama.chat_stream(m, api_messages, num_ctx=ctx_len, cancel_check=cancel_check):
                    tok = chunk.get("token", "")
                    eff_ctx = chunk.get("effective_ctx", eff_ctx)
                    max_ctx = chunk.get("model_max_ctx", max_ctx)
                    if tok:
                        full_reply.append(tok)
                        cb({"append_token": tok, "message": "Streaming response..."})
                joined = "".join(full_reply)
            meta = {"effective_ctx": eff_ctx, "model_max_ctx": max_ctx, "web_results": search_results, "mode": "agent" if use_agent else "chat", "engine": engine_used}
            self.ollama.conversations.append_message(cid, "assistant", joined, model=m, metadata=meta)
            return {
                "ok": True,
                "content": joined,
                "conversation": self.ollama.conversations.get_conversation(cid),
                "metadata": meta,
            }

        job_id = self.jobs.start_job("chat", _run_chat)
        return {"ok": True, "job_id": job_id, "web_results": search_results}

    # --- Image Generation ---
    def get_image_capabilities(self, model_id: str) -> Dict[str, Any]:
        return {"ok": True, "capabilities": self.image_engine.get_capabilities(_require_str(model_id, "model_id"))}

    def get_image_history(self) -> Dict[str, Any]:
        items = self.image_engine.get_history()
        for it in items:
            if it.get("path"):
                it["media_url"] = self._media_url("images", it["path"])
        return {"ok": True, "history": items}

    def generate_image(self, params: Dict[str, Any]) -> Dict[str, Any]:
        p = _require_dict(params, "params")
        _require_str(p.get("prompt"), "prompt")

        def _run(_jid: str, cb: Callable[[Dict[str, Any]], None], cancel_check: Callable[[], bool]) -> Dict[str, Any]:
            res = self.image_engine.generate(
                prompt=p["prompt"],
                model_id=p.get("model_id"),
                mode=p.get("mode", "text-to-image"),
                negative_prompt=p.get("negative_prompt", ""),
                resolution=p.get("resolution", "512x512"),
                aspect_ratio=p.get("aspect_ratio", "1:1"),
                steps=p.get("steps"),
                guidance_scale=p.get("guidance_scale"),
                seed=p.get("seed"),
                num_images=int(p.get("num_images", 1)),
                precision=p.get("precision"),
                cpu_offload=p.get("cpu_offload"),
                vae_tiling=p.get("vae_tiling"),
                attention_slicing=p.get("attention_slicing"),
                gpu_memory_budget_gb=p.get("gpu_memory_budget_gb"),
                reference_image_path=p.get("reference_image_path"),
                reference_image_data_url=p.get("reference_image_data_url"),
                strength=float(p.get("strength", 0.75)),
                progress_cb=cb,
                cancel_check=cancel_check,
            )
            if res.get("ok") and isinstance(res.get("outputs"), list):
                for out in res["outputs"]:
                    out["media_url"] = self._media_url("images", out["path"])
            return res

        job_id = self.jobs.start_job("image_generation", _run)
        return {"ok": True, "job_id": job_id}

    # --- Video Generation ---
    def get_video_recommended_models(self) -> Dict[str, Any]:
        return {"ok": True, "models": self.video_engine.RECOMMENDED_MODELS}

    def get_video_capabilities(self, model_id: str) -> Dict[str, Any]:
        return {"ok": True, "capabilities": self.video_engine.get_capabilities(_require_str(model_id, "model_id"))}

    def get_video_history(self) -> Dict[str, Any]:
        items = self.video_engine.get_history()
        for it in items:
            if it.get("path"):
                it["media_url"] = self._media_url("videos", it["path"])
        return {"ok": True, "history": items}

    def generate_video(self, params: Dict[str, Any]) -> Dict[str, Any]:
        p = _require_dict(params, "params")
        _require_str(p.get("prompt"), "prompt")

        def _run(_jid: str, cb: Callable[[Dict[str, Any]], None], cancel_check: Callable[[], bool]) -> Dict[str, Any]:
            res = self.video_engine.generate(
                prompt=p["prompt"],
                model_id=p.get("model_id"),
                mode=p.get("mode", "text-to-video"),
                negative_prompt=p.get("negative_prompt", ""),
                resolution=p.get("resolution", "480x272"),
                fps=int(p.get("fps", 16)),
                duration_sec=float(p.get("duration_sec", 1.5)),
                num_frames=p.get("num_frames"),
                steps=int(p.get("steps", 15)),
                guidance_scale=float(p.get("guidance_scale", 5.0)),
                seed=int(p.get("seed", -1)),
                precision=p.get("precision", "fp16"),
                cpu_offload=p.get("cpu_offload", "sequential"),
                vae_tiling=bool(p.get("vae_tiling", True)),
                reference_image_path=p.get("reference_image_path"),
                reference_image_data_url=p.get("reference_image_data_url"),
                reference_video_path=p.get("reference_video_path"),
                strength=float(p.get("strength", 0.7)),
                progress_cb=cb,
                cancel_check=cancel_check,
            )
            if res.get("ok") and res.get("output"):
                res["output"]["media_url"] = self._media_url("videos", res["output"]["path"])
            return res

        job_id = self.jobs.start_job("video_generation", _run)
        return {"ok": True, "job_id": job_id}

    # --- 3D Model Generation ---
    def get_3d_recommended_models(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "models": self.model3d_engine.RECOMMENDED_3D_MODELS,
            "image_models": self.model3d_engine.RECOMMENDED_IMAGE_MODELS,
        }

    def get_3d_capabilities(self, model_id: str) -> Dict[str, Any]:
        return {"ok": True, "capabilities": self.model3d_engine.get_capabilities(_require_str(model_id, "model_id"))}

    def get_3d_history(self) -> Dict[str, Any]:
        items = self.model3d_engine.get_history()
        for it in items:
            if it.get("path"):
                it["media_url"] = self._media_url("models3d", it["path"])
            if it.get("intermediate_image_path"):
                it["intermediate_image_url"] = self._media_url("images", it["intermediate_image_path"])
        return {"ok": True, "history": items}

    def generate_3d_model(self, params: Dict[str, Any]) -> Dict[str, Any]:
        p = _require_dict(params, "params")
        mode = str(p.get("mode", "text-to-3d")).lower()
        if mode == "text-to-3d":
            _require_str(p.get("prompt"), "prompt")

        def _run(_jid: str, cb: Callable[[Dict[str, Any]], None], cancel_check: Callable[[], bool]) -> Dict[str, Any]:
            def _wrapped_cb(patch: Dict[str, Any]) -> None:
                if isinstance(patch.get("intermediate_image"), dict) and patch["intermediate_image"].get("path"):
                    patch["intermediate_image"]["media_url"] = self._media_url(
                        "images", patch["intermediate_image"]["path"]
                    )
                cb(patch)

            res = self.model3d_engine.generate(
                prompt=p.get("prompt", ""),
                model_id=p.get("model_id"),
                image_model_id=p.get("image_model_id"),
                mode=mode,
                negative_prompt=p.get("negative_prompt", ""),
                output_format=p.get("output_format", "glb"),
                resolution=p.get("resolution", "512x512"),
                mc_resolution=int(p.get("mc_resolution", 256)),
                steps=int(p.get("steps", 30)),
                guidance_scale=float(p.get("guidance_scale", 7.5)),
                seed=int(p.get("seed", -1)),
                precision=p.get("precision", "fp16"),
                cpu_offload=p.get("cpu_offload", "sequential"),
                remove_background=bool(p.get("remove_background", True)),
                reference_image_path=p.get("reference_image_path"),
                reference_image_data_url=p.get("reference_image_data_url"),
                reference_images=p.get("reference_images"),
                reference_text=p.get("reference_text", ""),
                reference_strength=float(p.get("reference_strength", 0.75)),
                progress_cb=_wrapped_cb,
                cancel_check=cancel_check,
            )
            if res.get("ok") and res.get("output"):
                res["output"]["media_url"] = self._media_url("models3d", res["output"]["path"])
            if res.get("intermediate_image") and res["intermediate_image"].get("path"):
                res["intermediate_image"]["media_url"] = self._media_url(
                    "images", res["intermediate_image"]["path"]
                )
            return res

        job_id = self.jobs.start_job("model3d_generation", _run)
        return {"ok": True, "job_id": job_id}
