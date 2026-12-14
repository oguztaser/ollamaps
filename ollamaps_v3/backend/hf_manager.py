"""Hugging Face Model Hub search, metadata, CLI-backed downloads, local import, and registry."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ollamaps_v3.backend.model_capabilities import inspect_diffusers_capabilities


def _dir_bytes_fast(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fpath = os.path.join(root, fname)
            try:
                if not os.path.islink(fpath):
                    total += os.path.getsize(fpath)
            except OSError:
                pass
    return total


def _has_any_model_weights(path: Path) -> bool:
    if not path.exists() or not path.is_dir():
        return False
    markers = ("model_index.json", "config.json", "tokenizer.json", "params.json")
    for m in markers:
        if (path / m).exists():
            return True
    exts = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".onnx")
    for root, _dirs, files in os.walk(path):
        for fname in files:
            if fname.lower().endswith(exts):
                return True
    return False


def _is_auth_error_text(text: str) -> bool:
    low = (text or "").lower()
    indicators = (
        "401",
        "403",
        "gatedrepoerror",
        "gated repo",
        "cannot access gated repo",
        "access to model",
        "is restricted",
        "you must have access",
        "invalid user token",
        "unauthorized",
        "please log in",
        "hf_token",
    )
    return any(ind in low for ind in indicators)


class HuggingFaceManager:
    """Discovers, validates, downloads (via hf CLI), imports local folders, and registers HF models."""

    HF_API_BASE = "https://huggingface.co/api/models"

    def __init__(self, settings_manager, storage_manager, hardware_monitor):
        self.settings = settings_manager
        self.storage = storage_manager
        self.hardware = hardware_monitor
        base_dir = Path(getattr(settings_manager, "base_dir", Path.home() / ".ollamaps"))
        self.registry_path = base_dir / "hf_models_registry.json"
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._active_downloads: Dict[str, Dict[str, Any]] = {}

    def _get_token(self) -> str:
        env_tok = os.environ.get("HF_TOKEN", "").strip()
        if env_tok:
            return env_tok
        try:
            cfg_tok = str(self.settings.get("cloud", "hf_token", "") or "").strip()
            if cfg_tok:
                os.environ["HF_TOKEN"] = cfg_tok
            return cfg_tok
        except Exception:
            return ""

    def set_hf_token(self, token: str) -> Dict[str, Any]:
        clean = (token or "").strip()
        os.environ["HF_TOKEN"] = clean
        try:
            self.settings.update({"cloud": {"hf_token": clean}})
        except Exception:
            pass
        return {"ok": True, "has_token": bool(clean)}

    def _headers(self) -> Dict[str, str]:
        h = {"User-Agent": "ollamaps/3.0"}
        token = self._get_token()
        if token:
            h["Authorization"] = f"Bearer {token}"
        return h

    def _load_registry(self) -> Dict[str, Any]:
        if not self.registry_path.exists():
            return {}
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save_registry(self, data: Dict[str, Any]) -> None:
        tmp = self.registry_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.registry_path)

    def _resolve_hf_cli_cmd(self, repo_id: str, target_root: Path) -> List[str]:
        py_dir = Path(sys.executable).resolve().parent
        for name in ("hf.exe", "hf", "huggingface-cli.exe", "huggingface-cli"):
            cand = py_dir / name
            if cand.is_file():
                return [str(cand), "download", repo_id, "--local-dir", str(target_root)]
        hf_bin = shutil.which("hf")
        if hf_bin:
            return [hf_bin, "download", repo_id, "--local-dir", str(target_root)]
        hc_bin = shutil.which("huggingface-cli")
        if hc_bin:
            return [hc_bin, "download", repo_id, "--local-dir", str(target_root)]
        dl_code = (
            "import os, sys; "
            "from huggingface_hub import snapshot_download; "
            "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2], token=os.environ.get('HF_TOKEN') or None)"
        )
        return [sys.executable, "-c", dl_code, repo_id, str(target_root)]

    def fetch_model_metadata(self, repo_id: str) -> Dict[str, Any]:
        """Fetch authoritative model metadata, file list, sizes, and hardware compatibility."""
        clean = repo_id.strip().strip("/")
        if clean.startswith("https://huggingface.co/"):
            clean = clean.replace("https://huggingface.co/", "").strip("/")
        url = f"{self.HF_API_BASE}/{urllib.parse.quote(clean, safe='/')}?blobs=true"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {"ok": False, "error": f"Model repository '{clean}' was not found on Hugging Face."}
            if exc.code in (401, 403):
                return {
                    "ok": False,
                    "needs_auth": True,
                    "repo_id": clean,
                    "auth_url": f"https://huggingface.co/{clean}",
                    "error": f"Repository '{clean}' requires Hugging Face access permission / authentication.",
                }
            return {"ok": False, "error": f"Hugging Face API error: HTTP {exc.code}"}
        except Exception as exc:
            return {"ok": False, "error": f"Connection error: {exc}"}

        siblings = data.get("siblings") or []
        total_bytes = sum(int(s.get("size") or (s.get("lfs") or {}).get("size") or 0) for s in siblings)
        card_data = data.get("cardData") or {}
        tags = data.get("tags") or []
        license_name = card_data.get("license") or next(
            (t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")),
            "unknown",
        )
        if isinstance(license_name, list):
            license_name = ", ".join(str(x) for x in license_name)

        gpu_info = self.hardware.get_gpu_info()
        ram_info = self.hardware.get_ram_info()
        caps = inspect_diffusers_capabilities(
            clean,
            hf_api_data=data,
            gpu_total_vram_mb=gpu_info.get("total_vram_mb", 0),
            ram_total_gb=ram_info.get("total_gb", 24.0),
        )

        target_dir = self.settings.get("storage", "hf_models_dir")
        space_check = self.storage.check_download_space(target_dir, total_bytes)

        return {
            "ok": True,
            "repo_id": clean,
            "description": (card_data.get("description") or data.get("description") or "").strip(),
            "author": data.get("author", clean.split("/")[0] if "/" in clean else ""),
            "pipeline_tag": data.get("pipeline_tag") or caps["task_type"],
            "architecture": caps["pipeline_class"],
            "tags": tags[:15],
            "downloads": data.get("downloads", 0),
            "likes": data.get("likes", 0),
            "license": str(license_name),
            "total_bytes": total_bytes,
            "total_gb": round(total_bytes / (1024 ** 3), 2),
            "file_count": len(siblings),
            "capabilities": caps,
            "storage_check": space_check,
        }

    def search_models(
        self,
        query: str = "",
        task: str = "all",
        limit: int = 12,
    ) -> Dict[str, Any]:
        """Search Hugging Face models by query and task filter."""
        params: Dict[str, Any] = {
            "sort": "downloads",
            "direction": "-1",
            "limit": str(max(1, min(30, int(limit)))),
            "full": "true",
        }
        if query.strip():
            params["search"] = query.strip()

        task_map = {
            "text-to-image": "text-to-image",
            "image-to-image": "image-to-image",
            "text-to-video": "text-to-video",
            "image-to-video": "image-to-video",
            "video-to-video": "video-to-video",
            "text-to-3d": "text-to-3d",
            "image-to-3d": "image-to-3d",
        }
        if task in task_map:
            params["pipeline_tag"] = task_map[task]
        elif task == "image":
            params["filter"] = "diffusers"
            params["pipeline_tag"] = "text-to-image"
        elif task == "video":
            params["filter"] = "diffusers"
            params["pipeline_tag"] = "text-to-video"
        elif task == "3d":
            params["pipeline_tag"] = "image-to-3d"
        elif task == "gguf":
            params["filter"] = "gguf"

        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{self.HF_API_BASE}?{qs}", headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                rows = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            return {"ok": False, "error": f"Hugging Face search failed: {exc}", "models": []}

        results = []
        for item in rows:
            repo_id = item.get("id") or item.get("modelId") or ""
            if not repo_id:
                continue
            tags = item.get("tags") or []
            p_tag = item.get("pipeline_tag") or ""
            license_name = next(
                (t.split(":", 1)[1] for t in tags if isinstance(t, str) and t.startswith("license:")),
                "see repo",
            )
            results.append(
                {
                    "repo_id": repo_id,
                    "pipeline_tag": p_tag or ("gguf" if "gguf" in tags else "unknown"),
                    "downloads": item.get("downloads", 0),
                    "likes": item.get("likes", 0),
                    "license": license_name,
                    "tags": [t for t in tags if not str(t).startswith("region:")][:8],
                    "is_diffusers": "diffusers" in tags,
                    "is_gguf": "gguf" in tags,
                }
            )
        return {"ok": True, "models": results}

    def start_download(
        self,
        repo_id: str,
        confirmed: bool = False,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Download a Hugging Face repository directly using the `hf` CLI with live speed & progress."""
        meta = self.fetch_model_metadata(repo_id)
        if not meta.get("ok"):
            return meta

        space = meta["storage_check"]
        if not space["sufficient"]:
            return {"ok": False, "error": space["warning"], "storage_check": space}
        if space["requires_confirmation"] and not confirmed:
            return {
                "ok": False,
                "needs_confirmation": True,
                "message": space["warning"],
                "storage_check": space,
                "metadata": meta,
            }

        clean = meta["repo_id"]
        with self._lock:
            if clean in self._active_downloads and self._active_downloads[clean].get("status") == "downloading":
                return {"ok": False, "error": f"'{clean}' is already downloading."}
            cancel_event = threading.Event()
            state = {
                "repo_id": clean,
                "status": "downloading",
                "downloaded_bytes": 0,
                "total_bytes": meta["total_bytes"],
                "speed_bps": 0.0,
                "current_file": "",
                "progress_pct": 0.0,
                "cancel_event": cancel_event,
                "error": "",
            }
            self._active_downloads[clean] = state

        target_root = Path(self.settings.get("storage", "hf_models_dir")) / clean.replace("/", "--")
        target_root.mkdir(parents=True, exist_ok=True)
        cmd = self._resolve_hf_cli_cmd(clean, target_root)

        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        tok = self._get_token()
        if tok:
            env["HF_TOKEN"] = tok

        output_lines: List[str] = []
        proc: Optional[subprocess.Popen] = None

        try:
            creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creation_flags,
            )

            def _read_output() -> None:
                if not proc or not proc.stdout:
                    return
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    output_lines.append(line)
                    if len(output_lines) > 120:
                        del output_lines[:40]
                    m = re.search(r"([A-Za-z0-9_./-]+\.(?:safetensors|bin|json|gguf|pt|pth|onnx|txt))", line)
                    if m:
                        state["current_file"] = m.group(1)

            reader_t = threading.Thread(target=_read_output, daemon=True)
            reader_t.start()

            total_bytes = int(meta["total_bytes"] or 0)
            prev_bytes = _dir_bytes_fast(target_root)
            prev_time = time.monotonic()
            ema_speed = 0.0

            while proc.poll() is None:
                if cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.wait(timeout=4)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    state["status"] = "cancelled"
                    return {"ok": False, "cancelled": True, "error": "Download cancelled by user."}

                now = time.monotonic()
                dt = max(0.05, now - prev_time)
                cur_bytes = _dir_bytes_fast(target_root)
                inst_speed = max(0.0, (cur_bytes - prev_bytes) / dt)
                ema_speed = inst_speed if ema_speed == 0.0 else (0.35 * inst_speed + 0.65 * ema_speed)
                prev_bytes = cur_bytes
                prev_time = now

                state["downloaded_bytes"] = cur_bytes
                state["speed_bps"] = round(ema_speed, 1)
                if total_bytes > 0:
                    state["progress_pct"] = min(99.9, round((cur_bytes / total_bytes) * 100, 1))

                if progress_cb:
                    progress_cb({k: v for k, v in state.items() if k != "cancel_event"})

                time.sleep(0.45)

            reader_t.join(timeout=2)
            rc = proc.returncode
            joined_out = "\n".join(output_lines[-25:])

            if cancel_event.is_set():
                state["status"] = "cancelled"
                return {"ok": False, "cancelled": True, "error": "Download cancelled by user."}

            if rc != 0:
                if _is_auth_error_text(joined_out):
                    state["status"] = "failed"
                    state["error"] = f"Hugging Face access permission required for '{clean}'."
                    return {
                        "ok": False,
                        "needs_auth": True,
                        "repo_id": clean,
                        "auth_url": f"https://huggingface.co/{clean}",
                        "error": state["error"],
                    }
                err_tail = output_lines[-1] if output_lines else f"hf download exited with code {rc}"
                state["status"] = "failed"
                state["error"] = err_tail
                return {"ok": False, "error": err_tail}

            final_bytes = _dir_bytes_fast(target_root) or total_bytes
            caps = inspect_diffusers_capabilities(
                clean,
                local_snapshot_path=target_root,
                gpu_total_vram_mb=self.hardware.get_gpu_info().get("total_vram_mb", 0),
                ram_total_gb=self.hardware.get_ram_info().get("total_gb", 24.0),
            )
            with self._lock:
                reg = self._load_registry()
                reg[clean] = {
                    "repo_id": clean,
                    "local_path": str(target_root),
                    "task_type": caps["task_type"],
                    "is_video": caps["is_video"],
                    "is_3d": caps.get("is_3d", False),
                    "pipeline_class": caps["pipeline_class"],
                    "size_bytes": final_bytes,
                    "source": "hf_cli",
                    "downloaded_at": datetime.now(timezone.utc).isoformat(),
                    "capabilities": caps,
                }
                self._save_registry(reg)
                state["status"] = "completed"
                state["downloaded_bytes"] = final_bytes
                state["total_bytes"] = final_bytes
                state["progress_pct"] = 100.0
                if progress_cb:
                    progress_cb({k: v for k, v in state.items() if k != "cancel_event"})

            return {"ok": True, "repo_id": clean, "local_path": str(target_root), "capabilities": caps}
        except FileNotFoundError:
            state["status"] = "failed"
            state["error"] = "'hf' CLI command not found. Install huggingface_hub (`pip install -U huggingface_hub`)."
            return {"ok": False, "error": state["error"]}
        except Exception as exc:
            state["status"] = "failed"
            state["error"] = str(exc)
            return {"ok": False, "error": str(exc)}

    def import_local_model(self, folder_path: str, repo_id: str = "") -> Dict[str, Any]:
        """Import an external local Hugging Face model folder into the Ollamaps registry."""
        raw_path = Path(folder_path).expanduser().resolve()
        if not raw_path.exists() or not raw_path.is_dir():
            return {"ok": False, "error": f"Selected folder does not exist: {raw_path}"}

        snap_path = raw_path
        inferred_repo = repo_id.strip().strip("/")

        # Support HF cache directory layout (models--owner--name/snapshots/<hash>)
        if raw_path.name.startswith("models--") and (raw_path / "snapshots").is_dir():
            snaps = [s for s in (raw_path / "snapshots").iterdir() if s.is_dir()]
            if snaps:
                snap_path = max(snaps, key=lambda p: p.stat().st_mtime)
            if not inferred_repo:
                inferred_repo = raw_path.name[len("models--"):].replace("--", "/", 1)

        if not _has_any_model_weights(snap_path):
            return {
                "ok": False,
                "error": f"No Hugging Face model weights or config found in '{snap_path}'.",
            }

        if not inferred_repo:
            if "--" in raw_path.name:
                inferred_repo = raw_path.name.replace("--", "/", 1)
            else:
                inferred_repo = f"local/{raw_path.name}"

        caps = inspect_diffusers_capabilities(
            inferred_repo,
            local_snapshot_path=snap_path,
            gpu_total_vram_mb=self.hardware.get_gpu_info().get("total_vram_mb", 0),
            ram_total_gb=self.hardware.get_ram_info().get("total_gb", 24.0),
        )
        size_bytes = _dir_bytes_fast(snap_path)

        with self._lock:
            reg = self._load_registry()
            reg[inferred_repo] = {
                "repo_id": inferred_repo,
                "local_path": str(snap_path),
                "task_type": caps["task_type"],
                "is_video": caps["is_video"],
                "is_3d": caps.get("is_3d", False),
                "pipeline_class": caps["pipeline_class"],
                "size_bytes": size_bytes,
                "source": "local_import",
                "downloaded_at": datetime.now(timezone.utc).isoformat(),
                "capabilities": caps,
            }
            self._save_registry(reg)

        return {
            "ok": True,
            "repo_id": inferred_repo,
            "local_path": str(snap_path),
            "size_bytes": size_bytes,
            "capabilities": caps,
        }

    def cancel_download(self, repo_id: str) -> bool:
        with self._lock:
            entry = self._active_downloads.get(repo_id.strip())
            if entry and isinstance(entry.get("cancel_event"), threading.Event):
                entry["cancel_event"].set()
                return True
        return False

    def get_download_status(self, repo_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._active_downloads.get(repo_id.strip())
            if not entry:
                return None
            return {k: v for k, v in entry.items() if k != "cancel_event"}

    def list_registered_models(self) -> List[Dict[str, Any]]:
        reg = self._load_registry()
        items: List[Dict[str, Any]] = []
        for _repo_id, entry in reg.items():
            p = Path(entry.get("local_path", ""))
            if p.exists():
                items.append(entry)
        return items

    def delete_local_model(self, repo_id: str, local_path: str) -> Dict[str, Any]:
        """Delete a downloaded HF Diffusers model directory after user confirmation, or unregister imported external models."""
        p = Path(local_path).resolve()
        hf_models_dir = Path(self.settings.get("storage", "hf_models_dir")).resolve()
        hf_cache_dir = Path(self.settings.get("storage", "hf_cache_dir")).resolve()

        with self._lock:
            reg = self._load_registry()
            entry = reg.get(repo_id)
            is_imported = bool(entry and entry.get("source") == "local_import")

        allowed = (hf_models_dir in p.parents) or (hf_cache_dir in p.parents)
        if not allowed:
            if is_imported:
                with self._lock:
                    reg = self._load_registry()
                    if repo_id in reg:
                        del reg[repo_id]
                        self._save_registry(reg)
                return {"ok": True, "message": f"Unregistered external model '{repo_id}' (files on disk kept)."}
            return {"ok": False, "error": "Refusing to delete path outside configured Hugging Face model directories."}
        if not p.exists():
            return {"ok": False, "error": "Model directory does not exist."}

        shutil.rmtree(p)
        with self._lock:
            reg = self._load_registry()
            if repo_id in reg:
                del reg[repo_id]
                self._save_registry(reg)
        return {"ok": True, "message": f"Deleted '{repo_id}' from {p}."}
