"""Unified model manager across Ollama LLMs, HF GGUF, Image, Video, and 3D models."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ollamaps_v3.backend.model_capabilities import inspect_diffusers_capabilities


def _dir_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total


def _has_model_weights(path: Path) -> bool:
    for marker in ("model_index.json", "config.json", "tokenizer.json", "params.json"):
        if (path / marker).exists():
            return True
    exts = (".safetensors", ".bin", ".gguf", ".pt", ".pth", ".ckpt", ".onnx")
    try:
        for p in path.rglob("*"):
            if p.is_file() and p.suffix.lower() in exts:
                return True
    except OSError:
        return False
    return False


class ModelManager:
    """Unified view and lifecycle actions for Ollama GGUF, Diffusers, and 3D models."""

    def __init__(self, settings_manager, ollama_manager, hf_manager, hardware_monitor):
        self.settings = settings_manager
        self.ollama = ollama_manager
        self.hf = hf_manager
        self.hardware = hardware_monitor
        self._cache_diffusers: Optional[List[Dict[str, Any]]] = None

    def _discover_hf_cache_diffusers(self, force_refresh: bool = False) -> List[Dict[str, Any]]:
        """Discover Diffusers / 3D models already cached in ~/.cache/huggingface/hub."""
        if not force_refresh and self._cache_diffusers is not None:
            return list(self._cache_diffusers)
        cache_dir = Path(self.settings.get("storage", "hf_cache_dir"))
        found: List[Dict[str, Any]] = []
        if not cache_dir.exists():
            self._cache_diffusers = found
            return found

        gpu_info = self.hardware.get_gpu_info()
        ram_info = self.hardware.get_ram_info()

        for model_dir in cache_dir.iterdir():
            if not model_dir.is_dir() or not model_dir.name.startswith("models--"):
                continue
            snapshots_dir = model_dir / "snapshots"
            if not snapshots_dir.exists():
                continue
            snapshots = [s for s in snapshots_dir.iterdir() if s.is_dir()]
            if not snapshots:
                continue
            latest_snap = max(snapshots, key=lambda p: p.stat().st_mtime)
            if not _has_model_weights(latest_snap):
                continue

            repo_id = model_dir.name[len("models--"):].replace("--", "/", 1)
            caps = inspect_diffusers_capabilities(
                repo_id,
                local_snapshot_path=latest_snap,
                gpu_total_vram_mb=gpu_info.get("total_vram_mb", 0),
                ram_total_gb=ram_info.get("total_gb", 24.0),
            )
            cat = "3d" if caps.get("is_3d") else ("video" if caps.get("is_video") else "image")
            found.append(
                {
                    "id": repo_id,
                    "name": repo_id,
                    "category": cat,
                    "backend": "diffusers",
                    "location": str(model_dir),
                    "snapshot_path": str(latest_snap),
                    "size_bytes": _dir_bytes(model_dir),
                    "status": "downloaded",
                    "capabilities": caps,
                }
            )
        self._cache_diffusers = found
        return list(found)

    def _discover_hf_models_dir(self) -> List[Dict[str, Any]]:
        """Discover models stored directly inside configured hf_models_dir."""
        models_dir_str = self.settings.get("storage", "hf_models_dir")
        if not models_dir_str:
            return []
        models_dir = Path(models_dir_str)
        if not models_dir.exists() or not models_dir.is_dir():
            return []
        gpu_info = self.hardware.get_gpu_info()
        ram_info = self.hardware.get_ram_info()
        found: List[Dict[str, Any]] = []
        for sub in models_dir.iterdir():
            if not sub.is_dir():
                continue
            if not _has_model_weights(sub):
                continue
            repo_id = sub.name.replace("--", "/", 1) if "--" in sub.name else f"local/{sub.name}"
            caps = inspect_diffusers_capabilities(
                repo_id,
                local_snapshot_path=sub,
                gpu_total_vram_mb=gpu_info.get("total_vram_mb", 0),
                ram_total_gb=ram_info.get("total_gb", 24.0),
            )
            cat = "3d" if caps.get("is_3d") else ("video" if caps.get("is_video") else "image")
            found.append(
                {
                    "id": repo_id,
                    "name": repo_id,
                    "category": cat,
                    "backend": "diffusers",
                    "location": str(sub),
                    "snapshot_path": str(sub),
                    "size_bytes": _dir_bytes(sub),
                    "status": "downloaded",
                    "capabilities": caps,
                }
            )
        return found

    def list_all_models(self, category: str = "all", query: str = "") -> List[Dict[str, Any]]:
        """Return unified model list separated cleanly by Ollama GGUF vs Diffusers/3D."""
        items: List[Dict[str, Any]] = []
        seen_diffusers = set()

        # 1. Ollama LLMs & HF GGUF models
        if category in ("all", "ollama", "hf_gguf"):
            for om in self.ollama.get_all_models():
                name = om["name"]
                is_hf_gguf = name.startswith("hf.co/")
                cat = "hf_gguf" if is_hf_gguf else "ollama"
                items.append(
                    {
                        "id": name,
                        "name": name,
                        "category": cat,
                        "backend": "ollama",
                        "location": om.get("path", ""),
                        "size_bytes": om.get("size_bytes", 0),
                        "status": om.get("status", "useful"),
                        "details": om.get("details", {}),
                        "capabilities": {
                            "task_type": "text-generation",
                            "pipeline_class": "Ollama/GGUF",
                            "references": {
                                "text_reference": True,
                                "image_reference": "vision" in str(om.get("details", {})).lower(),
                                "video_reference": False,
                            },
                        },
                    }
                )

        # 2. Registered & cached HF Diffusers / 3D models
        if category in ("all", "image", "video", "3d"):
            for entry in self.hf.list_registered_models():
                repo_id = entry["repo_id"]
                seen_diffusers.add(repo_id)
                caps = entry.get("capabilities") or {}
                is_3d = bool(entry.get("is_3d") or caps.get("is_3d"))
                if not is_3d:
                    lp = Path(entry.get("local_path", ""))
                    fresh_caps = inspect_diffusers_capabilities(repo_id, local_snapshot_path=lp if lp.exists() else None)
                    if fresh_caps.get("is_3d"):
                        caps = fresh_caps
                        is_3d = True
                cat = "3d" if is_3d else ("video" if entry.get("is_video") else "image")
                items.append(
                    {
                        "id": repo_id,
                        "name": repo_id,
                        "category": cat,
                        "backend": "diffusers",
                        "location": entry.get("local_path", ""),
                        "snapshot_path": entry.get("local_path", ""),
                        "size_bytes": entry.get("size_bytes") or _dir_bytes(Path(entry.get("local_path", ""))),
                        "status": "downloaded",
                        "capabilities": caps,
                    }
                )

            for local_dir_item in self._discover_hf_models_dir():
                if local_dir_item["id"] not in seen_diffusers:
                    seen_diffusers.add(local_dir_item["id"])
                    items.append(local_dir_item)

            for cached in self._discover_hf_cache_diffusers(force_refresh=True):
                if cached["id"] not in seen_diffusers:
                    seen_diffusers.add(cached["id"])
                    items.append(cached)

        q = (query or "").strip().lower()
        filtered = []
        for item in items:
            if category != "all":
                if category == "ollama":
                    if item["category"] not in ("ollama", "hf_gguf"):
                        continue
                elif item["category"] != category:
                    continue
            if q and q not in item["name"].lower() and q not in item.get("category", "").lower():
                continue
            filtered.append(item)
        return filtered

    def resolve_local_snapshot(self, repo_or_path: str) -> Optional[Path]:
        """Resolve local downloaded snapshot directory if present so generation prefers local weights."""
        clean = repo_or_path.strip().strip("/")
        p = Path(clean)
        if p.exists() and _has_model_weights(p):
            return p

        for entry in self.hf.list_registered_models():
            if entry["repo_id"].lower() == clean.lower():
                lp = Path(entry["local_path"])
                if lp.exists():
                    return lp

        models_dir_str = self.settings.get("storage", "hf_models_dir")
        if models_dir_str:
            direct_dir = Path(models_dir_str) / clean.replace("/", "--")
            if direct_dir.exists() and _has_model_weights(direct_dir):
                return direct_dir
            if clean.startswith("local/"):
                local_sub = Path(models_dir_str) / clean.split("/", 1)[1]
                if local_sub.exists() and _has_model_weights(local_sub):
                    return local_sub

        cache_dir = Path(self.settings.get("storage", "hf_cache_dir"))
        hub_dir = cache_dir / f"models--{clean.replace('/', '--')}" / "snapshots"
        if hub_dir.exists():
            snaps = [s for s in hub_dir.iterdir() if s.is_dir() and _has_model_weights(s)]
            if snaps:
                return max(snaps, key=lambda x: x.stat().st_mtime)
        return None

    def open_model_directory(self, path_str: str) -> Dict[str, Any]:
        p = Path(path_str)
        target = p if p.is_dir() else p.parent
        if not target.exists():
            return {"ok": False, "error": f"Directory does not exist: {target}"}
        try:
            if os.name == "nt":
                os.startfile(str(target))
            else:
                subprocess.Popen(["xdg-open", str(target)])
            return {"ok": True, "path": str(target)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}
