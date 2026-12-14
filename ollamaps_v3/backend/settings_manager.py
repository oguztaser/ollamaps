"""Persistent configuration management for Ollamaps V3."""

from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path
from typing import Any, Dict


def _default_ollama_models_dir() -> str:
    env_dir = os.environ.get("OLLAMA_MODELS", "").strip()
    if env_dir:
        return env_dir
    home_models = Path.home() / ".ollama" / "models"
    if home_models.exists():
        return str(home_models)
    linux_models = Path("/usr/share/ollama/.ollama/models")
    if linux_models.exists():
        return str(linux_models)
    return str(home_models)


def _default_hf_cache_dir() -> str:
    env_dir = os.environ.get("HF_HUB_CACHE", "").strip() or os.environ.get("HF_HOME", "").strip()
    if env_dir:
        return env_dir
    return str(Path.home() / ".cache" / "huggingface" / "hub")


def _resolve_base_data_dir() -> Path:
    env_portable = os.environ.get("OLLAMAPS_PORTABLE", "").strip().lower() in ("1", "true", "yes")
    app_root = Path(__file__).resolve().parents[2]
    if env_portable or (app_root / ".portable").exists():
        return app_root / ".ollamaps"
    return Path.home() / ".ollamaps"


def get_default_settings() -> Dict[str, Any]:
    """Return a fresh copy of Ollamaps V3 default settings."""
    base_data = _resolve_base_data_dir()
    return {
        "ui": {
            "language": "tr",
        },
        "cloud": {
            "web_search_enabled": False,
            "search_provider": "duckduckgo",
            "max_results": 5,
            "hf_token": "",
        },
        "network": {
            "expose_to_network": False,
            "host": "127.0.0.1",
            "port": 11434,
            "allowed_origins": "",
        },
        "storage": {
            "ollama_models_dir": _default_ollama_models_dir(),
            "hf_models_dir": str(base_data / "hf_models"),
            "hf_cache_dir": _default_hf_cache_dir(),
            "image_output_dir": str(base_data / "generated_images"),
            "video_output_dir": str(base_data / "generated_videos"),
            "model3d_output_dir": str(base_data / "generated_3d_models"),
        },
        "chat": {
            "context_length": 16384,
            "default_model": "",
            "enhancement_enabled": True,
            "enhancement_model": "",
            "stream": True,
        },
        "image": {
            "default_model": "stabilityai/sdxl-turbo",
            "resolution": "512x512",
            "aspect_ratio": "1:1",
            "num_images": 1,
            "steps": 4,
            "guidance_scale": 0.0,
            "seed": -1,
            "precision": "fp16",
            "vae_tiling": True,
            "attention_slicing": True,
            "cpu_offload": "model",
            "gpu_memory_budget_gb": 4.5,
            "prompt_enhancement": True,
        },
        "video": {
            "default_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "resolution": "480x272",
            "fps": 16,
            "duration_sec": 1.5,
            "num_frames": 25,
            "steps": 15,
            "seed": -1,
            "precision": "fp16",
            "cpu_offload": "sequential",
            "gpu_memory_budget_gb": 4.5,
            "prompt_enhancement": True,
            "vae_tiling": True,
        },
        "model3d": {
            "default_model": "stabilityai/TripoSR",
            "default_image_model": "Comfy-Org/Flux-2-Klein-4B",
            "output_format": "glb",
            "resolution": "512x512",
            "mc_resolution": 256,
            "steps": 30,
            "guidance_scale": 7.5,
            "seed": -1,
            "precision": "fp16",
            "cpu_offload": "sequential",
            "gpu_memory_budget_gb": 4.5,
            "prompt_enhancement": True,
            "remove_background": True,
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


class SettingsManager:
    """Thread-safe JSON settings manager with validation and defaults."""

    MAX_CONTEXT_LENGTH = 262144  # 256K
    MIN_CONTEXT_LENGTH = 2048

    def __init__(self, settings_path: Path | None = None):
        self.base_dir = _resolve_base_data_dir()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.settings_path = settings_path or (self.base_dir / "settings.json")
        self._lock = threading.RLock()
        self._settings = self._load()

    def _load(self) -> Dict[str, Any]:
        defaults = get_default_settings()
        if not self.settings_path.exists():
            self._save_raw(defaults)
            return defaults
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged = _deep_merge(defaults, raw)
                return self._sanitize(merged)
        except Exception:
            pass
        return defaults

    def _save_raw(self, data: Dict[str, Any]) -> None:
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.settings_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.settings_path)

    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        ctx = int(data["chat"].get("context_length", 16384))
        data["chat"]["context_length"] = max(self.MIN_CONTEXT_LENGTH, min(self.MAX_CONTEXT_LENGTH, ctx))

        port = int(data["network"].get("port", 11434))
        data["network"]["port"] = max(1024, min(65535, port))

        if not data["network"].get("expose_to_network", False):
            data["network"]["host"] = "127.0.0.1"

        img = data["image"]
        img["steps"] = max(1, min(150, int(img.get("steps", 4))))
        img["num_images"] = max(1, min(4, int(img.get("num_images", 1))))
        img["guidance_scale"] = max(0.0, min(30.0, float(img.get("guidance_scale", 0.0))))
        img["gpu_memory_budget_gb"] = max(1.0, min(64.0, float(img.get("gpu_memory_budget_gb", 4.5))))

        vid = data["video"]
        vid["fps"] = max(4, min(60, int(vid.get("fps", 16))))
        vid["num_frames"] = max(5, min(241, int(vid.get("num_frames", 25))))
        vid["steps"] = max(1, min(100, int(vid.get("steps", 15))))
        vid["duration_sec"] = max(0.5, min(15.0, float(vid.get("duration_sec", 1.5))))
        vid["gpu_memory_budget_gb"] = max(1.0, min(64.0, float(vid.get("gpu_memory_budget_gb", 4.5))))

        m3d = data["model3d"]
        m3d["mc_resolution"] = max(64, min(512, int(m3d.get("mc_resolution", 256))))
        m3d["steps"] = max(1, min(150, int(m3d.get("steps", 30))))
        m3d["guidance_scale"] = max(0.0, min(30.0, float(m3d.get("guidance_scale", 7.5))))
        m3d["gpu_memory_budget_gb"] = max(1.0, min(64.0, float(m3d.get("gpu_memory_budget_gb", 4.5))))
        fmt = str(m3d.get("output_format", "glb")).lower()
        m3d["output_format"] = fmt if fmt in ("glb", "obj", "ply") else "glb"
        return data

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._settings)

    def get(self, section: str, key: str | None = None, default: Any = None) -> Any:
        with self._lock:
            sec = self._settings.get(section)
            if key is None:
                return copy.deepcopy(sec) if sec is not None else default
            if isinstance(sec, dict):
                return copy.deepcopy(sec.get(key, default))
            return default

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(patch, dict):
            raise ValueError("Settings patch must be a JSON object.")
        with self._lock:
            merged = _deep_merge(self._settings, patch)
            sanitized = self._sanitize(merged)
            self._settings = sanitized
            self._save_raw(sanitized)
            return copy.deepcopy(sanitized)

    def reset_to_defaults(self) -> Dict[str, Any]:
        with self._lock:
            defaults = get_default_settings()
            self._settings = defaults
            self._save_raw(defaults)
            return copy.deepcopy(defaults)
