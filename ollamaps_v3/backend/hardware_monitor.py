"""Measured hardware and storage monitoring for Ollamaps V3."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

import psutil


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


class HardwareMonitor:
    """Reports actual measured GPU VRAM, system RAM, disk space, and model storage."""

    def __init__(self, settings_manager):
        self.settings = settings_manager
        self._storage_cache: Optional[Dict[str, Any]] = None
        self._storage_cache_ts: float = 0.0

    def get_gpu_info(self) -> Dict[str, Any]:
        """Collect measured GPU VRAM info via nvidia-smi and PyTorch CUDA."""
        info: Dict[str, Any] = {
            "available": False,
            "name": "No CUDA GPU detected",
            "total_vram_mb": 0,
            "used_vram_mb": 0,
            "free_vram_mb": 0,
            "pytorch_allocated_mb": 0,
            "pytorch_reserved_mb": 0,
            "cuda_available": False,
            "measurement_source": "unavailable",
            "measured": False,
        }

        # 1. Query nvidia-smi for real system-wide VRAM usage (includes desktop/DWM/Ollama)
        smi_path = shutil.which("nvidia-smi")
        if smi_path:
            try:
                res = subprocess.run(
                    [
                        smi_path,
                        "--query-gpu=name,memory.total,memory.used,memory.free",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=3,
                    check=False,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                )
                if res.returncode == 0 and res.stdout.strip():
                    line = res.stdout.strip().splitlines()[0]
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 4:
                        info["available"] = True
                        info["name"] = parts[0]
                        info["total_vram_mb"] = int(float(parts[1]))
                        info["used_vram_mb"] = int(float(parts[2]))
                        info["free_vram_mb"] = int(float(parts[3]))
                        info["measurement_source"] = "nvidia-smi"
                        info["measured"] = True
            except Exception:
                pass

        # 2. Enrich with PyTorch CUDA process stats if torch is importable
        try:
            import torch

            if torch.cuda.is_available():
                info["cuda_available"] = True
                info["available"] = True
                if not info["measured"]:
                    free_b, total_b = torch.cuda.mem_get_info(0)
                    info["name"] = torch.cuda.get_device_name(0)
                    info["total_vram_mb"] = round(total_b / (1024 ** 2))
                    info["free_vram_mb"] = round(free_b / (1024 ** 2))
                    info["used_vram_mb"] = info["total_vram_mb"] - info["free_vram_mb"]
                    info["measurement_source"] = "torch.cuda"
                    info["measured"] = True
                info["pytorch_allocated_mb"] = round(torch.cuda.memory_allocated(0) / (1024 ** 2), 1)
                info["pytorch_reserved_mb"] = round(torch.cuda.memory_reserved(0) / (1024 ** 2), 1)
        except Exception:
            pass

        return info

    def get_ram_info(self) -> Dict[str, Any]:
        """Collect measured system RAM metrics via psutil."""
        vm = psutil.virtual_memory()
        return {
            "total_gb": round(vm.total / (1024 ** 3), 2),
            "available_gb": round(vm.available / (1024 ** 3), 2),
            "used_gb": round(vm.used / (1024 ** 3), 2),
            "percent": round(vm.percent, 1),
            "measured": True,
            "measurement_source": "psutil",
        }

    def get_disk_info(self, target_path: str | Path | None = None) -> Dict[str, Any]:
        """Collect measured disk space for the target drive."""
        path = Path(target_path) if target_path else Path(self.settings.get("storage", "ollama_models_dir"))
        anchor = path
        while not anchor.exists() and anchor.parent != anchor:
            anchor = anchor.parent
        usage = shutil.disk_usage(str(anchor))
        return {
            "path": str(anchor),
            "total_gb": round(usage.total / (1024 ** 3), 2),
            "used_gb": round(usage.used / (1024 ** 3), 2),
            "free_gb": round(usage.free / (1024 ** 3), 2),
            "free_bytes": usage.free,
            "measured": True,
        }

    def get_storage_breakdown(self, force_refresh: bool = False) -> Dict[str, Any]:
        """Measure disk footprint of Ollama, Hugging Face cache, and generated outputs."""
        now = time.time()
        if not force_refresh and self._storage_cache and (now - self._storage_cache_ts) < 20.0:
            return self._storage_cache

        storage_cfg = self.settings.get("storage")
        ollama_dir = Path(storage_cfg["ollama_models_dir"])
        hf_cache_dir = Path(storage_cfg["hf_cache_dir"])
        hf_models_dir = Path(storage_cfg["hf_models_dir"])
        images_dir = Path(storage_cfg["image_output_dir"])
        videos_dir = Path(storage_cfg["video_output_dir"])

        ollama_bytes = _dir_size_bytes(ollama_dir)
        hf_cache_bytes = _dir_size_bytes(hf_cache_dir)
        hf_models_bytes = _dir_size_bytes(hf_models_dir)
        images_bytes = _dir_size_bytes(images_dir)
        videos_bytes = _dir_size_bytes(videos_dir)

        data = {
            "ollama_models": {"path": str(ollama_dir), "bytes": ollama_bytes, "gb": round(ollama_bytes / (1024 ** 3), 2)},
            "hf_cache": {"path": str(hf_cache_dir), "bytes": hf_cache_bytes, "gb": round(hf_cache_bytes / (1024 ** 3), 2)},
            "hf_models": {"path": str(hf_models_dir), "bytes": hf_models_bytes, "gb": round(hf_models_bytes / (1024 ** 3), 2)},
            "generated_images": {"path": str(images_dir), "bytes": images_bytes, "gb": round(images_bytes / (1024 ** 3), 3)},
            "generated_videos": {"path": str(videos_dir), "bytes": videos_bytes, "gb": round(videos_bytes / (1024 ** 3), 3)},
            "total_ai_storage_gb": round(
                (ollama_bytes + hf_cache_bytes + hf_models_bytes + images_bytes + videos_bytes) / (1024 ** 3), 2
            ),
            "measured": True,
        }
        self._storage_cache = data
        self._storage_cache_ts = now
        return data

    def get_snapshot(self, include_storage: bool = True) -> Dict[str, Any]:
        """Return complete hardware snapshot."""
        snapshot: Dict[str, Any] = {
            "gpu": self.get_gpu_info(),
            "ram": self.get_ram_info(),
            "disk": self.get_disk_info(),
            "timestamp": time.time(),
        }
        if include_storage:
            snapshot["storage"] = self.get_storage_breakdown()
        return snapshot
