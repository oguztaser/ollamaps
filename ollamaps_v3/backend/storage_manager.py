"""Disk safety, storage calculation, and model path protection."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict


SAFETY_HEADROOM_BYTES = int(1.5 * (1024 ** 3))  # Always preserve >= 1.5 GiB OS headroom
LARGE_DOWNLOAD_THRESHOLD_BYTES = 1 * (1024 ** 3)  # Require explicit confirmation >= 1 GiB


class StorageManager:
    """Protects user model directories and enforces disk checks before downloads."""

    def __init__(self, settings_manager):
        self.settings = settings_manager

    def ensure_output_dirs(self) -> None:
        storage = self.settings.get("storage")
        for key in ("hf_models_dir", "image_output_dir", "video_output_dir", "model3d_output_dir"):
            if key in storage and storage[key]:
                Path(storage[key]).mkdir(parents=True, exist_ok=True)

    def check_download_space(
        self,
        target_dir: str | Path,
        download_bytes: int,
        temp_overhead_ratio: float = 0.10,
    ) -> Dict[str, Any]:
        """Calculate total required disk space including temp staging overhead."""
        target = Path(target_dir)
        anchor = target
        while not anchor.exists() and anchor.parent != anchor:
            anchor = anchor.parent

        usage = shutil.disk_usage(str(anchor))
        free_bytes = usage.free
        temp_bytes = int(download_bytes * temp_overhead_ratio)
        total_required = download_bytes + temp_bytes
        remaining_after = free_bytes - total_required
        sufficient = remaining_after >= SAFETY_HEADROOM_BYTES
        requires_confirmation = download_bytes >= LARGE_DOWNLOAD_THRESHOLD_BYTES or not sufficient

        return {
            "target_dir": str(target),
            "drive_root": str(anchor),
            "free_bytes": free_bytes,
            "free_gb": round(free_bytes / (1024 ** 3), 2),
            "download_bytes": download_bytes,
            "download_gb": round(download_bytes / (1024 ** 3), 2),
            "temp_overhead_bytes": temp_bytes,
            "temp_overhead_gb": round(temp_bytes / (1024 ** 3), 2),
            "total_required_bytes": total_required,
            "total_required_gb": round(total_required / (1024 ** 3), 2),
            "remaining_after_gb": round(max(0, remaining_after) / (1024 ** 3), 2),
            "safety_headroom_gb": round(SAFETY_HEADROOM_BYTES / (1024 ** 3), 2),
            "sufficient": sufficient,
            "requires_confirmation": requires_confirmation,
            "warning": (
                f"Insufficient free space on {anchor}: needs {total_required / (1024 ** 3):.2f} GB "
                f"(+1.5 GB OS headroom), only {free_bytes / (1024 ** 3):.2f} GB free."
                if not sufficient
                else (
                    f"Large download ({download_bytes / (1024 ** 3):.2f} GB). Confirmation required."
                    if requires_confirmation
                    else ""
                )
            ),
        }

    def validate_model_location(self, new_dir: str) -> Dict[str, Any]:
        """Validate a user-chosen model location without silently moving existing models."""
        p = Path(new_dir).expanduser()
        if not str(p).strip():
            return {"valid": False, "error": "Path cannot be empty."}
        try:
            anchor = p
            while not anchor.exists() and anchor.parent != anchor:
                anchor = anchor.parent
            usage = shutil.disk_usage(str(anchor))
            return {
                "valid": True,
                "path": str(p),
                "exists": p.exists(),
                "free_gb": round(usage.free / (1024 ** 3), 2),
            }
        except Exception as exc:
            return {"valid": False, "error": str(exc)}
