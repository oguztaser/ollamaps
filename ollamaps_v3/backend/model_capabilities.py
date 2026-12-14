"""Dynamic model capability inspection without hardcoding pipeline behaviors."""

from __future__ import annotations

import importlib
import inspect
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional


def _resolve_diffusers_class(class_name: str):
    if not class_name:
        return None
    try:
        diffusers = importlib.import_module("diffusers")
        return getattr(diffusers, class_name, None)
    except Exception:
        return None


def _inspect_pipeline_signature(cls) -> List[str]:
    if cls is None:
        return []
    try:
        sig = inspect.signature(cls.__call__)
        return [p for p in sig.parameters.keys() if p != "self"]
    except Exception:
        return []


def _supports_i2i_via_autopipeline(class_name: str) -> bool:
    if not class_name:
        return False
    try:
        from diffusers.pipelines.auto_pipeline import AUTO_IMAGE2IMAGE_PIPELINES_MAPPING

        for cls in AUTO_IMAGE2IMAGE_PIPELINES_MAPPING.values():
            if cls.__name__ == class_name:
                return True
        prefix = class_name.replace("Pipeline", "")
        for key in AUTO_IMAGE2IMAGE_PIPELINES_MAPPING.keys():
            if key in prefix.lower():
                return True
    except Exception:
        pass
    return False


def _fetch_hf_json(repo_id: str, filename: str, token: Optional[str] = None) -> Optional[Dict[str, Any]]:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    headers = {"User-Agent": "ollamaps/3.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return None


def assess_hardware_fit(
    weight_bytes: int,
    gpu_total_vram_mb: int,
    ram_total_gb: float,
    task_type: str,
) -> Dict[str, Any]:
    """Estimate VRAM/RAM compatibility based on actual weight size and hardware."""
    size_gb = round(weight_bytes / (1024 ** 3), 2) if weight_bytes > 0 else 0.0
    if "video" in task_type:
        activation_overhead_gb = 2.0
    elif "3d" in task_type:
        activation_overhead_gb = 1.6
    else:
        activation_overhead_gb = 1.2
    est_vram_gb = round((size_gb * 1.15) + activation_overhead_gb, 2) if size_gb > 0 else 0.0
    est_ram_gb = round(max(4.0, size_gb * 1.5 + 3.0), 2) if size_gb > 0 else 0.0
    gpu_gb = gpu_total_vram_mb / 1024.0 if gpu_total_vram_mb > 0 else 0.0

    if gpu_gb <= 0:
        tier = "cpu_only"
        note = "No CUDA GPU detected; CPU execution will be very slow."
    elif size_gb == 0:
        tier = "unknown"
        note = "Model file size unavailable; inspect repository weights before running."
    elif est_vram_gb <= max(1.0, gpu_gb - 0.8):
        tier = "gpu_native"
        note = f"Estimated ~{est_vram_gb} GB VRAM fits within {gpu_gb:.1f} GB GPU."
    elif est_ram_gb <= ram_total_gb * 0.85:
        tier = "sequential_offload"
        note = (
            f"Estimated ~{est_vram_gb} GB peak exceeds {gpu_gb:.1f} GB VRAM; "
            "requires sequential CPU offload + VAE tiling."
        )
    else:
        tier = "high_risk"
        note = (
            f"Estimated ~{est_vram_gb} GB VRAM / ~{est_ram_gb} GB RAM may exceed system resources "
            f"({gpu_gb:.1f} GB VRAM, {ram_total_gb:.1f} GB RAM)."
        )

    return {
        "estimated": True,
        "model_size_gb": size_gb,
        "estimated_vram_gb": est_vram_gb,
        "estimated_ram_gb": est_ram_gb,
        "estimated_disk_gb": round(size_gb * 1.10, 2) if size_gb > 0 else 0.0,
        "compatibility_tier": tier,
        "note": note,
    }


def inspect_diffusers_capabilities(
    repo_or_path: str,
    local_snapshot_path: Optional[Path] = None,
    hf_api_data: Optional[Dict[str, Any]] = None,
    gpu_total_vram_mb: int = 6144,
    ram_total_gb: float = 24.0,
) -> Dict[str, Any]:
    """Dynamically inspect a Diffusers / 3D / Comfy-Org model's pipeline class, parameters, and reference support."""
    token = os.environ.get("HF_TOKEN", "").strip() or None
    model_index: Optional[Dict[str, Any]] = None

    if local_snapshot_path and (local_snapshot_path / "model_index.json").exists():
        try:
            model_index = json.loads((local_snapshot_path / "model_index.json").read_text(encoding="utf-8"))
        except Exception:
            model_index = None
    elif "/" in repo_or_path and not Path(repo_or_path).exists():
        model_index = _fetch_hf_json(repo_or_path, "model_index.json", token=token)

    repo_lower = (repo_or_path or "").lower()
    class_name = (model_index or {}).get("_class_name", "")
    pipeline_tag = (hf_api_data or {}).get("pipeline_tag", "") or ""
    tags = [str(t).lower() for t in ((hf_api_data or {}).get("tags") or [])]

    # Recognize Flux-2-Klein (Comfy-Org single/split-file or BFL diffusers)
    is_flux2_klein = "flux-2-klein" in repo_lower or "flux.2-klein" in repo_lower
    if not class_name and is_flux2_klein:
        class_name = "Flux2KleinPipeline"

    cls = _resolve_diffusers_class(class_name)
    call_params = _inspect_pipeline_signature(cls)

    is_3d = (
        "shap" in class_name.lower()
        or "triposr" in repo_lower
        or "hunyuan3d" in repo_lower
        or "zero123" in repo_lower
        or "instantmesh" in repo_lower
        or "trellis" in repo_lower
        or "shap-e" in repo_lower
        or "stable-fast-3d" in repo_lower
        or "sf3d" in repo_lower
        or "spar3d" in repo_lower
        or "wonder3d" in repo_lower
        or "unique3d" in repo_lower
        or "era3d" in repo_lower
        or pipeline_tag in ("image-to-3d", "text-to-3d")
        or any(t in tags for t in ("image-to-3d", "text-to-3d", "3d"))
    )

    is_video = (not is_3d) and (
        "video" in class_name.lower()
        or "wan" in class_name.lower()
        or "ltx" in class_name.lower()
        or pipeline_tag in ("text-to-video", "image-to-video", "video-to-video")
        or any(t in tags for t in ("text-to-video", "image-to-video", "video-to-video"))
    )

    accepts_image = (
        "image" in call_params
        or "ip_adapter_image" in call_params
        or "conditions" in call_params
        or is_flux2_klein
    )
    accepts_video = "video" in call_params or "conditions" in call_params
    supports_i2i_auto = (not is_video) and (not is_3d) and _supports_i2i_via_autopipeline(class_name)

    supported_modes: List[str] = []
    if is_3d:
        supported_modes = ["text-to-3d", "image-to-3d", "reference-to-3d"]
    elif is_video:
        if "image" in call_params and "video" not in call_params and "ImageToVideo" in class_name:
            supported_modes.append("image-to-video")
        elif "VideoToVideo" in class_name:
            supported_modes.append("video-to-video")
        else:
            supported_modes.append("text-to-video")
            if accepts_image:
                supported_modes.append("image-to-video")
            if accepts_video:
                supported_modes.append("video-to-video")
        if pipeline_tag and pipeline_tag not in supported_modes and pipeline_tag in (
            "text-to-video",
            "image-to-video",
            "video-to-video",
        ):
            supported_modes.append(pipeline_tag)
    else:
        if "ImageToImage" in class_name or "Img2Img" in class_name:
            supported_modes.append("image-to-image")
        else:
            supported_modes.append("text-to-image")
            if accepts_image or supports_i2i_auto:
                supported_modes.append("image-to-image")

    if is_3d:
        task_type = pipeline_tag or "image-to-3d"
    elif is_video:
        task_type = pipeline_tag or (supported_modes[0] if supported_modes else "text-to-video")
    else:
        task_type = pipeline_tag or (supported_modes[0] if supported_modes else "text-to-image")

    # Calculate weight bytes from local snapshot or HF API siblings
    weight_bytes = 0
    if local_snapshot_path and local_snapshot_path.exists():
        all_weights = [
            p for p in local_snapshot_path.rglob("*")
            if p.is_file() and p.suffix in (".safetensors", ".bin", ".pt", ".ckpt")
        ]
        fp16_st = [p for p in all_weights if p.name.endswith(".fp16.safetensors")]
        st_files = [p for p in all_weights if p.suffix == ".safetensors" and not p.name.endswith(".fp16.safetensors")]
        chosen = fp16_st if fp16_st else (st_files if st_files else all_weights)
        if fp16_st:
            fp16_parents = {p.parent for p in fp16_st}
            chosen = list(fp16_st) + [p for p in st_files if p.parent not in fp16_parents]
        weight_bytes = sum(p.stat().st_size for p in chosen)
    elif hf_api_data and isinstance(hf_api_data.get("siblings"), list):
        sibs = hf_api_data["siblings"]
        fp16_sibs = [s for s in sibs if str(s.get("rfilename", "")).endswith(".fp16.safetensors")]
        st_sibs = [
            s for s in sibs
            if str(s.get("rfilename", "")).endswith(".safetensors")
            and not str(s.get("rfilename", "")).endswith(".fp16.safetensors")
        ]
        if fp16_sibs:
            fp16_dirs = {str(s.get("rfilename", "")).rsplit("/", 1)[0] for s in fp16_sibs}
            chosen_sibs = list(fp16_sibs) + [
                s for s in st_sibs if str(s.get("rfilename", "")).rsplit("/", 1)[0] not in fp16_dirs
            ]
        elif st_sibs:
            chosen_sibs = st_sibs
        else:
            chosen_sibs = [
                s for s in sibs if str(s.get("rfilename", "")).endswith((".bin", ".pt", ".ckpt"))
            ]
        weight_bytes = sum(int(s.get("size") or 0) for s in chosen_sibs)

    image_ref_mechanisms: List[str] = []
    if "image" in call_params or is_3d:
        image_ref_mechanisms.append("native_image_conditioning")
    if "conditions" in call_params:
        image_ref_mechanisms.append("ltx_condition")
    if "ip_adapter_image" in call_params:
        image_ref_mechanisms.append("ip_adapter")
    if is_flux2_klein and "native_image_conditioning" not in image_ref_mechanisms:
        image_ref_mechanisms.append("flux2_klein_edit")
    if supports_i2i_auto and "native_image_conditioning" not in image_ref_mechanisms:
        image_ref_mechanisms.append("autopipeline_img2img")

    video_ref_mechanisms: List[str] = []
    if "video" in call_params:
        video_ref_mechanisms.append("native_video_conditioning")
    if "conditions" in call_params:
        video_ref_mechanisms.append("ltx_video_condition")

    supported_parameters = {
        "negative_prompt": "negative_prompt" in call_params or not call_params,
        "guidance_scale": "guidance_scale" in call_params or not call_params,
        "num_inference_steps": "num_inference_steps" in call_params or not call_params,
        "width_height": ("width" in call_params and "height" in call_params) or not call_params,
        "num_frames": "num_frames" in call_params,
        "frame_rate": "frame_rate" in call_params,
        "strength": "strength" in call_params or supports_i2i_auto,
        "seed": "generator" in call_params or not call_params,
    }

    return {
        "repo_or_path": repo_or_path,
        "pipeline_class": class_name or ("3DMeshPipeline" if is_3d else "Unknown"),
        "pipeline_installed": cls is not None or is_3d,
        "task_type": task_type,
        "is_video": is_video,
        "is_3d": is_3d,
        "supported_modes": supported_modes,
        "call_parameters": call_params,
        "supported_parameters": supported_parameters,
        "references": {
            "text_reference": True,
            "image_reference": len(image_ref_mechanisms) > 0,
            "image_mechanisms": image_ref_mechanisms,
            "video_reference": len(video_ref_mechanisms) > 0,
            "video_mechanisms": video_ref_mechanisms,
            "multi_image_reference": is_3d or is_flux2_klein,
        },
        "hardware": assess_hardware_fit(weight_bytes, gpu_total_vram_mb, ram_total_gb, task_type),
    }
