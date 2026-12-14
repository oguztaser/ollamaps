"""Diffusers Image Generation Engine with 6 GB VRAM safeguards and dynamic capability handling."""

from __future__ import annotations

import gc
import inspect
import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ollamaps_v3.backend.model_capabilities import inspect_diffusers_capabilities


def parse_resolution(resolution_str: str, aspect_ratio: str = "1:1") -> tuple[int, int]:
    """Parse WxH string or derive rounded-to-8 dimensions from aspect ratio."""
    if resolution_str and "x" in resolution_str.lower():
        try:
            w_s, h_s = resolution_str.lower().split("x", 1)
            w = max(256, (int(w_s.strip()) // 8) * 8)
            h = max(256, (int(h_s.strip()) // 8) * 8)
            return w, h
        except Exception:
            pass
    ratios = {
        "1:1": (512, 512),
        "4:3": (640, 480),
        "3:4": (480, 640),
        "16:9": (768, 432),
        "9:16": (432, 768),
    }
    return ratios.get(aspect_ratio, (512, 512))


class ImageEngine:
    """Runs Text-to-Image, Image-to-Image, and Reference Image generation safely."""

    def __init__(self, settings_manager, model_manager, reference_manager, hardware_monitor):
        self.settings = settings_manager
        self.models = model_manager
        self.refs = reference_manager
        self.hardware = hardware_monitor
        base_dir = Path(getattr(settings_manager, "base_dir", Path.home() / ".ollamaps"))
        self.history_path = base_dir / "image_history.json"
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pipe = None
        self._pipe_key: Optional[tuple[str, str, str, str]] = None
        self._active_offload_mode: str = "unloaded"
        self._video_engine_ref = None
        self._model3d_engine_ref = None

    def attach_video_engine(self, video_engine) -> None:
        self._video_engine_ref = video_engine

    def attach_model3d_engine(self, model3d_engine) -> None:
        self._model3d_engine_ref = model3d_engine

    def unload(self) -> None:
        """Unload active image pipeline to free VRAM and system RAM."""
        with self._lock:
            if self._pipe is not None:
                try:
                    del self._pipe
                except Exception:
                    pass
                self._pipe = None
                self._pipe_key = None
                self._active_offload_mode = "unloaded"
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def _load_history(self) -> List[Dict[str, Any]]:
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _append_history(self, entry: Dict[str, Any]) -> None:
        items = self._load_history()
        items.insert(0, entry)
        items = items[:100]
        tmp = self.history_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.history_path)

    def get_history(self) -> List[Dict[str, Any]]:
        items = self._load_history()
        # Also include legacy V2 generated images if not yet indexed
        out_dir = Path(self.settings.get("storage", "image_output_dir"))
        known_paths = {it.get("path") for it in items}
        if out_dir.exists():
            for png in sorted(out_dir.glob("*.png"), key=lambda p: p.stat().st_mtime, reverse=True):
                if str(png) not in known_paths:
                    items.append(
                        {
                            "id": png.stem,
                            "path": str(png),
                            "filename": png.name,
                            "prompt": png.stem,
                            "model": "unknown",
                            "created_at": datetime.fromtimestamp(png.stat().st_mtime, tz=timezone.utc).isoformat(),
                        }
                    )
        return items

    def _resolve_dtype(self, precision: str, has_cuda: bool):
        import torch

        if not has_cuda:
            return torch.float32
        p = (precision or "fp16").lower()
        if p == "bf16" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        if p == "fp32":
            return torch.float32
        return torch.float16

    def _load_pipeline(
        self,
        repo_or_path: str,
        mode: str,
        precision: str,
        cpu_offload: str,
        vae_tiling: bool,
        attention_slicing: bool,
        gpu_memory_budget_gb: float,
    ):
        import torch
        from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

        if self._video_engine_ref is not None:
            self._video_engine_ref.unload()
        if self._model3d_engine_ref is not None:
            self._model3d_engine_ref.unload()

        local_snap = self.models.resolve_local_snapshot(repo_or_path)
        source = str(local_snap) if local_snap else repo_or_path
        key = (source, mode, precision, cpu_offload)

        if self._pipe is not None and self._pipe_key == key:
            return self._pipe, self._active_offload_mode

        self.unload()

        has_cuda = torch.cuda.is_available()
        dtype = self._resolve_dtype(precision, has_cuda)
        is_flux2_klein = "flux-2-klein" in repo_or_path.lower() or "flux.2-klein" in repo_or_path.lower()

        load_kwargs: Dict[str, Any] = {"torch_dtype": dtype}
        if local_snap:
            load_kwargs["local_files_only"] = True

        if is_flux2_klein:
            import diffusers as _diffusers

            klein_cls = getattr(_diffusers, "Flux2KleinPipeline", None)
            if local_snap and not (local_snap / "model_index.json").exists():
                safetensors = sorted(local_snap.rglob("*.safetensors"))
                if klein_cls is not None and hasattr(klein_cls, "from_single_file") and safetensors:
                    pipe = klein_cls.from_single_file(str(safetensors[0]), **load_kwargs)
                else:
                    raise RuntimeError(
                        f"'{repo_or_path}' uses ComfyUI split/single-file weights without model_index.json. "
                        "Install latest diffusers with Flux2KleinPipeline or use 'black-forest-labs/FLUX.2-klein-4B'."
                    )
            elif klein_cls is not None:
                pipe = klein_cls.from_pretrained(source, **load_kwargs)
            else:
                pipe = AutoPipelineForText2Image.from_pretrained(source, **load_kwargs)
        else:
            auto_cls = AutoPipelineForImage2Image if mode == "image-to-image" else AutoPipelineForText2Image
            # Try fp16 variant first when fp16 is chosen, gracefully fall back if repo has no fp16 variant files
            if dtype == torch.float16:
                try:
                    pipe = auto_cls.from_pretrained(source, variant="fp16", **load_kwargs)
                except Exception:
                    pipe = auto_cls.from_pretrained(source, **load_kwargs)
            else:
                pipe = auto_cls.from_pretrained(source, **load_kwargs)

        offload_label = "CPU only"
        if has_cuda:
            offload_mode = (cpu_offload or "model").lower()
            free_vram_b, _ = torch.cuda.mem_get_info(0)
            free_vram_gb = free_vram_b / (1024 ** 3)

            if offload_mode == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                offload_label = "Sequential CPU Offload (Low VRAM)"
            elif offload_mode == "model" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                offload_label = "Model CPU Offload"
            elif offload_mode == "none" and free_vram_gb >= min(gpu_memory_budget_gb, 3.0):
                pipe = pipe.to("cuda")
                offload_label = "Full CUDA GPU"
            elif hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                offload_label = "Model CPU Offload (Auto-safe)"
            else:
                pipe = pipe.to("cuda")
                offload_label = "Full CUDA GPU"

        if attention_slicing and hasattr(pipe, "enable_attention_slicing"):
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        if vae_tiling:
            if hasattr(pipe, "enable_vae_tiling"):
                try:
                    pipe.enable_vae_tiling()
                except Exception:
                    pass
            elif hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                try:
                    pipe.vae.enable_tiling()
                except Exception:
                    pass

        self._pipe = pipe
        self._pipe_key = key
        self._active_offload_mode = offload_label
        return pipe, offload_label

    def get_capabilities(self, repo_or_path: str) -> Dict[str, Any]:
        snap = self.models.resolve_local_snapshot(repo_or_path)
        gpu = self.hardware.get_gpu_info()
        ram = self.hardware.get_ram_info()
        return inspect_diffusers_capabilities(
            repo_or_path,
            local_snapshot_path=snap,
            gpu_total_vram_mb=gpu.get("total_vram_mb", 0),
            ram_total_gb=ram.get("total_gb", 24.0),
        )

    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        mode: str = "text-to-image",
        negative_prompt: str = "",
        resolution: str = "512x512",
        aspect_ratio: str = "1:1",
        steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        seed: Optional[int] = None,
        num_images: int = 1,
        precision: Optional[str] = None,
        cpu_offload: Optional[str] = None,
        vae_tiling: Optional[bool] = None,
        attention_slicing: Optional[bool] = None,
        gpu_memory_budget_gb: Optional[float] = None,
        reference_image_path: Optional[str] = None,
        reference_image_data_url: Optional[str] = None,
        strength: float = 0.75,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Prompt cannot be empty."}

        img_cfg = self.settings.get("image") or {}
        target_model = (model_id or img_cfg.get("default_model") or "stabilityai/sdxl-turbo").strip()
        eff_precision = precision or img_cfg.get("precision", "fp16")
        eff_offload = cpu_offload or img_cfg.get("cpu_offload", "model")
        eff_tiling = img_cfg.get("vae_tiling", True) if vae_tiling is None else bool(vae_tiling)
        eff_slicing = img_cfg.get("attention_slicing", True) if attention_slicing is None else bool(attention_slicing)
        eff_budget = float(gpu_memory_budget_gb or img_cfg.get("gpu_memory_budget_gb", 4.5))
        width, height = parse_resolution(resolution or img_cfg.get("resolution", "512x512"), aspect_ratio)

        is_turbo = any(k in target_model.lower() for k in ("turbo", "schnell", "lightning", "lcm"))
        eff_steps = int(steps if steps is not None else (4 if is_turbo else img_cfg.get("steps", 20)))
        eff_guidance = float(guidance_scale if guidance_scale is not None else (0.0 if is_turbo else img_cfg.get("guidance_scale", 7.5)))
        eff_seed = int(seed if seed is not None else img_cfg.get("seed", -1))

        has_ref_img = bool(reference_image_path or reference_image_data_url)
        eff_mode = "image-to-image" if (mode == "image-to-image" or has_ref_img) else "text-to-image"

        ref_pil = None
        if has_ref_img:
            ref_res = self.refs.load_image_reference(
                file_path=reference_image_path,
                data_url=reference_image_data_url,
                target_size=(width, height),
            )
            if not ref_res.get("ok"):
                return ref_res
            ref_pil = ref_res["image"]

        try:
            import torch

            if progress_cb:
                progress_cb({"stage": "loading_pipeline", "progress": 5, "message": f"Loading {target_model}..."})

            with self._lock:
                pipe, offload_mode = self._load_pipeline(
                    target_model,
                    eff_mode,
                    eff_precision,
                    eff_offload,
                    eff_tiling,
                    eff_slicing,
                    eff_budget,
                )

                sig_params = set(inspect.signature(pipe.__call__).parameters.keys())
                gen_kwargs: Dict[str, Any] = {"prompt": clean_prompt}
                if "num_inference_steps" in sig_params:
                    gen_kwargs["num_inference_steps"] = max(1, eff_steps)
                if "guidance_scale" in sig_params:
                    gen_kwargs["guidance_scale"] = max(0.0, eff_guidance)
                if "negative_prompt" in sig_params and negative_prompt.strip():
                    gen_kwargs["negative_prompt"] = negative_prompt.strip()
                if "width" in sig_params and "height" in sig_params and eff_mode == "text-to-image":
                    gen_kwargs["width"] = width
                    gen_kwargs["height"] = height
                if eff_mode == "image-to-image" and ref_pil is not None:
                    if "image" in sig_params:
                        gen_kwargs["image"] = ref_pil
                    if "strength" in sig_params:
                        gen_kwargs["strength"] = max(0.05, min(1.0, float(strength)))

                used_seed = eff_seed if eff_seed >= 0 else int(time.time() * 1000) % (2 ** 31)
                if "generator" in sig_params:
                    gen_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(used_seed)

                if "callback_on_step_end" in sig_params and progress_cb:
                    total_s = max(1, eff_steps)

                    def _step_cb(_pipe, step_idx, _timestep, cb_kwargs):
                        if cancel_check and cancel_check():
                            raise InterruptedError("Image generation cancelled.")
                        pct = min(95, int(((step_idx + 1) / total_s) * 85) + 10)
                        progress_cb(
                            {
                                "stage": "denoising",
                                "step": step_idx + 1,
                                "total_steps": total_s,
                                "progress": pct,
                                "message": f"Step {step_idx + 1}/{total_s}",
                            }
                        )
                        return cb_kwargs

                    gen_kwargs["callback_on_step_end"] = _step_cb

                out_dir = Path(self.settings.get("storage", "image_output_dir"))
                out_dir.mkdir(parents=True, exist_ok=True)
                saved_outputs: List[Dict[str, Any]] = []

                count = max(1, min(4, int(num_images)))
                for idx in range(count):
                    if cancel_check and cancel_check():
                        return {"ok": False, "cancelled": True, "error": "Image generation cancelled."}
                    if idx > 0 and "generator" in sig_params:
                        gen_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(used_seed + idx)

                    t0 = time.time()
                    result = pipe(**gen_kwargs)
                    elapsed = round(time.time() - t0, 2)
                    image = result.images[0]

                    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                    slug = "".join(c if c.isalnum() else "_" for c in clean_prompt[:28]).strip("_") or "image"
                    suffix = f"_{idx+1}" if count > 1 else ""
                    out_path = out_dir / f"{ts}_{slug}{suffix}.png"
                    image.save(out_path)

                    entry = {
                        "id": str(uuid.uuid4()),
                        "path": str(out_path),
                        "filename": out_path.name,
                        "prompt": clean_prompt,
                        "model": target_model,
                        "mode": eff_mode,
                        "width": image.width,
                        "height": image.height,
                        "steps": eff_steps,
                        "guidance_scale": eff_guidance,
                        "seed": used_seed + idx,
                        "offload_mode": offload_mode,
                        "elapsed_sec": elapsed,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    self._append_history(entry)
                    saved_outputs.append(entry)

                gpu_after = self.hardware.get_gpu_info()
                return {
                    "ok": True,
                    "outputs": saved_outputs,
                    "offload_mode": offload_mode,
                    "gpu_snapshot": gpu_after,
                }
        except InterruptedError as exc:
            return {"ok": False, "cancelled": True, "error": str(exc)}
        except Exception as exc:
            # OOM recovery cleanup
            self.unload()
            return {"ok": False, "error": f"Image generation error: {exc}"}
