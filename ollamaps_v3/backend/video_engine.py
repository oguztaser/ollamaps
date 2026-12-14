"""Diffusers Video Generation Engine (T2V / I2V / V2V) with 6 GB VRAM memory management."""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ollamaps_v3.backend.model_capabilities import inspect_diffusers_capabilities


class VideoEngine:
    """Runs Text-to-Video, Image-to-Video, and Video-to-Video pipelines with CPU/sequential offload."""

    # Investigated lightweight video models for 6 GB VRAM / 24 GB RAM systems
    RECOMMENDED_MODELS = [
        {
            "repo_id": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
            "name": "Wan 2.1 T2V 1.3B",
            "pipeline_class": "WanPipeline",
            "modes": ["text-to-video"],
            "notes": "1.3B DiT + UMT5-XXL encoder (~10+ GB disk). Runs on 6 GB VRAM only via sequential CPU offload + VAE tiling.",
        },
        {
            "repo_id": "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
            "name": "Wan 2.1 I2V (High VRAM Warning)",
            "pipeline_class": "WanImageToVideoPipeline",
            "modes": ["image-to-video"],
            "notes": "14B parameters exceed 6 GB VRAM and 24 GB RAM; inspect hardware compatibility before attempting.",
        },
        {
            "repo_id": "Lightricks/LTX-Video",
            "name": "LTX-Video 2B",
            "pipeline_class": "LTXPipeline",
            "modes": ["text-to-video", "image-to-video"],
            "notes": "2B DiT + T5-XXL encoder (~10+ GB disk). Requires sequential CPU offload + VAE tiling on 6 GB VRAM.",
        },
        {
            "repo_id": "ali-vilab/text-to-video-ms-1.7b",
            "name": "ModelScope T2V 1.7B",
            "pipeline_class": "TextToVideoSDPipeline",
            "modes": ["text-to-video"],
            "notes": "Lightweight UNet T2V (~6 GB disk). Fits 6 GB VRAM with model CPU offload + attention slicing.",
        },
    ]

    def __init__(self, settings_manager, model_manager, reference_manager, hardware_monitor):
        self.settings = settings_manager
        self.models = model_manager
        self.refs = reference_manager
        self.hardware = hardware_monitor
        base_dir = Path(getattr(settings_manager, "base_dir", Path.home() / ".ollamaps"))
        self.history_path = base_dir / "video_history.json"
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pipe = None
        self._pipe_key: Optional[tuple[str, str, str, str]] = None
        self._offload_mode: str = "unloaded"
        self._image_engine_ref = None

    def attach_image_engine(self, image_engine) -> None:
        self._image_engine_ref = image_engine

    def unload(self) -> None:
        with self._lock:
            if self._pipe is not None:
                try:
                    del self._pipe
                except Exception:
                    pass
                self._pipe = None
                self._pipe_key = None
                self._offload_mode = "unloaded"
                gc.collect()
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    def get_history(self) -> List[Dict[str, Any]]:
        if not self.history_path.exists():
            return []
        try:
            data = json.loads(self.history_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _append_history(self, entry: Dict[str, Any]) -> None:
        items = self.get_history()
        items.insert(0, entry)
        items = items[:60]
        tmp = self.history_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.history_path)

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

    def _select_pipeline_class(self, base_class_name: str, mode: str):
        diffusers = importlib.import_module("diffusers")
        if mode == "image-to-video":
            if "Wan" in base_class_name and hasattr(diffusers, "WanImageToVideoPipeline"):
                return diffusers.WanImageToVideoPipeline
            if "LTX" in base_class_name and hasattr(diffusers, "LTXImageToVideoPipeline"):
                return diffusers.LTXImageToVideoPipeline
            if "CogVideoX" in base_class_name and hasattr(diffusers, "CogVideoXImageToVideoPipeline"):
                return diffusers.CogVideoXImageToVideoPipeline
        elif mode == "video-to-video":
            if "Wan" in base_class_name and hasattr(diffusers, "WanVideoToVideoPipeline"):
                return diffusers.WanVideoToVideoPipeline
            if "LTX" in base_class_name and hasattr(diffusers, "LTXConditionPipeline"):
                return diffusers.LTXConditionPipeline
            if "CogVideoX" in base_class_name and hasattr(diffusers, "CogVideoXVideoToVideoPipeline"):
                return diffusers.CogVideoXVideoToVideoPipeline
            if hasattr(diffusers, "VideoToVideoSDPipeline"):
                return diffusers.VideoToVideoSDPipeline

        cls = getattr(diffusers, base_class_name, None)
        if cls is not None:
            return cls
        return diffusers.DiffusionPipeline

    def _load_pipeline(
        self,
        repo_or_path: str,
        mode: str,
        precision: str,
        cpu_offload: str,
        vae_tiling: bool,
    ):
        import torch

        if self._image_engine_ref is not None:
            self._image_engine_ref.unload()

        local_snap = self.models.resolve_local_snapshot(repo_or_path)
        if not local_snap:
            raise FileNotFoundError(
                f"Video model '{repo_or_path}' is not downloaded locally. "
                "Download it via the Hugging Face Hub with disk-space confirmation first."
            )

        caps = inspect_diffusers_capabilities(repo_or_path, local_snapshot_path=local_snap)
        pipe_cls = self._select_pipeline_class(caps.get("pipeline_class", ""), mode)
        key = (str(local_snap), pipe_cls.__name__, precision, cpu_offload)
        if self._pipe is not None and self._pipe_key == key:
            return self._pipe, self._offload_mode

        self.unload()

        has_cuda = torch.cuda.is_available()
        if not has_cuda:
            dtype = torch.float32
        elif precision == "bf16" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif precision == "fp32":
            dtype = torch.float32
        else:
            dtype = torch.float16

        pipe = pipe_cls.from_pretrained(str(local_snap), torch_dtype=dtype, local_files_only=True)

        offload_mode = (cpu_offload or "sequential").lower()
        offload_label = "CPU only"
        if has_cuda:
            if offload_mode == "sequential" and hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                offload_label = "Sequential CPU Offload (Low VRAM)"
            elif offload_mode == "model" and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                offload_label = "Model CPU Offload"
            elif offload_mode == "none":
                pipe = pipe.to("cuda")
                offload_label = "Full CUDA GPU"
            elif hasattr(pipe, "enable_sequential_cpu_offload"):
                pipe.enable_sequential_cpu_offload()
                offload_label = "Sequential CPU Offload (Auto-safe)"

        if hasattr(pipe, "enable_attention_slicing"):
            try:
                pipe.enable_attention_slicing()
            except Exception:
                pass
        if vae_tiling and hasattr(pipe, "vae"):
            if hasattr(pipe.vae, "enable_tiling"):
                try:
                    pipe.vae.enable_tiling()
                except Exception:
                    pass
            if hasattr(pipe.vae, "enable_slicing"):
                try:
                    pipe.vae.enable_slicing()
                except Exception:
                    pass

        self._pipe = pipe
        self._pipe_key = key
        self._offload_mode = offload_label
        return pipe, offload_label

    def _export_frames_to_mp4(self, frames: List[Any], out_path: Path, fps: int) -> None:
        """Export PIL frames or numpy arrays to H.264 MP4 using ffmpeg or diffusers export_to_video."""
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg = None

        if ffmpeg:
            from PIL import Image
            import numpy as np

            with tempfile.TemporaryDirectory(prefix="ollamaps_vout_") as tmp_dir:
                for idx, frm in enumerate(frames):
                    if not isinstance(frm, Image.Image):
                        arr = frm
                        if hasattr(arr, "numpy"):
                            arr = arr.numpy()
                        if arr.dtype != np.uint8:
                            arr = (np.clip(arr, 0.0, 1.0) * 255).astype(np.uint8)
                        frm = Image.fromarray(arr)
                    frm.save(Path(tmp_dir) / f"f_{idx:05d}.png")
                cmd = [
                    ffmpeg,
                    "-y",
                    "-framerate",
                    str(max(1, fps)),
                    "-i",
                    str(Path(tmp_dir) / "f_%05d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(out_path),
                ]
                res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
                if res.returncode == 0 and out_path.exists():
                    return

        from diffusers.utils import export_to_video

        export_to_video(frames, str(out_path), fps=fps)

    def generate(
        self,
        prompt: str,
        model_id: Optional[str] = None,
        mode: str = "text-to-video",
        negative_prompt: str = "",
        resolution: str = "480x272",
        fps: int = 16,
        duration_sec: float = 1.5,
        num_frames: Optional[int] = None,
        steps: int = 15,
        guidance_scale: float = 5.0,
        seed: int = -1,
        precision: str = "fp16",
        cpu_offload: str = "sequential",
        vae_tiling: bool = True,
        reference_image_path: Optional[str] = None,
        reference_image_data_url: Optional[str] = None,
        reference_video_path: Optional[str] = None,
        strength: float = 0.7,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            return {"ok": False, "error": "Prompt cannot be empty."}

        vid_cfg = self.settings.get("video") or {}
        target_model = (model_id or vid_cfg.get("default_model") or "").strip()
        if not target_model:
            return {"ok": False, "error": "No video model selected."}

        try:
            w_s, h_s = (resolution or "480x272").lower().split("x", 1)
            width = max(128, (int(w_s.strip()) // 16) * 16)
            height = max(128, (int(h_s.strip()) // 16) * 16)
        except Exception:
            width, height = 480, 272

        eff_fps = max(4, min(60, int(fps)))
        eff_frames = int(num_frames) if num_frames else max(5, round(eff_fps * float(duration_sec)) + 1)

        ref_image = None
        ref_video_frames = None
        if mode == "image-to-video" or (reference_image_path or reference_image_data_url):
            img_res = self.refs.load_image_reference(
                file_path=reference_image_path,
                data_url=reference_image_data_url,
                target_size=(width, height),
            )
            if not img_res.get("ok"):
                return img_res
            ref_image = img_res["image"]
            if mode == "text-to-video":
                mode = "image-to-video"

        if mode == "video-to-video" or reference_video_path:
            if not reference_video_path:
                return {"ok": False, "error": "Video-to-Video mode requires a reference video file."}
            v_res = self.refs.load_video_frames(reference_video_path, max_frames=eff_frames, target_size=(width, height))
            if not v_res.get("ok"):
                return v_res
            ref_video_frames = v_res["frames"]
            mode = "video-to-video"

        try:
            import torch

            if progress_cb:
                progress_cb({"stage": "loading_pipeline", "progress": 5, "message": f"Loading {target_model}..."})

            with self._lock:
                pipe, offload_mode = self._load_pipeline(target_model, mode, precision, cpu_offload, vae_tiling)
                sig_params = set(inspect.signature(pipe.__call__).parameters.keys())

                gen_kwargs: Dict[str, Any] = {"prompt": clean_prompt}
                if "negative_prompt" in sig_params and negative_prompt.strip():
                    gen_kwargs["negative_prompt"] = negative_prompt.strip()
                if "width" in sig_params and "height" in sig_params:
                    gen_kwargs["width"] = width
                    gen_kwargs["height"] = height
                if "num_frames" in sig_params:
                    gen_kwargs["num_frames"] = eff_frames
                if "frame_rate" in sig_params:
                    gen_kwargs["frame_rate"] = eff_fps
                if "num_inference_steps" in sig_params:
                    gen_kwargs["num_inference_steps"] = max(1, int(steps))
                if "guidance_scale" in sig_params:
                    gen_kwargs["guidance_scale"] = float(guidance_scale)
                if ref_image is not None and "image" in sig_params:
                    gen_kwargs["image"] = ref_image
                if ref_video_frames is not None:
                    if "video" in sig_params:
                        gen_kwargs["video"] = ref_video_frames
                    if "strength" in sig_params:
                        gen_kwargs["strength"] = float(strength)

                used_seed = seed if seed >= 0 else int(time.time() * 1000) % (2 ** 31)
                if "generator" in sig_params:
                    gen_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(used_seed)

                if "callback_on_step_end" in sig_params and progress_cb:
                    total_s = max(1, int(steps))

                    def _step_cb(_pipe, step_idx, _t, cb_kwargs):
                        if cancel_check and cancel_check():
                            raise InterruptedError("Video generation cancelled.")
                        pct = min(92, int(((step_idx + 1) / total_s) * 80) + 10)
                        progress_cb(
                            {
                                "stage": "denoising",
                                "step": step_idx + 1,
                                "total_steps": total_s,
                                "progress": pct,
                                "message": f"Denoising frame latents ({step_idx + 1}/{total_s})",
                            }
                        )
                        return cb_kwargs

                    gen_kwargs["callback_on_step_end"] = _step_cb

                t0 = time.time()
                out = pipe(**gen_kwargs)
                frames = out.frames[0]

                if progress_cb:
                    progress_cb({"stage": "encoding", "progress": 95, "message": "Encoding MP4 video..."})

                out_dir = Path(self.settings.get("storage", "video_output_dir"))
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                slug = "".join(c if c.isalnum() else "_" for c in clean_prompt[:24]).strip("_") or "video"
                out_path = out_dir / f"{ts}_{slug}.mp4"
                self._export_frames_to_mp4(frames, out_path, fps=eff_fps)
                elapsed = round(time.time() - t0, 2)

                entry = {
                    "id": str(uuid.uuid4()),
                    "path": str(out_path),
                    "filename": out_path.name,
                    "prompt": clean_prompt,
                    "model": target_model,
                    "mode": mode,
                    "width": width,
                    "height": height,
                    "fps": eff_fps,
                    "num_frames": len(frames),
                    "steps": steps,
                    "seed": used_seed,
                    "offload_mode": offload_mode,
                    "elapsed_sec": elapsed,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._append_history(entry)
                return {
                    "ok": True,
                    "output": entry,
                    "offload_mode": offload_mode,
                    "gpu_snapshot": self.hardware.get_gpu_info(),
                }
        except InterruptedError as exc:
            return {"ok": False, "cancelled": True, "error": str(exc)}
        except Exception as exc:
            self.unload()
            return {"ok": False, "error": f"Video generation error: {exc}"}
