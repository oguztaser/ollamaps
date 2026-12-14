"""3D Model Generation Engine (Text-to-3D via Image Model, Image-to-3D, Reference-to-3D)."""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import subprocess
import sys
import threading
from types import SimpleNamespace
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from ollamaps_v3.backend.model_capabilities import inspect_diffusers_capabilities


def _import_custom_3d_module(module_name: str, extra_dir_names: tuple[str, ...]):
    """Import a custom 3D runtime module, checking common local runtime folders if needed."""
    try:
        return importlib.import_module(module_name)
    except ImportError:
        candidates = []
        app_root = Path(__file__).resolve().parents[2]
        home_runtimes = Path.home() / ".ollamaps" / "runtimes"
        for base in (app_root, app_root / "third_party", home_runtimes):
            for name in extra_dir_names:
                cand = base / name
                if cand.is_dir():
                    candidates.append(str(cand))
        for cand_str in candidates:
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
        return importlib.import_module(module_name)


def _bootstrap_sf3d_runtime(progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None):
    """Ensure sf3d runtime is available, cloning and installing into ~/.ollamaps/runtimes/stable-fast-3d if needed."""
    try:
        return _import_custom_3d_module("sf3d.system", ("stable-fast-3d", "sf3d"))
    except ImportError:
        pass

    runtime_dir = Path.home() / ".ollamaps" / "runtimes" / "stable-fast-3d"
    runtime_dir.parent.mkdir(parents=True, exist_ok=True)

    if not (runtime_dir / "sf3d" / "system.py").exists():
        if progress_cb:
            progress_cb({
                "stage": "installing_runtime",
                "progress": 52,
                "message": "Downloading Stable Fast 3D (sf3d) runtime...",
            })
        if runtime_dir.exists():
            # Incomplete directory; pull or clean up
            res = subprocess.run(
                ["git", "-C", str(runtime_dir), "pull", "--ff-only"],
                capture_output=True,
                text=True,
                timeout=180,
            )
        else:
            res = subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/Stability-AI/stable-fast-3d.git", str(runtime_dir)],
                capture_output=True,
                text=True,
                timeout=300,
            )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[-400:]
            raise RuntimeError(f"git clone failed: {detail or 'git not found'}")

    req_file = runtime_dir / "requirements.txt"
    if req_file.exists():
        if progress_cb:
            progress_cb({
                "stage": "installing_runtime",
                "progress": 56,
                "message": "Installing Stable Fast 3D (sf3d) dependencies (this may take a few minutes)...",
            })
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "setuptools>=77.0.3", "wheel", "ninja", "cmake", "pybind11", "scikit-build-core"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        res = subprocess.run(
            [sys.executable, "-m", "pip", "install", "--no-build-isolation", "-r", str(req_file)],
            cwd=str(runtime_dir),
            capture_output=True,
            text=True,
            timeout=900,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip()[-500:]
            raise RuntimeError(f"pip install failed: {detail}")

    if str(runtime_dir) not in sys.path:
        sys.path.insert(0, str(runtime_dir))
    return importlib.import_module("sf3d.system")


class _SF3DPipelineWrapper:
    """Adapter exposing Stability AI's SF3D model with a Diffusers-like __call__ interface."""

    def __init__(self, model: Any, device: str, dtype: Any):
        self.model = model
        self.device = device
        self.dtype = dtype

    def __call__(
        self,
        image: Any = None,
        images: Optional[List[Any]] = None,
        bake_resolution: int = 1024,
        remesh: str = "none",
        vertex_count: int = -1,
        **kwargs,
    ):
        import torch
        from contextlib import nullcontext

        pil_img = image or (images[0] if images else None)
        if pil_img is None:
            raise ValueError("SF3D requires an input image.")
        if getattr(pil_img, "mode", "") != "RGBA":
            pil_img = pil_img.convert("RGBA")

        try:
            sf3d_utils = importlib.import_module("sf3d.utils")
            if hasattr(sf3d_utils, "resize_foreground"):
                pil_img = sf3d_utils.resize_foreground(pil_img, 0.85)
        except Exception:
            pass

        use_autocast = str(self.device).startswith("cuda") and self.dtype in (torch.float16, torch.bfloat16)
        ctx = torch.autocast(device_type="cuda", dtype=self.dtype) if use_autocast else nullcontext()
        with torch.no_grad():
            with ctx:
                mesh, _ = self.model.run_image(
                    pil_img,
                    bake_resolution=int(bake_resolution),
                    remesh=remesh,
                    vertex_count=int(vertex_count),
                )
        return SimpleNamespace(images=[mesh], meshes=[mesh])


class _TripoSRPipelineWrapper:
    """Adapter exposing TripoSR (tsr) with a Diffusers-like __call__ interface."""

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = device

    def __call__(
        self,
        image: Any = None,
        images: Optional[List[Any]] = None,
        mc_resolution: int = 256,
        **kwargs,
    ):
        import torch

        pil_img = image or (images[0] if images else None)
        if pil_img is None:
            raise ValueError("TripoSR requires an input image.")
        with torch.no_grad():
            scene_codes = self.model([pil_img], device=self.device)
            meshes = self.model.extract_mesh(scene_codes, resolution=int(mc_resolution))
        return SimpleNamespace(images=list(meshes), meshes=list(meshes))



class Model3DEngine:
    """Runs Text-to-3D (two-stage with Image Model), Image-to-3D, and Reference-to-3D pipelines."""

    RECOMMENDED_3D_MODELS = [
        {
            "repo_id": "stabilityai/stable-fast-3d",
            "name": "Stable Fast 3D (SF3D)",
            "pipeline_class": "SF3D",
            "modes": ["text-to-3d", "image-to-3d", "reference-to-3d"],
            "notes": "Fast single-image 3D mesh with UV-unwrapping (uses config.yaml + model.safetensors; requires sf3d runtime).",
        },
        {
            "repo_id": "stabilityai/TripoSR",
            "name": "TripoSR",
            "pipeline_class": "TripoSR",
            "modes": ["text-to-3d", "image-to-3d", "reference-to-3d"],
            "notes": "Fast single-image 3D mesh reconstruction (~1.5 GB). Fits 6 GB VRAM cleanly.",
        },
        {
            "repo_id": "tencent/Hunyuan3D-2mini",
            "name": "Hunyuan3D-2mini",
            "pipeline_class": "Hunyuan3D",
            "modes": ["text-to-3d", "image-to-3d", "reference-to-3d"],
            "notes": "Lightweight 3D DiT supporting single and multi-view reference conditioning.",
        },
        {
            "repo_id": "sudo-ai/zero123plus-v1.2",
            "name": "Zero123++ v1.2",
            "pipeline_class": "Zero123PlusPipeline",
            "modes": ["image-to-3d", "reference-to-3d"],
            "notes": "Multi-view diffusion for reference-conditioned 3D asset generation.",
        },
        {
            "repo_id": "openai/shap-e-img2img",
            "name": "Shap-E Img2Img (Diffusers)",
            "pipeline_class": "ShapEImg2ImgPipeline",
            "modes": ["text-to-3d", "image-to-3d", "reference-to-3d"],
            "notes": "Native Diffusers Image-to-3D pipeline exporting PLY/OBJ/GLB meshes.",
        },
        {
            "repo_id": "openai/shap-e",
            "name": "Shap-E Text-to-3D (Diffusers)",
            "pipeline_class": "ShapEPipeline",
            "modes": ["text-to-3d"],
            "notes": "Native Diffusers Shap-E pipeline.",
        },
    ]

    RECOMMENDED_IMAGE_MODELS = [
        {
            "repo_id": "Comfy-Org/Flux-2-Klein-4B",
            "name": "FLUX.2 Klein 4B (Comfy-Org)",
            "notes": "Recommended visual model for Text-to-3D intermediate view generation.",
        },
        {
            "repo_id": "black-forest-labs/FLUX.2-klein-4B",
            "name": "FLUX.2 Klein 4B (Diffusers)",
            "notes": "Official Diffusers FLUX.2 Klein 4B model for Text-to-3D conditioning.",
        },
        {
            "repo_id": "stabilityai/sdxl-turbo",
            "name": "SDXL-Turbo",
            "notes": "Fast 4-step intermediate image generator (~6 GB VRAM friendly).",
        },
    ]

    def __init__(self, settings_manager, model_manager, reference_manager, hardware_monitor):
        self.settings = settings_manager
        self.models = model_manager
        self.refs = reference_manager
        self.hardware = hardware_monitor
        self.history_path = Path.home() / ".ollamaps" / "model3d_history.json"
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._pipe = None
        self._pipe_key: Optional[tuple[str, str, str, str]] = None
        self._offload_mode: str = "unloaded"
        self._image_engine_ref = None
        self._video_engine_ref = None

    def attach_image_engine(self, image_engine) -> None:
        self._image_engine_ref = image_engine

    def attach_video_engine(self, video_engine) -> None:
        self._video_engine_ref = video_engine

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

    def _select_pipeline_class(self, base_class_name: str, repo_or_path: str, mode: str):
        diffusers = importlib.import_module("diffusers")
        lower = repo_or_path.lower()
        if "shap-e" in lower or "shape" in base_class_name.lower():
            if mode in ("image-to-3d", "reference-to-3d", "text-to-3d") and hasattr(diffusers, "ShapEImg2ImgPipeline"):
                if "img2img" in lower or mode != "text-to-3d":
                    return diffusers.ShapEImg2ImgPipeline
            if hasattr(diffusers, "ShapEPipeline"):
                return diffusers.ShapEPipeline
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
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ):
        import torch

        if self._image_engine_ref is not None:
            self._image_engine_ref.unload()
        if self._video_engine_ref is not None:
            self._video_engine_ref.unload()

        local_snap = self.models.resolve_local_snapshot(repo_or_path)
        if not local_snap:
            raise FileNotFoundError(
                f"3D model '{repo_or_path}' is not downloaded locally. "
                "Download it via the Hugging Face Hub with disk-space confirmation first."
            )

        has_cuda = torch.cuda.is_available()
        if not has_cuda:
            dtype = torch.float32
        elif precision == "bf16" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
        elif precision == "fp32":
            dtype = torch.float32
        else:
            dtype = torch.float16

        repo_lower = repo_or_path.lower()
        has_config_yaml = (local_snap / "config.yaml").exists()
        has_model_index = (local_snap / "model_index.json").exists()
        is_sf3d = (
            "stable-fast-3d" in repo_lower
            or "sf3d" in repo_lower
            or (has_config_yaml and (local_snap / "model.safetensors").exists() and not has_model_index)
        )
        is_triposr = (
            "triposr" in repo_lower
            or (has_config_yaml and (local_snap / "model.ckpt").exists() and not has_model_index)
        )

        if is_sf3d:
            key = (str(local_snap), "_SF3DPipelineWrapper", precision, cpu_offload)
            if self._pipe is not None and self._pipe_key == key:
                return self._pipe, self._offload_mode
            self.unload()
            try:
                sf3d_sys = _bootstrap_sf3d_runtime(progress_cb=progress_cb)
                sf3d_cls = getattr(sf3d_sys, "SF3D")
            except Exception as exc:
                raise RuntimeError(
                    f"'{repo_or_path}' requires the Stable Fast 3D (sf3d) runtime and automatic setup could not complete ({exc}). "
                    "On Windows, ensure Git and Visual Studio 2022 C++ Build Tools are installed and run 'install_sf3d_runtime.bat', "
                    "or switch to a Diffusers-compatible 3D model such as 'openai/shap-e-img2img'."
                ) from exc

            device = "cuda" if has_cuda else "cpu"
            model = sf3d_cls.from_pretrained(
                str(local_snap),
                config_name="config.yaml",
                weight_name="model.safetensors",
            )
            if hasattr(model, "to"):
                model = model.to(device)
            if hasattr(model, "eval"):
                model.eval()
            pipe = _SF3DPipelineWrapper(model, device=device, dtype=dtype)
            offload_label = f"Custom SF3D Runtime ({device.upper()})"
            self._pipe = pipe
            self._pipe_key = key
            self._offload_mode = offload_label
            return pipe, offload_label

        if is_triposr:
            key = (str(local_snap), "_TripoSRPipelineWrapper", precision, cpu_offload)
            if self._pipe is not None and self._pipe_key == key:
                return self._pipe, self._offload_mode
            self.unload()
            try:
                tsr_sys = _import_custom_3d_module("tsr.system", ("TripoSR", "triposr"))
                tsr_cls = getattr(tsr_sys, "TSR")
            except Exception as exc:
                raise RuntimeError(
                    f"'{repo_or_path}' requires the TripoSR (tsr) runtime, which is not installed in this Python environment ({exc}). "
                    "Install it from https://github.com/VAST-AI-Research/TripoSR (or place it under ~/.ollamaps/runtimes/TripoSR), "
                    "or switch to a Diffusers-compatible 3D model such as 'openai/shap-e-img2img'."
                ) from exc

            device = "cuda" if has_cuda else "cpu"
            model = tsr_cls.from_pretrained(
                str(local_snap),
                config_name="config.yaml",
                weight_name="model.ckpt",
            )
            if hasattr(model, "renderer") and hasattr(model.renderer, "set_chunk_size"):
                model.renderer.set_chunk_size(8192)
            if hasattr(model, "to"):
                model = model.to(device)
            pipe = _TripoSRPipelineWrapper(model, device=device)
            offload_label = f"Custom TripoSR Runtime ({device.upper()})"
            self._pipe = pipe
            self._pipe_key = key
            self._offload_mode = offload_label
            return pipe, offload_label

        if not has_model_index:
            raise RuntimeError(
                f"'{repo_or_path}' does not include a Diffusers model_index.json pipeline config. "
                "Use a Diffusers-compatible 3D pipeline (e.g. openai/shap-e-img2img) or ensure custom model weights/runtime are installed."
            )

        caps = inspect_diffusers_capabilities(repo_or_path, local_snapshot_path=local_snap)
        pipe_cls = self._select_pipeline_class(caps.get("pipeline_class", ""), repo_or_path, mode)
        key = (str(local_snap), pipe_cls.__name__, precision, cpu_offload)
        if self._pipe is not None and self._pipe_key == key:
            return self._pipe, self._offload_mode

        self.unload()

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

        self._pipe = pipe
        self._pipe_key = key
        self._offload_mode = offload_label
        return pipe, offload_label

    def _export_mesh(self, mesh_obj: Any, out_path: Path, output_format: str) -> Path:
        """Export a generated mesh object to .glb, .obj, or .ply."""
        fmt = output_format.lower()
        if fmt not in ("glb", "obj", "ply"):
            fmt = "glb"

        if hasattr(mesh_obj, "export") and not hasattr(mesh_obj, "verts"):
            mesh_obj.export(str(out_path))
            return out_path

        try:
            from diffusers.utils import export_to_ply

            tmp_ply = out_path.with_suffix(".ply")
            export_to_ply(mesh_obj, str(tmp_ply))
            if fmt == "ply":
                return tmp_ply
            try:
                import trimesh

                loaded = trimesh.load(str(tmp_ply))
                loaded.export(str(out_path))
                if out_path != tmp_ply and tmp_ply.exists():
                    tmp_ply.unlink(missing_ok=True)
                return out_path
            except Exception:
                # Fallback to PLY if trimesh is unavailable for GLB/OBJ conversion
                return tmp_ply
        except Exception:
            if hasattr(mesh_obj, "export"):
                mesh_obj.export(str(out_path))
                return out_path
            raise RuntimeError("Could not export generated 3D mesh to disk.")

    def _prepare_reference_image(self, pil_img, remove_background: bool = True):
        if not remove_background:
            return pil_img
        try:
            import rembg

            return rembg.remove(pil_img)
        except Exception:
            return pil_img

    def generate(
        self,
        prompt: str = "",
        model_id: Optional[str] = None,
        image_model_id: Optional[str] = None,
        mode: str = "text-to-3d",
        negative_prompt: str = "",
        output_format: str = "glb",
        resolution: str = "512x512",
        mc_resolution: int = 256,
        steps: int = 30,
        guidance_scale: float = 7.5,
        seed: int = -1,
        precision: str = "fp16",
        cpu_offload: str = "sequential",
        remove_background: bool = True,
        reference_image_path: Optional[str] = None,
        reference_image_data_url: Optional[str] = None,
        reference_images: Optional[List[Dict[str, Any]]] = None,
        reference_text: str = "",
        reference_strength: float = 0.75,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        m3d_cfg = self.settings.get("model3d") or {}
        target_3d_model = (model_id or m3d_cfg.get("default_model") or "stabilityai/TripoSR").strip()
        target_img_model = (image_model_id or m3d_cfg.get("default_image_model") or "Comfy-Org/Flux-2-Klein-4B").strip()
        eff_mode = (mode or "text-to-3d").lower()
        if eff_mode not in ("text-to-3d", "image-to-3d", "reference-to-3d"):
            eff_mode = "text-to-3d"

        clean_prompt = (prompt or "").strip()
        clean_ref_text = (reference_text or "").strip()
        eff_format = (output_format or m3d_cfg.get("output_format") or "glb").lower()
        if eff_format not in ("glb", "obj", "ply"):
            eff_format = "glb"

        intermediate_image_info: Optional[Dict[str, Any]] = None
        loaded_ref_images: List[Any] = []

        # Stage 1: Resolve conditioning image(s)
        if eff_mode == "text-to-3d":
            if not clean_prompt:
                return {"ok": False, "error": "Prompt cannot be empty for Text-to-3D."}
            if self._image_engine_ref is None:
                return {"ok": False, "error": "Image Engine is not attached for Text-to-3D conditioning."}

            if progress_cb:
                progress_cb(
                    {
                        "stage": "generating_image",
                        "progress": 8,
                        "message": f"Step 1/2: Generating reference view with {target_img_model}...",
                    }
                )

            img_prompt = (
                f"{clean_prompt}, single centered object, clean neutral studio background, "
                "even studio lighting, crisp 3D geometry"
            )
            img_res = self._image_engine_ref.generate(
                prompt=img_prompt,
                model_id=target_img_model,
                mode="text-to-image",
                negative_prompt=negative_prompt,
                resolution=resolution or m3d_cfg.get("resolution", "512x512"),
                seed=seed,
                precision=precision,
                cpu_offload=cpu_offload,
                progress_cb=(
                    (lambda st: progress_cb(
                        {
                            "stage": "generating_image",
                            "progress": min(45, max(10, int(st.get("progress", 0) * 0.45))),
                            "message": f"Step 1/2 ({target_img_model}): {st.get('message', 'Generating image...')}",
                        }
                    ))
                    if progress_cb
                    else None
                ),
                cancel_check=cancel_check,
            )
            # Free image model VRAM before loading 3D model
            self._image_engine_ref.unload()

            if not img_res.get("ok"):
                return {
                    "ok": False,
                    "cancelled": bool(img_res.get("cancelled")),
                    "error": f"Intermediate image generation failed ({target_img_model}): {img_res.get('error', 'Unknown error')}",
                }

            out_img = (img_res.get("outputs") or [{}])[0]
            intermediate_image_info = out_img
            img_path = out_img.get("path")
            ref_loaded = self.refs.load_image_reference(file_path=img_path)
            if not ref_loaded.get("ok"):
                return ref_loaded
            loaded_ref_images.append(self._prepare_reference_image(ref_loaded["image"], remove_background))

            if progress_cb:
                progress_cb(
                    {
                        "stage": "image_generated",
                        "progress": 50,
                        "message": "Reference image ready. Loading 3D reconstruction pipeline...",
                        "intermediate_image": out_img,
                    }
                )

        elif eff_mode == "image-to-3d":
            ref_res = self.refs.load_image_reference(
                file_path=reference_image_path,
                data_url=reference_image_data_url,
            )
            if not ref_res.get("ok"):
                return ref_res
            loaded_ref_images.append(self._prepare_reference_image(ref_res["image"], remove_background))

        elif eff_mode == "reference-to-3d":
            ref_list = list(reference_images or [])
            if reference_image_path or reference_image_data_url:
                ref_list.insert(0, {"path": reference_image_path, "data_url": reference_image_data_url})
            for item in ref_list[:6]:
                if not isinstance(item, dict):
                    continue
                if item.get("path") or item.get("data_url"):
                    r = self.refs.load_image_reference(
                        file_path=item.get("path"),
                        data_url=item.get("data_url"),
                    )
                    if not r.get("ok"):
                        return r
                    loaded_ref_images.append(self._prepare_reference_image(r["image"], remove_background))

            if not loaded_ref_images and not clean_prompt and not clean_ref_text:
                return {
                    "ok": False,
                    "error": "Reference-to-3D requires at least one reference image or text reference.",
                }
            if not loaded_ref_images and (clean_prompt or clean_ref_text) and self._image_engine_ref is not None:
                # Synthesize initial reference view from reference text if no image provided
                combined = f"{clean_prompt} {clean_ref_text}".strip()
                img_res = self._image_engine_ref.generate(
                    prompt=combined,
                    model_id=target_img_model,
                    mode="text-to-image",
                    resolution=resolution or "512x512",
                    seed=seed,
                    precision=precision,
                    cpu_offload=cpu_offload,
                    cancel_check=cancel_check,
                )
                self._image_engine_ref.unload()
                if not img_res.get("ok"):
                    return img_res
                out_img = (img_res.get("outputs") or [{}])[0]
                intermediate_image_info = out_img
                r = self.refs.load_image_reference(file_path=out_img.get("path"))
                if r.get("ok"):
                    loaded_ref_images.append(self._prepare_reference_image(r["image"], remove_background))

        if cancel_check and cancel_check():
            return {"ok": False, "cancelled": True, "error": "3D generation cancelled."}

        # Stage 2: 3D Mesh Reconstruction / Generation
        try:
            import torch

            if progress_cb:
                progress_cb(
                    {
                        "stage": "loading_3d_pipeline",
                        "progress": 55,
                        "message": f"Loading 3D model {target_3d_model}...",
                    }
                )

            with self._lock:
                pipe, offload_mode = self._load_pipeline(
                    target_3d_model,
                    eff_mode,
                    precision,
                    cpu_offload,
                    progress_cb=progress_cb,
                )

                sig_params = set(inspect.signature(pipe).parameters.keys())
                gen_kwargs: Dict[str, Any] = {}

                if loaded_ref_images:
                    if "image" in sig_params:
                        gen_kwargs["image"] = loaded_ref_images[0]
                    if "images" in sig_params:
                        gen_kwargs["images"] = loaded_ref_images
                    if "reference_images" in sig_params:
                        gen_kwargs["reference_images"] = loaded_ref_images

                combined_prompt = " ".join(p for p in (clean_prompt, clean_ref_text) if p).strip()
                if "prompt" in sig_params and combined_prompt:
                    gen_kwargs["prompt"] = combined_prompt
                if "num_inference_steps" in sig_params:
                    gen_kwargs["num_inference_steps"] = max(1, int(steps))
                if "guidance_scale" in sig_params:
                    gen_kwargs["guidance_scale"] = max(0.0, float(guidance_scale))
                if "frame_size" in sig_params:
                    gen_kwargs["frame_size"] = min(256, max(64, int(mc_resolution)))
                if "output_type" in sig_params:
                    gen_kwargs["output_type"] = "mesh"
                if "strength" in sig_params and eff_mode == "reference-to-3d":
                    gen_kwargs["strength"] = max(0.1, min(1.0, float(reference_strength)))

                used_seed = int(seed) if int(seed) >= 0 else int(time.time() * 1000) % (2 ** 31)
                if "generator" in sig_params:
                    gen_kwargs["generator"] = torch.Generator(device="cpu").manual_seed(used_seed)

                if progress_cb:
                    progress_cb(
                        {
                            "stage": "generating_3d",
                            "progress": 72,
                            "message": f"Reconstructing 3D mesh with {target_3d_model}...",
                        }
                    )

                t0 = time.time()
                result = pipe(**gen_kwargs)
                elapsed = round(time.time() - t0, 2)

                meshes = getattr(result, "images", None) or getattr(result, "meshes", None)
                if not meshes:
                    raise RuntimeError("3D pipeline returned no mesh output.")

                out_dir = Path(self.settings.get("storage", "model3d_output_dir"))
                out_dir.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                slug_src = clean_prompt or clean_ref_text or "model3d"
                slug = "".join(c if c.isalnum() else "_" for c in slug_src[:28]).strip("_") or "model3d"
                raw_out = out_dir / f"{ts}_{slug}.{eff_format}"
                saved_path = self._export_mesh(meshes[0], raw_out, eff_format)

                entry = {
                    "id": str(uuid.uuid4()),
                    "path": str(saved_path),
                    "filename": saved_path.name,
                    "format": saved_path.suffix.lstrip(".").lower(),
                    "prompt": clean_prompt or clean_ref_text or "Image-to-3D",
                    "model": target_3d_model,
                    "image_model": target_img_model if eff_mode == "text-to-3d" else "",
                    "intermediate_image_path": (intermediate_image_info or {}).get("path", ""),
                    "mode": eff_mode,
                    "reference_count": len(loaded_ref_images),
                    "mc_resolution": int(mc_resolution),
                    "steps": int(steps),
                    "seed": used_seed,
                    "offload_mode": offload_mode,
                    "elapsed_sec": elapsed,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
                self._append_history(entry)
                return {
                    "ok": True,
                    "output": entry,
                    "intermediate_image": intermediate_image_info,
                    "offload_mode": offload_mode,
                    "gpu_snapshot": self.hardware.get_gpu_info(),
                }
        except InterruptedError as exc:
            return {"ok": False, "cancelled": True, "error": str(exc)}
        except Exception as exc:
            self.unload()
            return {"ok": False, "error": f"3D model generation error: {exc}"}
