"""Dynamic image/video/3D intent detection and real LLM-based prompt enhancement."""

from __future__ import annotations

import json
import re
import urllib.request
from typing import Any, Dict, List, Optional


IMAGE_INTENT_PATTERNS = [
    r"\b(generate|create|draw|paint|sketch|render|make|design|illustrate)\b.{0,40}\b(image|picture|photo|illustration|artwork|portrait|wallpaper|logo|poster|icon|scene)\b",
    r"\b(text[- ]to[- ]image|t2i|txt2img|img2img)\b",
    r"\b(resim|görsel|fotoğraf|çiz|çizim|tablo|portre)\b.{0,30}\b(üret|oluştur|yap|çiz)\b",
    r"^(draw|paint|illustrate|render)\s+",
]

VIDEO_INTENT_PATTERNS = [
    r"\b(generate|create|make|render|animate)\b.{0,40}\b(video|clip|animation|movie|footage|reel|timelapse)\b",
    r"\b(text[- ]to[- ]video|image[- ]to[- ]video|video[- ]to[- ]video|t2v|i2v|v2v)\b",
    r"\b(video|animasyon|klip)\b.{0,30}\b(üret|oluştur|yap)\b",
]

MODEL3D_INTENT_PATTERNS = [
    r"\b(generate|create|make|render|build|sculpt|model)\b.{0,40}\b(3d\s*model|3d\s*mesh|mesh|glb|gltf|obj|3d\s*object|3d\s*asset)\b",
    r"\b(text[- ]to[- ]3d|image[- ]to[- ]3d|reference[- ]to[- ]3d|t23d|i23d)\b",
    r"\b(3d\s*model|3 boyutlu|üç boyutlu)\b.{0,30}\b(üret|oluştur|yap|çıkar)\b",
]


def detect_generation_intent(text: str) -> str:
    """Detect whether a chat message requests '3d', 'video', 'image', or standard 'chat'."""
    clean = (text or "").strip().lower()
    if not clean:
        return "chat"

    for pat in MODEL3D_INTENT_PATTERNS:
        if re.search(pat, clean, flags=re.IGNORECASE):
            return "3d"
    for pat in VIDEO_INTENT_PATTERNS:
        if re.search(pat, clean, flags=re.IGNORECASE):
            return "video"
    for pat in IMAGE_INTENT_PATTERNS:
        if re.search(pat, clean, flags=re.IGNORECASE):
            return "image"
    return "chat"


class PromptEnhancer:
    """Uses an active Ollama LLM to enhance image, video, and 3D generation prompts."""

    def __init__(self, ollama_manager):
        self.ollama = ollama_manager

    def enhance(
        self,
        raw_prompt: str,
        model_name: str,
        target: str = "image",
        text_references: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        clean = (raw_prompt or "").strip()
        if not clean:
            return {"ok": False, "error": "Prompt cannot be empty.", "original_prompt": raw_prompt}
        if not model_name:
            return {
                "ok": False,
                "error": "No Ollama LLM selected for prompt enhancement.",
                "original_prompt": clean,
                "enhanced_prompt": clean,
            }

        if target == "video":
            sys_prompt = (
                "You are an expert AI video generation prompt engineer (for Wan 2.1, LTX-Video, and CogVideoX). "
                "Expand the user's idea into a vivid, coherent English video prompt describing subject action, "
                "temporal motion, camera movement, lighting, atmosphere, and visual style. "
                "Keep it concise (2-4 sentences). Output ONLY the enhanced prompt text without quotes or markdown."
            )
        elif target == "3d":
            sys_prompt = (
                "You are an expert AI 3D asset and concept prompt engineer (for FLUX.2 Klein 4B intermediate views and TripoSR/Hunyuan3D mesh reconstruction). "
                "Expand the user's idea into a clear English prompt for a single, well-centered 3D object/asset on a clean neutral studio background, "
                "describing silhouette, proportions, surface materials, PBR textures, and even studio lighting so it reconstructs cleanly in 3D. "
                "Keep it concise (2-3 sentences). Output ONLY the enhanced prompt text without quotes, labels, or markdown."
            )
        else:
            sys_prompt = (
                "You are an expert AI image generation prompt engineer (for SDXL, FLUX, and Stable Diffusion). "
                "Expand the user's idea into a vivid, detailed English image prompt covering subject, composition, "
                "lighting, color palette, style, lens/camera framing, and fine details. "
                "Output ONLY the enhanced prompt text without quotes, labels, or markdown."
            )

        user_content = f"Original prompt: {clean}"
        if text_references:
            joined_refs = "\n---\n".join(r[:1500] for r in text_references if r.strip())
            if joined_refs:
                user_content += f"\n\nIncorporate relevant visual context from these references:\n{joined_refs}"

        payload = json.dumps(
            {
                "model": model_name,
                "system": sys_prompt,
                "prompt": user_content,
                "stream": False,
            }
        ).encode("utf-8")

        try:
            req = urllib.request.Request(
                f"{self.ollama.api_url}/api/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            enhanced = (data.get("response") or "").strip().strip('"').strip("'")
            if not enhanced:
                return {
                    "ok": False,
                    "error": "Enhancement model returned an empty response.",
                    "original_prompt": clean,
                    "enhanced_prompt": clean,
                    "model": model_name,
                }
            return {
                "ok": True,
                "original_prompt": clean,
                "enhanced_prompt": enhanced,
                "model": model_name,
                "target": target,
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": f"Prompt enhancement failed ({exc}).",
                "original_prompt": clean,
                "enhanced_prompt": clean,
                "model": model_name,
            }
