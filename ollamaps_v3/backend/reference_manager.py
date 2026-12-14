"""Reference validation and loading for Text, Image, and Video workflows."""

from __future__ import annotations

import base64
import io
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image


TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".py", ".js", ".ts", ".html", ".css", ".log"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


class ReferenceManager:
    """Validates and decodes text, image, and video references for real pipeline consumption."""

    MAX_TEXT_CHARS = 24000

    def read_text_reference(self, file_path: Optional[str] = None, raw_text: Optional[str] = None) -> Dict[str, Any]:
        if raw_text and raw_text.strip():
            txt = raw_text.strip()[: self.MAX_TEXT_CHARS]
            return {"ok": True, "source": "inline", "content": txt, "chars": len(txt)}
        if not file_path:
            return {"ok": False, "error": "No text reference provided."}

        p = Path(file_path)
        if not p.exists() or not p.is_file():
            return {"ok": False, "error": f"File not found: {file_path}"}
        if p.suffix.lower() not in TEXT_EXTENSIONS:
            return {"ok": False, "error": f"Unsupported text reference extension: {p.suffix}"}
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")[: self.MAX_TEXT_CHARS]
            return {"ok": True, "source": str(p), "name": p.name, "content": txt, "chars": len(txt)}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def load_image_reference(
        self,
        file_path: Optional[str] = None,
        data_url: Optional[str] = None,
        target_size: Optional[tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        try:
            if data_url and data_url.startswith("data:image"):
                header, b64 = data_url.split(",", 1)
                raw = base64.b64decode(b64)
                img = Image.open(io.BytesIO(raw)).convert("RGB")
                source = "uploaded-image"
            elif file_path:
                p = Path(file_path)
                if not p.exists() or not p.is_file():
                    return {"ok": False, "error": f"Reference image not found: {file_path}"}
                img = Image.open(p).convert("RGB")
                source = str(p)
            else:
                return {"ok": False, "error": "No reference image provided."}

            if target_size:
                img = img.resize(target_size, Image.Resampling.LANCZOS)

            return {
                "ok": True,
                "source": source,
                "width": img.width,
                "height": img.height,
                "image": img,
            }
        except Exception as exc:
            return {"ok": False, "error": f"Invalid reference image: {exc}"}

    def image_to_base64(self, file_path: Optional[str] = None, data_url: Optional[str] = None) -> Optional[str]:
        if data_url and "," in data_url:
            return data_url.split(",", 1)[1]
        if file_path and Path(file_path).exists():
            return base64.b64encode(Path(file_path).read_bytes()).decode("ascii")
        return None

    def _find_ffmpeg(self) -> Optional[str]:
        exe = shutil.which("ffmpeg")
        if exe:
            return exe
        try:
            import imageio_ffmpeg

            return imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return None

    def load_video_frames(
        self,
        file_path: str,
        max_frames: int = 25,
        target_size: Optional[tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Extract ordered RGB PIL frames from a reference video using ffmpeg."""
        p = Path(file_path)
        if not p.exists() or not p.is_file():
            return {"ok": False, "error": f"Reference video not found: {file_path}"}
        if p.suffix.lower() not in VIDEO_EXTENSIONS:
            return {"ok": False, "error": f"Unsupported video format: {p.suffix}"}

        ffmpeg_exe = self._find_ffmpeg()
        if not ffmpeg_exe:
            return {"ok": False, "error": "FFmpeg was not found; cannot decode reference video frames."}

        with tempfile.TemporaryDirectory(prefix="ollamaps_vref_") as tmp_dir:
            out_pattern = str(Path(tmp_dir) / "frame_%04d.png")
            vf_filters = []
            if target_size:
                vf_filters.append(f"scale={target_size[0]}:{target_size[1]}")
            cmd = [ffmpeg_exe, "-y", "-i", str(p)]
            if vf_filters:
                cmd.extend(["-vf", ",".join(vf_filters)])
            cmd.extend(["-vframes", str(max(1, max_frames)), out_pattern])

            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode != 0:
                return {"ok": False, "error": f"FFmpeg frame extraction failed: {res.stderr[-300:]}"}

            frame_paths = sorted(Path(tmp_dir).glob("frame_*.png"))
            if not frame_paths:
                return {"ok": False, "error": "No frames could be extracted from reference video."}
            frames: List[Image.Image] = [Image.open(fp).convert("RGB") for fp in frame_paths]
            return {
                "ok": True,
                "source": str(p),
                "frame_count": len(frames),
                "width": frames[0].width,
                "height": frames[0].height,
                "frames": frames,
            }
