# Ollamaps V3 — V2 Audit, Design System & V3 Development Plan

## 1. V2 Initial Project Audit

### 1.1 Repository & Environment Inventory
- **V2 Source**: Single monolithic file `app.py` (1,310 lines, 59,348 bytes) implementing CLI/TUI + `OllamaManager` + `InteractiveCLI`.
- **No frontend files, no tests, no `pyproject.toml`, no `ollamaps` binary wrapper on PATH** (though `C:\Users\computer\Documents\ollamaps` is in `PATH`).
- **Existing User Data (Protected)**:
  - `C:\Users\computer\.ollama\models` (~22 GB across `blobs/`, `manifests/`, `manifests-v2/`, `metadata/`)
  - `C:\Users\computer\.ollamaps\quarantine` (quarantined model manifests)
  - `C:\Users\computer\.ollamaps\generated_images` (7 generated PNGs)
  - `C:\Users\computer\.cache\huggingface\hub` (`stabilityai/sdxl-turbo`, `briaai/Fibo-lite`, `sentence-transformers/all-MiniLM-L6-v2`)
- **System Hardware & Software**:
  - OS: Windows
  - Python: 3.12.10
  - GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU (6,144 MiB VRAM)
  - System RAM: 23.69 GiB (~25.4 GB)
  - C: Drive Free Space: ~17.0 GiB (18.25 GB) — *critical storage constraint*
  - Installed key packages: `pywebview 6.2.1`, `torch 2.15.0+cu134` (CUDA available), `diffusers 0.43.0`, `transformers 5.23.0`, `accelerate 1.15.0`, `huggingface_hub 2.4.0`, `ollama 0.6.3`, `psutil 7.2.2`, `imageio-ffmpeg 0.8.1`, `pillow 13.0.0`, `safetensors 0.8.0`.
  - Installed external tools detected on system: `ollama`, `ffmpeg`, `npm`, `cline`, `copilot`.

### 1.2 V2 Feature Inventory & Disposition
| V2 Feature / Component | Location in `app.py` | Status | V3 Disposition & Notes |
|---|---|---|---|
| `OllamaManager` model discovery (`get_all_models`) | `app.py:193-254` | **Refactor** | Works for `manifests/` & `quarantine/`, but `_detect_manifests_dir()` prefers `manifests/` over `manifests-v2/`, missing newer Ollama v2 manifests. Must check `manifests-v2` first and inspect both. |
| Useful / Useless quarantine (`make_useless`, `make_useful`) | `app.py:256-308` | **Improve** | Preserve quarantine path `~/.ollamaps/quarantine` for backward compatibility; fix `manifests-v2` lookup and Windows UTF-8 subprocess encoding. |
| Server health check (`check_server_status`) | `app.py:310-317` | **Improve** | Normalize `OLLAMA_HOST` values lacking `http://` (e.g. `0.0.0.0:11434` -> `http://127.0.0.1:11434`). |
| HF GGUF pull (`pull_from_huggingface`) | `app.py:319-346` | **Improve** | Preserve `hf.co/<repo>` pull + alias; add pre-download storage check and streaming progress for GUI. |
| Instruction editor (`get_model_system_prompt`, `update_model_instructions`) | `app.py:348-415` | **Improve** | Preserve Modelfile `SYSTEM` update; fix `subprocess.run(..., encoding="utf-8", errors="replace")` for Windows. |
| Terminal Ollama chat (`run_ollama_chat`) | `app.py:417-428` | **Preserve** | Keep for CLI `ollamaps run <model>`. |
| HF Image repo validator (`check_hf_image_repo`) | `app.py:432-460` | **Refactor** | Replace with full HF model metadata & capability inspector supporting T2I, I2I, T2V, I2V, V2V, size estimation, and `HF_TOKEN`. |
| LLM prompt enhancer (`enhance_prompt_with_ollama`) | `app.py:462-491` | **Improve** | Preserve real Ollama LLM enhancement; extend for video prompts, editable drafts, original restore, and disable toggle. |
| `_calculate_device_split_info` | `app.py:493-517` | **Replace** | Bug: counts module keys instead of memory bytes and falls back to fabricated `"%74 GPU / %26 CPU"`. Replace with real measured VRAM/RAM + actual offload mode reporting. |
| `_load_balanced_pipeline` | `app.py:519-570` | **Replace** | Bug: hardcodes `AutoPipelineForText2Image` and `"cpu": "64GiB"` (exceeds 24 GB RAM!). Replace with capability-aware loader supporting T2I/I2I/T2V/I2V/V2V, CPU/sequential offloading, VAE tiling/slicing, and OOM recovery. |
| `_ensure_diffusers_installed` | `app.py:572-589` | **Replace** | Bug: blocks with terminal `input()` and runs `pip install -U ... torch` which risks overwriting CUDA torch! Replace with non-destructive package probe + explicit confirmation. |
| Image generation loop (`run_hf_image_generation`) | `app.py:603-731` | **Refactor** | Extract reusable `ImageEngine` for both CLI and GUI while preserving CLI `/mode`, `/steps`, `/open`, `/bye`. |
| NPM SDK installer (`install_npm_sdk`, `menu_sdk_manager`) | `app.py:733-750, 1103-1146` | **Refactor** | Expand into modular `AppManager` covering all 14 required apps, real executable path detection, install/launch/copy commands, and non-blocking progress. |
| `InteractiveCLI` & CLI argument routing (`main`) | `app.py:753-1310` | **Improve** | Keep all V2 CLI commands (`list`, `run`, `hf`, `instruct`, `sdk`, `make useless/useful`, `--help`), add `--gui` flag and `ollamaps` entrypoint. |

---

## 2. Ollama Screenshot Design System Analysis

From the three reference screenshots:
- **Chrome & Surfaces**: Pure `#FFFFFF` main canvas, `#F9F9FA` left sidebar (`220px` collapsible) separated by a `1px solid #E4E4E7` hairline border.
- **Navigation**: Vertical icon + label items with `8px` radius, subtle `#ECECEF` active fill, crisp 16px Lucide outline SVGs. Strictly 4 primary tabs: `Apps`, `Chat`, `Video Studio`, `Settings`.
- **Apps**: Centered container (`max-width: 680px`), small uppercase section label (`APPS`), 2-column grid of `12px`-radius cards with `1px solid #E4E4E7` border, clean monochrome/brand SVG icon, status badge, install/launch/copy actions.
- **Chat**: Sidebar houses conversation history under time groups (`This week`, etc.) below the 4 nav tabs. Empty state centers a minimalist mark above a `#F4F4F5` rounded-2xl composer (`+` attachment, globe web-search toggle, model selector pill, circular send button). Active chats show clean markdown bubbles, copyable code blocks, and inline dynamic image/video enhancement & generation cards. Also includes a clean segmented switch (`Conversation` | `Image Studio`) in the Chat header so Image Generation Studio is immediately accessible without adding a 5th primary tab.
- **Settings**: Clean centered vertical layout (`max-width: 720px`) with categorized sections, 18px outline icons aligned to bold titles + muted descriptions, right-aligned pill switches, rounded path inputs with `Browse` buttons, segmented sliders (`4k`–`256k`), and `Reset to defaults`. Integrates Unified Model Manager, HF Model Hub, Image/Video model-aware settings, and Hardware Monitor cleanly.

---

## 3. V3 Architecture

```
ollamaps/
├── app.py                     # Backward-compatible CLI/GUI shim invoking ollamaps_v3
├── ollamaps.cmd               # Windows PATH launcher (`ollamaps --gui`, etc.)
├── pyproject.toml             # Console script `ollamaps = "ollamaps_v3.main:main"`
├── docs/
│   ├── V3_ARCHITECTURE_AND_PLAN.md
│   └── PROGRESS.md
├── ollamaps_v3/
│   ├── __init__.py
│   ├── main.py                # Unified CLI + `--gui` PyWebView launcher
│   ├── cli.py                 # Preserved & improved V2 InteractiveCLI & commands
│   ├── backend/
│   │   ├── __init__.py
│   │   ├── api.py             # Validated PyWebView JS API bridge + async job manager
│   │   ├── settings_manager.py# Persistent JSON config (~/.ollamaps/settings.json)
│   │   ├── hardware_monitor.py# Measured GPU VRAM (torch/nvidia-smi), RAM (psutil), disk
│   │   ├── storage_manager.py # Disk space checks, cache & model directory protection
│   │   ├── ollama_manager.py  # Ollama API/CLI, manifests & manifests-v2, Modelfile, streaming chat
│   │   ├── model_capabilities.py # Dynamic pipeline/signature/architecture capability detection
│   │   ├── hf_manager.py      # HF Hub search, metadata, download with progress/cancel/verify
│   │   ├── model_manager.py   # Unified registry across Ollama, HF GGUF, Image & Video models
│   │   ├── prompt_enhancement.py # Real LLM prompt enhancer + dynamic image/video intent detection
│   │   ├── reference_manager.py  # Text/document, image, and video reference validation & extraction
│   │   ├── image_engine.py    # Diffusers T2I/I2I/reference engine with 6GB VRAM safeguards
│   │   ├── video_engine.py    # Diffusers T2V/I2V/V2V engine (Wan 2.1, LTX-Video, etc.) + FFmpeg export
│   │   ├── web_search.py      # Real web search provider for Chat & Cloud toggle
│   │   └── app_manager.py     # Modular 14-app registry, detection, install, launch, copy cmd
│   └── frontend/
│       ├── index.html
│       └── assets/
│           ├── css/
│           │   ├── design-system.css
│           │   ├── layout.css
│           │   ├── components.css
│           │   └── tabs.css
│           └── js/
│               ├── icons.js
│               ├── api.js
│               ├── navigation.js
│               ├── apps.js
│               ├── chat.js
│               ├── image_studio.js
│               ├── video_studio.js
│               ├── model_hub.js
│               ├── settings.js
│               └── app.js
└── tests/
    ├── test_backend_core.py
    ├── test_capabilities_and_apps.py
    ├── test_ollama_and_chat.py
    └── test_gui_and_generation.py
```

---

## 4. Risk Analysis (6 GB VRAM / 24 GB RAM / ~17 GB Free Disk / Windows)
1. **Disk Space (~17 GB free on C:)**:
   - **Risk**: Downloading a large HF video or FLUX model (10–24 GB) could fill C: and crash Windows or corrupt caches.
   - **Mitigation**: `StorageManager` queries exact repo file sizes via Hugging Face API before downloading, adds temporary staging overhead estimate, compares against `shutil.disk_usage`, warns/blocks if insufficient, and requires explicit user confirmation for downloads >= 1 GB. Never touches existing `~/.ollama/models` or `Documents`.
2. **6 GB GPU VRAM (RTX 3050 Laptop)**:
   - **Risk**: `Wan 2.1 1.3B` (with UMT5-XXL text encoder) and `LTX-Video 2B` (with T5-XXL) exceed 6 GB VRAM in naive `to("cuda")` fp16 mode, causing CUDA OOM.
   - **Mitigation**: Default to `enable_sequential_cpu_offload()` (or `enable_model_cpu_offload()` when budget permits), `fp16`/`bf16`, `vae.enable_tiling()`, `vae.enable_slicing()`, `enable_attention_slicing()`, `gc.collect()` + `torch.cuda.empty_cache()` between runs, and honest compatibility labeling ("Runs via sequential CPU offload — slower on 6 GB VRAM").
3. **24 GB System RAM**:
   - **Risk**: Hardcoded `"cpu": "64GiB"` or loading multiple pipelines simultaneously causes Windows pagefile thrashing or process termination.
   - **Mitigation**: Never keep both an Image and Video pipeline resident in memory simultaneously; unload active pipeline before loading another; cap `max_memory` CPU budget dynamically below available RAM (`psutil.virtual_memory().available`).
4. **PyWebView / Windows Threading & Local Media**:
   - **Risk**: Blocking the PyWebView main thread freezes the window; serving local generated PNG/MP4 files via `file://` may be restricted in WebView2.
   - **Mitigation**: All long-running tasks run in background threads with job IDs & polled/pushed progress events; a lightweight local `127.0.0.1` media/API helper or base64/localhost asset server serves generated images and MP4 videos reliably to `<img>` and `<video>` inside WebView2.
5. **PyTorch/CUDA Integrity**:
   - **Risk**: Reinstalling `torch` via pip breaks `2.15.0+cu134`.
   - **Mitigation**: Never auto-run `pip install -U torch`; inspect existing packages non-destructively.

---

## 5. Phased Implementation Plan
- **Phase 4 (Backend Core)**: `settings_manager`, `hardware_monitor`, `storage_manager`, `ollama_manager` (v1+v2 manifests, streaming chat, network host normalization), `app_manager` (14 apps), `web_search`, `model_capabilities`, `hf_manager`, `model_manager`, `prompt_enhancement`, `reference_manager`, `image_engine`, `video_engine`.
- **Phase 5 (PyWebView Bridge & CLI)**: `api.py` (strict input validation, background job queue, local media server), `main.py`, `cli.py`, `pyproject.toml`, `ollamaps.cmd`.
- **Phase 6 (Frontend GUI)**: Design system CSS + Lucide SVG icon set + all 4 primary tabs (`Apps`, `Chat` + Image Studio sub-view, `Video Studio`, `Settings` + Model Manager + HF Hub + Hardware Monitor).
- **Phase 7 (Verification & Testing)**: Unit/integration tests for backend, HF metadata, capabilities, app detection, PyWebView headless/live launch + screenshots of every tab, real image generation test (with cached `sdxl-turbo`), real prompt enhancement test via Ollama, and documented video pipeline verification.
