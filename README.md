# Ollamaps
## Not built for popularity. Built because it needed to exist.

Local AI Desktop Platform & CLI built around **Ollama**, **Hugging Face**, and **Diffusers** for chat, image, video, and 3D model generation.

---

## Features

* **Desktop GUI & CLI:** Native desktop application powered by PyWebView (`--gui`), paired with an interactive terminal menu and full CLI.
* **Chat & Agents:** Local LLM chat via Ollama with custom `SYSTEM` prompt editing, prompt enhancement, web search integration, and agent execution.
* **Image Studio:** Local text-to-image generation using Hugging Face & Diffusers models with reference image support.
* **Video Studio:** Local AI video generation pipelines.
* **3D Model Studio:** Image-to-3D generation supporting `stabilityai/stable-fast-3d` (SF3D) and `openai/shap-e-img2img`.
* **Model Hub & Quarantine:** Pull Hugging Face GGUF models directly into Ollama, inspect model capabilities, and quarantine/restore models (`make useless` / `make useful`).
* **Apps / SDK Manager:** Manage local AI apps and extensions from the GUI or CLI.
* **Hardware & Storage Monitoring:** Real-time system resource tracking and local storage management.

---

## Requirements

* **Python** `>= 3.10`
* **[Ollama](https://www.google.com/search?q=https%3A%2F%2Follama.com%2F)** installed and running locally
* Python dependencies (`requirements.txt`):
  * `pywebview>=5.0`
  * `psutil>=5.9`
  * `pillow>=10.0`
  * `beautifulsoup4>=4.12`

> **Optional (3D Studio — Stable Fast 3D on Windows):**\
> Running `stabilityai/stable-fast-3d` requires **Git** and **Visual Studio 2022 (C++ Desktop Development / Build Tools)** to compile `texture_baker` and `uv_unwrapper`.

---

## Installation

```bash
git clone https://github.com/oguztaser/ollamaps.git
cd ollamaps
pip install -r requirements.txt
```

Or install as a package:

```bash
pip install -e .
```

### Optional: Stable Fast 3D (SF3D) Runtime (Windows)

To set up the Stable Fast 3D runtime under `%USERPROFILE%\.ollamaps\runtimes\stable-fast-3d`:

```bat
install_sf3d_runtime.bat
```

---

## Usage

### Launch Desktop App (GUI)

```bash
python app.py --gui
```

Or if installed as a package:

```bash
ollamaps --gui
```

### CLI Commands

| Command | Description |
| --- | --- |
| `ollamaps` | Launch the interactive terminal menu |
| `ollamaps --gui` | Launch the PyWebView desktop application |
| `ollamaps run <model>` | Start an Ollama chat session in the terminal |
| `ollamaps run <owner/repo> [--advanced]` | Run Hugging Face image generation in the terminal |
| `ollamaps hf <repo> [alias]` | Pull a Hugging Face GGUF model into Ollama |
| `ollamaps instruct <model>` | Edit a model's `SYSTEM` instructions |
| `ollamaps sdk` | Open the CLI SDK / Apps manager |
| `ollamaps make useless <model>` | Quarantine an Ollama model |
| `ollamaps make useful <model>` | Restore a quarantined Ollama model |
| `ollamaps list` | List active and quarantined models |
| `ollamaps --help` | Show CLI help |

*(You can replace `ollamaps` with `python app.py` if running directly from source.)*

---

## Project Structure

```text
ollamaps/
├── app.py                      # Compatibility entrypoint (GUI & CLI)
├── ollamaps.cmd                # Windows CLI launcher
├── install_sf3d_runtime.bat    # Windows SF3D runtime installer
├── pyproject.toml              # Package metadata & dependencies
├── requirements.txt            # Core Python dependencies
├── welcome.html                # Interactive welcome guide
├── docs/                       # Architecture & progress documentation
└── ollamaps_v3/
    ├── main.py                 # Unified GUI & CLI entrypoint
    ├── cli.py                  # Interactive terminal UI & CLI handlers
    ├── backend/                # Ollama, HF, image/video/3D engines, API & monitors
    └── frontend/               # Desktop UI (HTML/CSS/JS)
```

---

## License

This project is licensed under the MIT License.
