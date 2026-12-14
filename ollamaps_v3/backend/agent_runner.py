"""Agent Mode runner for Ollamaps V3: integrates Google ADK (Agent Development Kit) with Ollama fallback."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


def is_google_adk_installed() -> bool:
    return importlib.util.find_spec("google.adk") is not None


def is_litellm_installed() -> bool:
    return importlib.util.find_spec("litellm") is not None


def should_auto_use_agent(prompt: str) -> bool:
    """Heuristic router for 'Otomatik / Auto' mode: picks Agent mode for multi-step / tool tasks."""
    low = (prompt or "").strip().lower()
    if len(low) < 8:
        return False
    agent_keywords = (
        "dosya", "klasör", "folder", "file", "araştır", "search", "web", "bul",
        "hesapla", "calculate", "sistem", "system", "disk", "gpu", "cpu", "ram",
        "çalıştır", "run", "execute", "oku", "read", "listele", "list",
        "analiz", "analyze", "planla", "plan", "adım adım", "step by step",
        "görev", "task", "agent", "oluştur", "create",
    )
    return any(k in low for k in agent_keywords)


class AgentRunner:
    """Executes Agent/Tasks mode via Google ADK (if installed) or native Ollama tool-calling."""

    def __init__(self, settings_manager, ollama_manager, web_search_provider, hardware_monitor):
        self.settings = settings_manager
        self.ollama = ollama_manager
        self.web_search = web_search_provider
        self.hardware = hardware_monitor

    def get_status(self) -> Dict[str, Any]:
        adk_ok = is_google_adk_installed()
        litellm_ok = is_litellm_installed()
        return {
            "ok": True,
            "google_adk_installed": adk_ok,
            "litellm_installed": litellm_ok,
            "engine": "google-adk" if (adk_ok and litellm_ok) else "ollama-builtin",
        }

    def install_google_adk(
        self,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Install Google's open-source Agent Development Kit (google-adk) + litellm via pip."""
        cmd = [sys.executable, "-m", "pip", "install", "-U", "google-adk", "litellm"]
        if progress_cb:
            progress_cb({"progress": 10, "message": "Installing google-adk & litellm..."})
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            lines: List[str] = []
            if proc.stdout:
                for raw in proc.stdout:
                    line = raw.strip()
                    if line:
                        lines.append(line)
                        if progress_cb:
                            progress_cb({"append_log": line, "message": line[:120], "progress": 55})
            rc = proc.wait()
            if rc != 0:
                return {"ok": False, "error": lines[-1] if lines else f"pip exited with code {rc}"}
            if progress_cb:
                progress_cb({"progress": 100, "message": "Google ADK installed successfully."})
            return {"ok": True, "message": "Google ADK (google-adk + litellm) installed."}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    # --- Safe local tools exposed to the Agent ---
    def _tool_web_search(self, query: str) -> str:
        res = self.web_search.search(query, max_results=int(self.settings.get("cloud", "max_results", 5)))
        if not res.get("ok"):
            return f"Web search error: {res.get('error', 'failed')}"
        rows = res.get("results") or []
        if not rows:
            return "No web results found."
        return "\n".join(f"- {r.get('title')}: {r.get('url')} — {r.get('snippet')}" for r in rows)

    def _tool_get_system_info(self) -> str:
        snap = self.hardware.get_snapshot(include_storage=False)
        return json.dumps(snap, ensure_ascii=False, indent=2)

    def _tool_list_directory(self, path: str = ".") -> str:
        target = Path(path or ".").expanduser().resolve()
        if not target.exists() or not target.is_dir():
            return f"Directory not found: {target}"
        entries = []
        for idx, item in enumerate(sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))):
            if idx >= 80:
                entries.append("... (truncated)")
                break
            kind = "[DIR]" if item.is_dir() else f"[{item.stat().st_size} B]"
            entries.append(f"{kind} {item.name}")
        return "\n".join(entries) if entries else "(empty directory)"

    def _tool_read_text_file(self, path: str) -> str:
        target = Path(path).expanduser().resolve()
        if not target.exists() or not target.is_file():
            return f"File not found: {target}"
        try:
            return target.read_text(encoding="utf-8", errors="replace")[:8000]
        except Exception as exc:
            return f"Error reading file: {exc}"

    def run(
        self,
        model_name: str,
        prompt: str,
        history: List[Dict[str, Any]],
        num_ctx: int = 16384,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        if is_google_adk_installed() and is_litellm_installed():
            try:
                return self._run_with_google_adk(model_name, prompt, progress_cb, cancel_check)
            except Exception as exc:
                if progress_cb:
                    progress_cb({"append_token": f"\n> *ADK fallback to built-in agent ({exc})*\n\n"})
        return self._run_builtin_ollama_agent(model_name, prompt, history, num_ctx, progress_cb, cancel_check)

    def _run_with_google_adk(
        self,
        model_name: str,
        prompt: str,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        import asyncio
        from google.adk.agents import LlmAgent
        from google.adk.models.lite_llm import LiteLlm
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        os.environ.setdefault("OLLAMA_API_BASE", self.ollama.api_url.rstrip("/"))

        def web_search(query: str) -> str:
            """Search the web for up-to-date information."""
            if progress_cb:
                progress_cb({"append_token": f"\n> Searching web: `{query}`...\n"})
            return self._tool_web_search(query)

        def get_system_info() -> str:
            """Get local GPU, RAM, CPU, and disk hardware snapshot."""
            if progress_cb:
                progress_cb({"append_token": "\n> Inspecting system hardware...\n"})
            return self._tool_get_system_info()

        def list_directory(path: str = ".") -> str:
            """List files and folders in a local directory."""
            if progress_cb:
                progress_cb({"append_token": f"\n> Listing `{path}`...\n"})
            return self._tool_list_directory(path)

        def read_text_file(path: str) -> str:
            """Read up to 8000 characters from a local text file."""
            if progress_cb:
                progress_cb({"append_token": f"\n> Reading `{path}`...\n"})
            return self._tool_read_text_file(path)

        agent = LlmAgent(
            name="ollamaps_agent",
            model=LiteLlm(model=f"ollama_chat/{model_name}"),
            instruction=(
                "You are Ollamaps Agent. Use tools when needed to inspect local files, system hardware, "
                "or search the web, then give a clear, accurate answer in the user's language."
            ),
            tools=[web_search, get_system_info, list_directory, read_text_file],
        )

        async def _exec() -> str:
            session_service = InMemorySessionService()
            await session_service.create_session(app_name="ollamaps", user_id="local", session_id="s1")
            runner = Runner(agent=agent, app_name="ollamaps", session_service=session_service)
            content = types.Content(role="user", parts=[types.Part(text=prompt)])
            final_parts: List[str] = []
            async for event in runner.run_async(user_id="local", session_id="s1", new_message=content):
                if cancel_check and cancel_check():
                    break
                if event.is_final_response() and event.content and event.content.parts:
                    for part in event.content.parts:
                        if getattr(part, "text", None):
                            final_parts.append(part.text)
            return "".join(final_parts).strip()

        out = asyncio.run(_exec())
        if progress_cb and out:
            progress_cb({"append_token": out})
        return {"ok": True, "content": out, "engine": "google-adk"}

    def _run_builtin_ollama_agent(
        self,
        model_name: str,
        prompt: str,
        history: List[Dict[str, Any]],
        num_ctx: int = 16384,
        progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> Dict[str, Any]:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the web for live information.",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_system_info",
                    "description": "Get GPU, RAM, CPU, and disk info.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_directory",
                    "description": "List files in a local folder.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read_text_file",
                    "description": "Read a local text file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are Ollamaps Agent. Use tools when needed to inspect files, hardware, or search the web. "
                    "Respond clearly in the user's language."
                ),
            }
        ]
        messages.extend(history[-10:])
        if not messages or messages[-1].get("content") != prompt:
            messages.append({"role": "user", "content": prompt})

        api_url = f"{self.ollama.api_url.rstrip('/')}/api/chat"
        final_text = ""

        for _step in range(5):
            if cancel_check and cancel_check():
                break
            payload = {
                "model": model_name,
                "messages": messages,
                "tools": tools,
                "stream": False,
                "options": {"num_ctx": num_ctx},
            }
            req = urllib.request.Request(
                api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            except Exception:
                # Model may not support tool calling; fall back to normal streaming chat
                buf: List[str] = []
                for chunk in self.ollama.chat_stream(model_name, messages, num_ctx=num_ctx, cancel_check=cancel_check):
                    tok = chunk.get("token", "")
                    if tok:
                        buf.append(tok)
                        if progress_cb:
                            progress_cb({"append_token": tok})
                return {"ok": True, "content": "".join(buf), "engine": "ollama-stream-fallback"}

            msg = data.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                final_text = msg.get("content", "")
                if progress_cb and final_text:
                    progress_cb({"append_token": final_text})
                break

            messages.append(msg)
            for tc in tool_calls:
                fn = (tc.get("function") or {}).get("name", "")
                args = (tc.get("function") or {}).get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {}
                if progress_cb:
                    progress_cb({"append_token": f"\n> Tool `{fn}`...\n"})

                if fn == "web_search":
                    out = self._tool_web_search(str(args.get("query", prompt)))
                elif fn == "get_system_info":
                    out = self._tool_get_system_info()
                elif fn == "list_directory":
                    out = self._tool_list_directory(str(args.get("path", ".")))
                elif fn == "read_text_file":
                    out = self._tool_read_text_file(str(args.get("path", "")))
                else:
                    out = f"Unknown tool: {fn}"

                messages.append({"role": "tool", "content": out})

        return {"ok": True, "content": final_text, "engine": "ollama-builtin"}
