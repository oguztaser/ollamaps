"""Unified CLI and PyWebView Desktop GUI entrypoint for Ollamaps V3."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from ollamaps_v3.cli import Colors, InteractiveCLI, V3Context, print_help, run_cli_image_session


def launch_gui() -> None:
    """Launch Ollamaps V3 inside a native PyWebView desktop window."""
    import webview
    from ollamaps_v3.backend.api import OllamapsAPI

    frontend_dir = Path(__file__).resolve().parent / "frontend"
    api = OllamapsAPI(frontend_dir=frontend_dir)
    url = api.start_server()

    window = webview.create_window(
        title="Ollamaps",
        url=url,
        js_api=api,
        width=1280,
        height=820,
        min_size=(940, 620),
        background_color="#FFFFFF",
    )
    api.bind_window(window)

    def _on_closed() -> None:
        api.shutdown()

    window.events.closed += _on_closed
    webview.start(debug=os.environ.get("OLLAMAPS_DEBUG") == "1")


def main() -> None:
    if os.name == "nt":
        try:
            import colorama

            colorama.just_fix_windows_console()
        except Exception:
            pass

    args = sys.argv[1:]
    if "--gui" in args or "-g" in args:
        launch_gui()
        return

    ctx = V3Context()
    if not args:
        try:
            InteractiveCLI(ctx, launch_gui_cb=launch_gui).run()
        except KeyboardInterrupt:
            print("\nExited.")
        return

    cmd = args[0].lower()
    if cmd in ("-h", "--help", "help"):
        print_help()
        return

    if cmd == "list":
        models = ctx.ollama.get_all_models()
        if not models:
            print("No Ollama models found.")
            return
        print(f"\n{'MODEL':<38} {'STATUS'}")
        print("-" * 55)
        for m in models:
            st = f"{Colors.GREEN}USEFUL{Colors.ENDC}" if m["status"] == "useful" else f"{Colors.FAIL}USELESS{Colors.ENDC}"
            print(f"{m['name']:<38} {st}")
        print()
        return

    if cmd == "run" and len(args) >= 2:
        target = args[1].strip()
        if target.startswith("http://") or target.startswith("https://"):
            print(f"{Colors.FAIL}Pass a model name or HF repo ID (owner/repo), not a URL.{Colors.ENDC}")
            sys.exit(1)

        local_names = {m["name"] for m in ctx.ollama.get_all_models()}
        local_names.update({m["name"].split(":")[0] for m in ctx.ollama.get_all_models()})
        if "/" in target and target not in local_names and not target.startswith("hf.co/"):
            mode = "advanced" if ("--advanced" in args or "-a" in args) else "normal"
            enhancer = None
            for i, a in enumerate(args):
                if a in ("--enhancer", "-e") and i + 1 < len(args):
                    enhancer = args[i + 1]
                    mode = "advanced"
            ok, msg = run_cli_image_session(ctx, target, mode=mode, enhancer_model=enhancer)
            print(msg)
            sys.exit(0 if ok else 1)
        else:
            ctx.ollama.run_ollama_chat(target)
        return

    if cmd == "hf" and len(args) >= 2:
        repo = args[1]
        alias = args[2] if len(args) >= 3 else None
        ok, msg = ctx.ollama.pull_from_huggingface(repo, alias)
        print(msg)
        sys.exit(0 if ok else 1)

    if cmd == "instruct" and len(args) >= 2:
        ui = InteractiveCLI(ctx, launch_gui_cb=launch_gui)
        ui.menu_edit_instructions(args[1])
        if ui.status_message:
            print(ui.status_message)
        return

    if cmd == "sdk":
        InteractiveCLI(ctx, launch_gui_cb=launch_gui).menu_sdk_manager()
        return

    if cmd == "make" and len(args) >= 3:
        action = args[1].lower()
        model_name = args[2]
        if action == "useless":
            ok, msg = ctx.ollama.make_useless(model_name)
        elif action == "useful":
            ok, msg = ctx.ollama.make_useful(model_name)
        else:
            print_help()
            sys.exit(1)
        print(msg)
        sys.exit(0 if ok else 1)

    if cmd in ("makeuseless", "makeuseful") and len(args) >= 2:
        ok, msg = (
            ctx.ollama.make_useless(args[1])
            if cmd == "makeuseless"
            else ctx.ollama.make_useful(args[1])
        )
        print(msg)
        sys.exit(0 if ok else 1)

    print(f"{Colors.FAIL}Invalid command.{Colors.ENDC}")
    print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
