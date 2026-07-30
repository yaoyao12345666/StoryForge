"""Command-line entry point for the StoryForge Gradio application."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from storyforge.ui import APP_CSS, app_theme, build_demo, chinese_i18n


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the StoryForge workspace.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    local_hosts = "127.0.0.1,localhost"
    for name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(name, "")
        values = [value for value in current.split(",") if value]
        for host in local_hosts.split(","):
            if host not in values:
                values.append(host)
        os.environ[name] = ",".join(values)

    demo = build_demo(args.checkpoint)
    demo.queue().launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        footer_links=[],
        i18n=chinese_i18n(),
        theme=app_theme(),
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
