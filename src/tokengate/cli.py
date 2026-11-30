from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import uvicorn

from tokengate import __version__
from tokengate.app import create_app
from tokengate.config import Config, ConfigError, load_config, summarize_config

__all__ = ["main"]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokengate",
        description="OpenAI-compatible LLM API gateway",
    )
    parser.add_argument("config_path", nargs="?", type=Path, help="path to the YAML configuration")
    parser.add_argument("--config", dest="config_option", type=Path, default=None)
    parser.add_argument(
        "--check-config",
        action="store_true",
        help="validate the configuration and exit",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def _serve(config: Config) -> int:
    app = create_app(config)
    uvicorn.run(
        app,
        host=config.server.host,
        port=config.server.port,
        log_config=None,
        access_log=False,
        lifespan="on",
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    path = args.config_option or args.config_path or Path("config.yaml")
    try:
        config = load_config(path)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if args.check_config:
        print(json.dumps(summarize_config(config), indent=2, sort_keys=True))
        return 0
    return _serve(config)
