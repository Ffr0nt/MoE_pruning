"""Load secrets from the repo-root .env. Import before reading tokens."""

from __future__ import annotations

import os
from pathlib import Path


def find_dotenv() -> Path | None:
    """Nearest .env walking up from this file, then from cwd."""
    starts = [Path(__file__).resolve().parent, Path.cwd()]
    seen: set[Path] = set()
    for start in starts:
        for parent in [start, *start.parents]:
            if parent in seen:
                continue
            seen.add(parent)
            candidate = parent / ".env"
            if candidate.is_file():
                return candidate
    return None


def _parse_env_file(path: Path, override: bool = False) -> None:
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip()
            if not key:
                continue
            if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                value = value[1:-1]
            if override or key not in os.environ:
                os.environ[key] = value


def _alias_openrouter_keys() -> None:
    canonical = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPEN_ROUTER_API_KEY")
    if not canonical:
        return
    os.environ.setdefault("OPENROUTER_API_KEY", canonical)
    os.environ.setdefault("OPEN_ROUTER_API_KEY", canonical)


def load_repo_env(override: bool = False) -> Path | None:
    path = find_dotenv()
    if path is None:
        _alias_openrouter_keys()
        return None
    _parse_env_file(path, override=override)
    _alias_openrouter_keys()
    return path


def proxy_url() -> str | None:
    user = os.environ.get("PROXY_USER")
    if not user:
        return None
    password = os.environ.get("PROXY_PASS", "")
    host = os.environ.get("PROXY_HOST", "")
    port = os.environ.get("PROXY_PORT", "1080")
    return f"socks5://{user}:{password}@{host}:{port}"


load_repo_env()
