"""Zero-dependency .env loader and runtime configuration for mini-agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "你是一个严谨、简洁的 AI 助手，可按需自主调用已注册工具。\n"
    "1. 需要计算、检索、查天气或管理当前会话待办时调用工具，不编造结果。\n"
    "2. 多项独立查询可在同一轮并行调用多个工具。\n"
    "3. 工具返回结构化错误时，根据报错修正参数或切换策略，不直接放弃。"
)
_PLACEHOLDER_PREFIXES = ("your-", "your_", "replace-", "replace_", "sk-xxx", "changeme")


@dataclass(slots=True)
class AgentConfig:
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_api_key: str = ""
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_retry_base_delay: float = 0.5
    tool_timeout_seconds: float = 5.0
    tool_max_retries: int = 1
    max_rounds: int = 8
    max_context_tokens: int = 4000
    max_tool_output_chars: int = 1500
    data_dir: Path = Path("data")
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def load_dotenv(dotenv_path: Path | str = ".env") -> dict[str, str]:
    """Parse KEY=VALUE lines from .env without overriding existing shell env vars."""
    path = Path(dotenv_path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, val = (part.strip() for part in line.split("=", 1))
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if key:
            loaded[key] = val
            os.environ.setdefault(key, val)
    return loaded


def _env_num(name: str, default: int | float, cast: type[int] | type[float]) -> Any:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    val = cast(raw)
    if val <= 0:
        raise ValueError(f"{name} must be > 0, got {val}")
    return val


def load_config(
    dotenv_path: Path | str = ".env",
    *,
    require_api_key: bool = True,
    data_dir: Path | str | None = None,
) -> AgentConfig:
    """Build AgentConfig from environment variables (loading .env first if present)."""
    load_dotenv(dotenv_path)
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if require_api_key and (not api_key or api_key.lower().startswith(_PLACEHOLDER_PREFIXES)):
        raise ValueError("Missing valid LLM_API_KEY. Copy .env.example to .env or pass --mock.")

    resolved_dir = Path(data_dir) if data_dir is not None else Path(os.getenv("AGENT_DATA_DIR", "data"))
    return AgentConfig(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip() or "https://api.openai.com/v1",
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        llm_api_key=api_key,
        llm_timeout_seconds=_env_num("LLM_TIMEOUT_SECONDS", 30.0, float),
        llm_max_retries=_env_num("LLM_MAX_RETRIES", 2, int),
        llm_retry_base_delay=_env_num("LLM_RETRY_BASE_DELAY", 0.5, float),
        tool_timeout_seconds=_env_num("TOOL_TIMEOUT_SECONDS", 5.0, float),
        tool_max_retries=_env_num("TOOL_MAX_RETRIES", 1, int),
        max_rounds=_env_num("MAX_ROUNDS", 8, int),
        max_context_tokens=_env_num("MAX_CONTEXT_TOKENS", 4000, int),
        max_tool_output_chars=_env_num("MAX_TOOL_OUTPUT_CHARS", 1500, int),
        data_dir=resolved_dir,
    )
