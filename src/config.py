"""Configuration and zero-dependency .env loader for mini-agent.

Design rationale:
- Keep runtime dependencies strictly minimal (stdlib + httpx), so .env parsing
  is implemented directly instead of adding python-dotenv.
- Never allow real API keys in source code; all credentials come strictly from
  environment variables or an ignored local .env file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SYSTEM_PROMPT = (
    "你是一个务实、严谨的 AI 助手。你可以直接回答常识性问题，也可以按需自主调用已注册的工具。\n"
    "工具使用原则：\n"
    "1. 需要计算、检索信息、查询天气或管理当前会话待办时，优先调用对应工具，不要凭空编造结果。\n"
    "2. 若一次需要多项相互独立的信息，可在同一轮并行发起多个工具调用。\n"
    "3. 若工具返回参数校验错误、超时或执行异常，请仔细阅读结构化错误信息，修正参数或调整策略，不要直接放弃。\n"
    "4. 最终回复应简洁、准确，直接回应用户诉求。"
)

_PLACEHOLDER_PREFIXES = ("your-", "your_", "replace-", "replace_", "sk-xxx", "changeme")


@dataclass(slots=True)
class AgentConfig:
    """Runtime settings for MiniAgent and its collaborating components."""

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
    user_id: str = "default"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT


def load_dotenv(dotenv_path: Path | str = ".env") -> dict[str, str]:
    """Load KEY=VALUE pairs from a .env file into os.environ without overriding existing vars."""
    path = Path(dotenv_path)
    loaded: dict[str, str] = {}
    if not path.is_file():
        return loaded

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue

        # Strip matching surrounding quotes while preserving inner characters.
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]

        loaded[key] = value
        # Shell-provided environment variables always take precedence over .env.
        os.environ.setdefault(key, value)

    return loaded


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got: {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got: {value}")
    return value


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got: {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"Environment variable {name} must be > 0, got: {value}")
    return value


def _is_placeholder_key(api_key: str) -> bool:
    lowered = api_key.strip().lower()
    if not lowered:
        return True
    return any(lowered.startswith(prefix) for prefix in _PLACEHOLDER_PREFIXES)


def load_config(
    dotenv_path: Path | str = ".env",
    *,
    require_api_key: bool = True,
    data_dir: Path | str | None = None,
) -> AgentConfig:
    """Build AgentConfig from environment variables (optionally loading local .env first)."""
    load_dotenv(dotenv_path)

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if require_api_key and _is_placeholder_key(api_key):
        raise ValueError(
            "Missing valid LLM_API_KEY. Please copy .env.example to .env and fill your own key, "
            "or run with --mock for offline demo mode."
        )

    resolved_data_dir = Path(data_dir) if data_dir is not None else Path(os.getenv("AGENT_DATA_DIR", "data"))

    return AgentConfig(
        llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").strip() or "https://api.openai.com/v1",
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        llm_api_key=api_key,
        llm_timeout_seconds=_env_float("LLM_TIMEOUT_SECONDS", 30.0),
        llm_max_retries=_env_int("LLM_MAX_RETRIES", 2),
        llm_retry_base_delay=_env_float("LLM_RETRY_BASE_DELAY", 0.5),
        tool_timeout_seconds=_env_float("TOOL_TIMEOUT_SECONDS", 5.0),
        tool_max_retries=_env_int("TOOL_MAX_RETRIES", 1),
        max_rounds=_env_int("MAX_ROUNDS", 8),
        max_context_tokens=_env_int("MAX_CONTEXT_TOKENS", 4000),
        max_tool_output_chars=_env_int("MAX_TOOL_OUTPUT_CHARS", 1500),
        data_dir=resolved_data_dir,
        user_id=os.getenv("AGENT_USER_ID", "default").strip() or "default",
    )
