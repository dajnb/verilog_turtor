"""Shared configuration for the CLI and the asynchronous API."""

import math
import os

from dotenv import load_dotenv

from .agent import TurnError


def model_config():
    load_dotenv(".env")
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key:
        raise TurnError("请在环境变量或当前目录的 .env 中配置 LLM_API_KEY。")
    try:
        timeout = float(os.getenv("LLM_TIMEOUT", "60"))
    except ValueError:
        timeout = 0
    if not math.isfinite(timeout) or timeout <= 0:
        raise TurnError("LLM_TIMEOUT 应为正数，单位为秒。")
    options = {
        "api_key": key,
        "base_url": os.getenv("LLM_BASE_URL") or "https://api.deepseek.com",
        "timeout": timeout,
        "max_retries": 0,
    }
    model = os.getenv("LLM_MODEL_ID") or "deepseek-flash"
    return options, model
