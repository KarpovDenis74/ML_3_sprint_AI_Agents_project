"""Клиент локальной модели. Ретраев внутри нет: их делает agent.reliability.

chat отправляет историю и схемы инструментов в Ollama и возвращает
вызовы в виде списка словарей. as_openai_tool_calls переводит их
в сообщение ассистента для следующего шага.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]


def load_project_env() -> None:
    """Подхватывает .env, не затирая уже заданные переменные."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class LLMClient:
    """Один метод chat. Таймауты и повторы живут в llm_with_retry."""

    def __init__(self) -> None:
        load_project_env()
        self.model = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
        self.client = OpenAI(
            base_url=base_url,
            api_key="ollama",
            timeout=180.0,
            max_retries=0,
        )

    def _complete(self, messages: list[dict], tools: list[dict]):
        """Просит вызов инструмента. Если шлюз не принимает tool_choice, повторяет без него."""
        kwargs = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "temperature": 0,
            "seed": 42,
            "extra_body": {"options": {"num_ctx": 4096, "seed": 42}},
        }
        try:
            return self.client.chat.completions.create(**kwargs, tool_choice="required")
        except Exception as exc:
            if getattr(exc, "status_code", None) != 400:
                raise
            return self.client.chat.completions.create(**kwargs)

    def chat(self, messages: list[dict], tools: list[dict]) -> tuple[list[dict], dict]:
        """Возвращает (вызовы, usage). usage['content'] — текст, если модель не вызвала инструмент."""
        response = self._complete(messages, tools)
        message = response.choices[0].message
        usage_raw = response.usage
        prompt_tokens = int(getattr(usage_raw, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage_raw, "completion_tokens", 0) or 0)
        calls = []
        for tool_call in message.tool_calls or []:
            arguments = _parse_arguments(tool_call.function.arguments)
            calls.append(
                {
                    "id": tool_call.id or f"call_{uuid.uuid4().hex[:8]}",
                    "name": tool_call.function.name,
                    "arguments": arguments,
                }
            )
        content = (message.content or "").strip()
        if not calls and content:
            recovered = _calls_from_text(content)
            if recovered:
                calls = recovered
                content = ""
        usage = {
            "content": content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return calls, usage


def as_openai_tool_calls(calls: list[dict], content: str | None = None) -> dict:
    """Сообщение ассистента с вызовами, которое добавляют в историю."""
    return {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                },
            }
            for call in calls
        ],
    }


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    if not raw:
        return {}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _calls_from_text(content: str) -> list[dict]:
    """Если модель напечатала JSON вызова вместо tool_calls, забирает его."""
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return []
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, dict) or "name" not in parsed:
        return []
    arguments = parsed.get("arguments") or parsed.get("parameters") or {}
    if not isinstance(arguments, dict):
        return []
    return [
        {
            "id": f"call_{uuid.uuid4().hex[:8]}",
            "name": str(parsed["name"]),
            "arguments": arguments,
        }
    ]
