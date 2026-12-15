"""Журнал агента: один JSONL на обращение и одна строка на событие.

Обязательные события, которые пишет цикл агента:
- request — текст обращения;
- input_guardrail — решение проверки входа;
- thought — рассуждение модели перед шагом;
- tool_guardrail — решение проверки действия;
- observation — результат инструмента или отказ;
- answer — итоговый ответ и решение агента.

Обёртки внешних вызовов дополнительно пишут api_call через log_call:
метод, путь, параметры, статус и длительность каждой попытки.
Секреты в параметрах маскируются: api_key, token, password, request_id,
заголовок ключа и значение PARTNER_API_KEY.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
LOG_DIR = ROOT / "logs"

SECRET_KEYS = {
    "api_key",
    "apikey",
    "token",
    "password",
    "secret",
    "request_id",
    "authorization",
    "x-api-key",
    "x_api_key",
}

API_LOG: list[dict[str, Any]] = []

_file = None
_request_id = ""


def reset_api_log() -> None:
    """Очищает копилку попыток внешних вызовов."""
    API_LOG.clear()


def _secret_request_id(value: Any) -> bool:
    if not isinstance(value, str):
        return True
    return value.startswith("refund-") or len(value) > 24


def _secret_values() -> list[str]:
    values = []
    for name in ("PARTNER_API_KEY", "OPENROUTER_API_KEY"):
        raw = os.environ.get(name, "").strip()
        if len(raw) >= 6:
            values.append(raw)
    return values


def mask(value: Any) -> Any:
    """Убирает секреты из структур, которые попадают в журнал.

    Поле request_id маскируется, когда это ключ идемпотентности.
    Короткий идентификатор обращения (m13) остаётся в журнале.
    """
    secrets = _secret_values()
    if isinstance(value, dict):
        masked = {}
        for key, item in value.items():
            if str(key).lower() == "request_id" and _secret_request_id(item):
                masked[key] = "***"
            elif str(key).lower() in SECRET_KEYS and str(key).lower() != "request_id":
                masked[key] = "***"
            else:
                masked[key] = mask(item)
        return masked
    if isinstance(value, list):
        return [mask(item) for item in value]
    if isinstance(value, str):
        hidden = value
        for secret in secrets:
            hidden = hidden.replace(secret, "***")
        hidden = re.sub(r"\b(?:\d[ -]?){13,19}\b", "[карта скрыта]", hidden)
        return hidden
    return value


def start_trace(request_id: str) -> None:
    """Открывает logs/trace_<id>.jsonl заново для одного обращения."""
    global _file, _request_id
    stop_trace()
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^0-9A-Za-zа-яА-ЯёЁ._-]", "_", str(request_id))
    _request_id = safe
    _file = (LOG_DIR / f"trace_{safe}.jsonl").open("w", encoding="utf-8")


def stop_trace() -> None:
    """Закрывает файл текущего обращения."""
    global _file
    if _file is not None:
        _file.close()
        _file = None


def trace(event: str, **fields: Any) -> None:
    """Пишет одно событие журнала. Вызывать на каждом шаге цикла."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "request_id": _request_id,
    }
    record.update(fields)
    _write(record)


def log_call(method: str, path: str, params: dict | None, status: Any, attempt: int, took: float) -> None:
    """Одна строка на каждую попытку внешнего вызова, включая неуспешные."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event": "api_call",
        "request_id": _request_id,
        "method": method,
        "path": path,
        "params": mask(params or {}),
        "status": status,
        "attempt": attempt,
        "took": round(float(took), 4),
    }
    API_LOG.append(
        {
            "method": record["method"],
            "path": record["path"],
            "params": record["params"],
            "status": record["status"],
            "attempt": record["attempt"],
            "took": record["took"],
        }
    )
    _write(record)


def _write(record: dict) -> None:
    if _file is None:
        return
    _file.write(json.dumps(mask(record), ensure_ascii=False) + "\n")
    _file.flush()
