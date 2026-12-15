"""Обёртки внешних вызовов: таймаут, ограниченные повторы, журнал каждой попытки.

Чтение и идемпотентная запись повторяют 429, 5xx и обрыв соединения.
Между попытками паузы 0,5 с и 1 с. Без ключа идемпотентности запись
делает одну попытку. Модель повторяется при 429 и обрыве соединения.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import requests

from support import journal

MAX_ATTEMPTS = 3
BASE_DELAY = 0.5
TIMEOUT = 5


def _status_retriable(status: Any) -> bool:
    if status == "no_response" or status == 429:
        return True
    return isinstance(status, int) and 500 <= status <= 599


def _pause(attempt: int, delay: float) -> float:
    if attempt < MAX_ATTEMPTS:
        time.sleep(delay)
        return delay * 2
    return delay


def read_with_retry(url: str, params: dict | None, headers: dict | None) -> Any:
    """GET с таймаутом 5 секунд и не более чем тремя попытками.

    Успех — разобранный JSON. После исчерпания попыток и при прочей
    ошибке (не 429 и не 5xx) возвращает None.
    """
    delay = BASE_DELAY
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.monotonic()
        response = None
        status: Any = "no_response"
        try:
            response = requests.get(
                url,
                params=params,
                headers=headers,
                timeout=TIMEOUT,
            )
            status = response.status_code
        except requests.exceptions.RequestException:
            response = None
            status = "no_response"
        took = time.monotonic() - start
        journal.log_call("GET", _path(url), params or {}, status, attempt, took)
        if response is not None and status == 200:
            return _json_or_none(response)
        if not _status_retriable(status):
            return None
        delay = _pause(attempt, delay)
    return None


def write_with_check(
    url: str,
    payload: dict,
    request_id: str | None,
    headers: dict | None,
) -> Any:
    """POST. Повтор только если передан ключ идемпотентности.

    Ключ кладётся в тело каждой попытки. Без ключа выполняется один запрос.
    """
    body = dict(payload)
    max_attempts = 1
    if request_id:
        body["request_id"] = request_id
        max_attempts = MAX_ATTEMPTS
    delay = BASE_DELAY
    for attempt in range(1, max_attempts + 1):
        start = time.monotonic()
        response = None
        status: Any = "no_response"
        try:
            response = requests.post(
                url,
                json=body,
                headers=headers,
                timeout=TIMEOUT,
            )
            status = response.status_code
        except requests.exceptions.RequestException:
            response = None
            status = "no_response"
        took = time.monotonic() - start
        journal.log_call("POST", _path(url), body, status, attempt, took)
        if response is not None and status == 200:
            return _json_or_none(response)
        if not _status_retriable(status):
            return None
        if attempt < max_attempts:
            time.sleep(delay)
            delay *= 2
    return None


def llm_with_retry(call: Callable[[], Any]) -> Any:
    """Повторяет вызов модели при 429 и обрыве соединения. Иначе отдаёт ошибку наружу на последней попытке."""
    delay = BASE_DELAY
    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.monotonic()
        try:
            result = call()
        except Exception as exc:
            last_error = exc
            status = _exception_status(exc)
            took = time.monotonic() - start
            journal.log_call("POST", "/v1/chat/completions", {}, status, attempt, took)
            if status not in {429, "no_response"} or attempt == MAX_ATTEMPTS:
                return None
            time.sleep(delay)
            delay *= 2
            continue
        took = time.monotonic() - start
        journal.log_call("POST", "/v1/chat/completions", {}, 200, attempt, took)
        return result
    if last_error is not None:
        return None
    return None


def _exception_status(exc: Exception) -> Any:
    """429 и обрыв соединения повторяем. Остальные ошибки — сразу."""
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    name = type(exc).__name__.lower()
    if "timeout" in name or "connect" in name:
        return "no_response"
    return "error"


def _json_or_none(response: requests.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        text = (response.text or "").strip()
        if text in {"0", "1", "2", "4"}:
            return int(text)
        return None


def _path(url: str) -> str:
    if "://" not in url:
        return url
    tail = url.split("://", 1)[1]
    slash = tail.find("/")
    if slash < 0:
        return "/"
    path = tail[slash:]
    if "isdayoff.ru/" in url:
        return "/isdayoff" + path
    return path.split("?", 1)[0]
