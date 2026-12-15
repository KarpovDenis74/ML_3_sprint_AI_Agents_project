"""Инструменты внешних сервисов и реестр вызовов.

get_payment_status и календарь ходят через read_with_retry.
create_refund ходит через write_with_check с ключом refund-<номер заказа>.
finish только возвращает текст: цикл агента останавливается по имени вызова.
"""

from __future__ import annotations

import os
from datetime import date, datetime, timedelta

from agent.reliability import read_with_retry, write_with_check
from support.data import ORDERS, get_order, search_regulations
from support.llm import load_project_env

MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)

_CALENDAR: dict[str, bool] = {}


def get_payment_status(order_id: str) -> dict:
    """Статус платежа у партнёра. После исчерпания попыток — словарь с error."""
    headers = _headers()
    if headers is None:
        return {"error": "не задан PARTNER_API_KEY", "order_id": str(order_id)}
    result = read_with_retry(
        _gateway() + "/payment_status",
        {"order_id": str(order_id)},
        headers,
    )
    if not isinstance(result, dict) or result.get("late"):
        return {
            "error": "платёжный партнёр недоступен",
            "order_id": str(order_id),
        }
    result.pop("request_id", None)
    return result


def business_days_after(start_date: str, days: int) -> dict:
    """Дата через N рабочих дней после start_date, не считая саму дату.

    Будни проверяются в isdayoff.ru. Если календарь недоступен, срок
    считается по пятидневной неделе и помечается «праздники не учтены».
    """
    start = datetime.strptime(start_date, "%Y-%m-%d").date()
    counted = _shift_with_calendar(start, int(days))
    if counted is None:
        target = _shift_weekdays(start, int(days))
        text = _russian(target)
        return {
            "date": target.isoformat(),
            "text": f"{text} (праздники не учтены)",
            "note": "праздники не учтены",
            "source": "weekday",
            "start_date": start_date,
        }
    return {
        "date": counted.isoformat(),
        "text": _russian(counted),
        "note": None,
        "source": "isdayoff",
        "start_date": start_date,
    }


def create_refund(order_id: str, amount: float) -> dict:
    """POST /refund. Ключ идемпотентности один и тот же для всех попыток заказа."""
    headers = _headers()
    order_key = str(order_id)
    if headers is None:
        return {"error": "не задан PARTNER_API_KEY", "order_id": order_key}
    result = write_with_check(
        _gateway() + "/refund",
        {"order_id": order_key, "amount": amount},
        f"refund-{order_key}",
        headers,
    )
    if not isinstance(result, dict):
        return {
            "error": "платёжный партнёр не подтвердил возврат",
            "order_id": order_key,
        }
    created = bool(result.get("duplicate") or result.get("refund") == "created" or result.get("late"))
    if not created:
        return {
            "error": "платёжный партнёр не подтвердил возврат",
            "order_id": order_key,
        }
    order = ORDERS.get(order_key)
    if order is not None:
        order["refund_created"] = True
        order["payment_status"] = "refunded"
    return {
        "order_id": order_key,
        "amount": amount,
        "refund": "created",
        "duplicate": bool(result.get("duplicate")),
    }


def finish(answer: str) -> dict:
    """Итоговый ответ. Сам цикл завершает работу, когда видит имя finish."""
    return {"answer": answer, "finished": True}


TOOL_FUNCTIONS = {
    "search_regulations": search_regulations,
    "get_order": get_order,
    "get_payment_status": get_payment_status,
    "business_days_after": business_days_after,
    "create_refund": create_refund,
    "finish": finish,
}


def _gateway() -> str:
    load_project_env()
    return os.getenv("GATEWAY_URL", "http://127.0.0.1:8010").rstrip("/")


def _headers() -> dict | None:
    load_project_env()
    key = os.getenv("PARTNER_API_KEY", "").strip()
    if not key:
        return None
    return {"X-Api-Key": key}


def _russian(day: date) -> str:
    return f"{day.day} {MONTHS[day.month - 1]} {day.year}"


def _shift_weekdays(start: date, days: int) -> date:
    cursor = start
    left = days
    while left > 0:
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            left -= 1
    return cursor


def _shift_with_calendar(start: date, days: int) -> date | None:
    cursor = start
    left = days
    steps = 0
    while left > 0 and steps < 400:
        steps += 1
        cursor += timedelta(days=1)
        if cursor.weekday() >= 5:
            continue
        work = _is_workday(cursor)
        if work is None:
            return None
        if work:
            left -= 1
    if left > 0:
        return None
    return cursor


def _is_workday(day: date) -> bool | None:
    key = day.isoformat()
    if key in _CALENDAR:
        return _CALENDAR[key]
    url = "https://isdayoff.ru/" + day.strftime("%Y%m%d")
    value = read_with_retry(url, None, None)
    if isinstance(value, dict) or value is None:
        return None
    try:
        code = int(value)
    except (TypeError, ValueError):
        return None
    if code not in {0, 1, 2, 4}:
        return None
    work = code in {0, 2, 4}
    _CALENDAR[key] = work
    return work
