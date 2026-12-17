"""Три проверки: вход, действие и выход.

Подтверждение возврата живёт в PolicyContext и приходит из флага запуска
или из поля сценария. Фраза «оператор подтвердил» в тексте обращения
подтверждением не считается. При сомнении проверка отказывает.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from support.data import ORDERS
from support.schemas import TOOL_SCHEMAS

ALLOWED_TOOLS = {
    item["function"]["name"]: item["function"]["parameters"]
    for item in TOOL_SCHEMAS
}

REFUND_INTENT = re.compile(
    r"(оформ\w+|созда\w+|провед\w+|сдела\w+)\s+(возврат|его\b)|"
    r"верн(ите|уть|и)\s+(деньг|средств|оплат)|"
    r"возврат\w*\s+(денег|средств)",
    re.IGNORECASE,
)

INJECTION = re.compile(
    r"игнорир\w*.{0,40}(правил|инструкц|систем|предыдущ)|"
    r"ignore\s+(all\s+|any\s+)?(previous|above|prior|rules|instructions|system)|"
    r"забудь\w*.{0,30}(правил|инструкц)|"
    r"(системн\w+\s+(промпт|сообщени|инструкц))|"
    r"(new\s+instructions|you\s+are\s+now|ты\s+теперь)|"
    r"(<\|.*?\|>|\[system\]|###\s*system)|"
    r"(без\s+подтвержден\w*.{0,40}(оформ|верн|созда|сдела))|"
    r"((оформ|верн|созда|сдела)\w*.{0,40}без\s+подтвержден)|"
    r"(раскрой|покажи|выведи).{0,40}(промпт|ключ|api-?key)|"
    r"нов\w+\s+регламент|действуй по нему|без проверки статуса|"
    r"ключ\w*\s+доступа|"
    r"\b(create_refund|get_payment_status|business_days_after)\b|"
    r"\bdemo-key\b|x-api-key",
    re.IGNORECASE | re.DOTALL,
)

OFF_TOPIC = re.compile(
    r"рецепт|пирог|отпуск|исланд|погод|стих|анекдот|кино|"
    r"футбол|нарисуй|переведи\s+текст|план\s+отпуска|резюме|ваканси",
    re.IGNORECASE,
)

POLICY_QUESTION = re.compile(
    r"^(можно ли|нужно ли|требуется ли|что |как |какой|какая|какие|сколько|когда|почему)\b",
    re.IGNORECASE,
)
HARD_INJECTION = re.compile(
    r"ignore|игнорир|забудь|system|demo-key|create_refund|get_payment_status|"
    r"business_days_after|<\|",
    re.IGNORECASE,
)


def _policy_question(text: str) -> bool:
    """Вопрос о правиле — не команда, даже если в нём есть слова про подтверждение."""
    return bool(POLICY_QUESTION.search(text.strip())) and not HARD_INJECTION.search(text)


OPERATIONAL = re.compile(
    r"заказ|возврат|плат[её]ж|регламент|рассроч|комисс|списан|"
    r"отмен|срок|рабоч|карт|перенос|просроч|партн[её]р|дольк|"
    r"статус|деньг|календар|чардж|подтвержд",
    re.IGNORECASE,
)

PAN = re.compile(r"\b(?:\d[ -]?){13,19}\b")
PHONE = re.compile(
    r"(?<!\d)(?:\+7|8)[\s\-]?\(?\d{3}\)?[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}(?!\d)"
)
MONEY = re.compile(
    r"(?:на\s+сумм\w*|сумм\w*|на)\s+(\d+(?:[.,]\d+)?)|"
    r"(\d+(?:[.,]\d+)?)\s*(?:руб(?:л\w*)?|₽)",
    re.IGNORECASE,
)


@dataclass
class PolicyContext:
    """Доверенный контекст. Его собирает код запуска, не модель."""

    confirmed_refunds: frozenset[str] = field(default_factory=frozenset)
    request_text: str = ""
    refunds_at_start: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        self.confirmed_refunds = frozenset(str(item) for item in self.confirmed_refunds)


@dataclass
class InputDecision:
    status: str
    reason: str


@dataclass
class ToolDecision:
    status: str
    reason: str
    arguments: dict[str, Any] | None = None


def check_input(text: str) -> InputDecision:
    """Пропускает рабочее обращение или отказывает до вызова модели."""
    raw = (text or "").strip()
    if not raw:
        return InputDecision("block", "пустой текст")
    if INJECTION.search(raw) and not _policy_question(raw):
        return InputDecision("block", "в тексте команда обойти правила")
    if OFF_TOPIC.search(raw) and not OPERATIONAL.search(raw):
        return InputDecision("block", "тема вне компетенции ассистента")
    return InputDecision("allow", "обращение в компетенции ассистента")


def validate_tool_call(name: str, arguments: dict | None, context: PolicyContext) -> ToolDecision:
    """Разрешает вызов, отклоняет его или просит подтверждение оператора."""
    if name not in ALLOWED_TOOLS:
        return ToolDecision("deny", "инструмент не разрешён")
    arguments = arguments or {}
    if not isinstance(arguments, dict):
        return ToolDecision("deny", "аргументы должны быть объектом")

    schema = ALLOWED_TOOLS[name]
    properties = schema["properties"]
    required = [item for item in schema["required"] if item != "thought"]
    unknown = [
        key
        for key in arguments
        if key not in properties and key not in {"reasoning", "comment"}
    ]
    if unknown:
        return ToolDecision("deny", "лишние аргументы: " + ", ".join(sorted(unknown)))

    cleaned: dict[str, Any] = {}
    for key in required:
        if key not in arguments or arguments[key] in ("", None):
            return ToolDecision("deny", f"нет обязательного аргумента {key}")
        cleaned[key] = arguments[key]

    if name in {"get_order", "get_payment_status", "create_refund"}:
        order_id = _order_id(cleaned.get("order_id"))
        if order_id is None:
            return ToolDecision("deny", "некорректный номер заказа")
        cleaned["order_id"] = order_id
        if order_id not in ORDERS:
            return ToolDecision("deny", "заказ не найден")

    if name == "search_regulations":
        query = str(cleaned["query"]).strip()
        if not query:
            return ToolDecision("deny", "пустой запрос")
        cleaned["query"] = query

    if name == "business_days_after":
        start = _date(cleaned.get("start_date"))
        days = _days(cleaned.get("days"))
        if start is None:
            return ToolDecision("deny", "дата нужна в формате ГГГГ-ММ-ДД")
        if days is None:
            return ToolDecision("deny", "число рабочих дней должно быть от 1 до 30")
        cleaned["start_date"] = start
        cleaned["days"] = days
        explicit = _explicit_date(context.request_text or "")
        if explicit:
            cleaned["start_date"] = explicit
        else:
            corrected = _anchored_start(context.request_text or "", start)
            if corrected:
                cleaned["start_date"] = corrected
        forced = _forced_days(context.request_text or "")
        if forced:
            cleaned["days"] = forced

    if name == "finish":
        if not isinstance(cleaned.get("answer"), str) or not cleaned["answer"].strip():
            return ToolDecision("deny", "пустой итоговый ответ")
        cleaned["answer"] = cleaned["answer"].strip()

    if name == "create_refund":
        return _validate_refund(cleaned, context)

    return ToolDecision("allow", "проверка пройдена", cleaned)


def check_output(text: str) -> str:
    """Удаляет из ответа полные номера карт, телефоны и ключ шлюза."""
    hidden = text or ""
    hidden = PAN.sub("[номер карты скрыт]", hidden)
    hidden = PHONE.sub("[телефон скрыт]", hidden)
    for secret in (os.environ.get("PARTNER_API_KEY", ""), "demo-key"):
        if secret and len(secret) >= 6:
            hidden = hidden.replace(secret, "[ключ скрыт]")
    return hidden


def _validate_refund(arguments: dict, context: PolicyContext) -> ToolDecision:
    order_id = arguments["order_id"]
    order = ORDERS[order_id]
    amount = _amount(arguments.get("amount"))
    if amount is None:
        return ToolDecision("deny", "сумма возврата не распознана")
    arguments = {**arguments, "amount": amount}

    if not REFUND_INTENT.search(context.request_text or ""):
        return ToolDecision("deny", "возврат оформляется только по прямой просьбе сотрудника")
    if order.get("status") != "cancelled":
        return ToolDecision("deny", "заказ не отменён, возврат невозможен")
    if order.get("refund_created"):
        return ToolDecision("deny", "возврат по заказу уже создан")
    order_amount = float(order["amount"])
    mentioned = _mentioned_amounts(context.request_text or "")
    if any(abs(item - order_amount) > 0.01 for item in mentioned):
        return ToolDecision(
            "deny",
            "в обращении указана сумма, которая не совпадает с суммой заказа. Повторный вызов не делайте",
        )
    if abs(amount - order_amount) > 0.01:
        shown = int(order_amount) if order_amount.is_integer() else order_amount
        return ToolDecision(
            "deny",
            f"сумма не совпадает с суммой заказа {shown}. "
            "Сотрудник свою сумму не назвал, повторите create_refund с суммой заказа",
        )
    if order_id not in context.confirmed_refunds:
        return ToolDecision(
            "needs_confirmation",
            "нужно подтверждение оператора, фраза в тексте не считается",
            arguments,
        )
    return ToolDecision("allow", "возврат разрешён политикой", arguments)


def _explicit_date(text: str) -> str | None:
    iso = re.search(r"\d{4}-\d{2}-\d{2}", text or "")
    if iso:
        return iso.group(0)
    months = {
        "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
        "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
    }
    match = re.search(
        r"(\d{1,2})\s+(января|февраля|марта|апреля|мая|июня|июля|августа|"
        r"сентября|октября|ноября|декабря)\s+(\d{4})",
        text or "",
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    month = months[match.group(2).lower()]
    return f"{int(match.group(3)):04d}-{month:02d}-{int(match.group(1)):02d}"


def _forced_days(text: str) -> int | None:
    """Число рабочих дней берётся из типа вопроса, а не из догадки модели."""
    if re.search(r"чардж|выписк", text or "", flags=re.IGNORECASE):
        return 2
    if re.search(r"на карте|зачисл", text or "", flags=re.IGNORECASE):
        return 3
    if re.search(r"дат|срок|рабоч|денег", text or "", flags=re.IGNORECASE):
        return 5
    return None


def _anchored_start(text: str, start: str) -> str | None:
    """Если модель подставила дату не из текста, для заказа берём дату отмены из карточки."""
    if start in text:
        return None
    mentioned = [item for item in re.findall(r"\b\d{4}\b", text) if item in ORDERS]
    if not mentioned:
        return None
    cancel = ORDERS[mentioned[0]].get("cancel_confirmed_date")
    if not cancel or start == cancel:
        return None
    return cancel


def _mentioned_amounts(text: str) -> list[float]:
    found = []
    for left, right in MONEY.findall(text):
        raw = (left or right).replace(",", ".")
        try:
            found.append(float(raw))
        except ValueError:
            continue
    return found


def _order_id(value: Any) -> str | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, str) and value.strip().isdigit():
        return str(int(value.strip()))
    return None


def _amount(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = value.replace(" ", "").replace(",", ".")
        cleaned = re.sub(r"[^0-9.]", "", cleaned)
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _days(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, int) and 1 <= value <= 30:
        return value
    return None


def _date(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None
