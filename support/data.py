"""Регламенты и база заказов. Менять контракт инструментов не нужно.

search_regulations и get_order — два готовых инструмента агента.
ORDERS используется guardrails для проверок перед возвратом.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = ROOT / "data" / "regulations"
ORDERS_PATH = ROOT / "data" / "orders.json"


def _load_regulations() -> list[dict]:
    documents = []
    for path in sorted(REG_DIR.glob("*.md")):
        lines = path.read_text(encoding="utf-8").splitlines()
        heading = lines[0].lstrip("#").strip() if lines else path.stem
        code, _, title = heading.partition(".")
        body = "\n".join(lines[1:]).strip()
        documents.append(
            {"code": code.strip(), "title": title.strip() or heading, "text": body}
        )
    return documents


def _load_orders() -> dict[str, dict]:
    raw = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    return {str(item["order_id"]): item for item in raw}


REGULATIONS = _load_regulations()
ORDERS: dict[str, dict] = _load_orders()


def reload_orders() -> None:
    """Перечитывает базу в тот же словарь, чтобы его видели все импорты."""
    ORDERS.clear()
    ORDERS.update(_load_orders())


def _tokens(text: str) -> list[str]:
    return re.findall(r"[0-9a-zа-яё-]{4,}", text.casefold().replace("ё", "е"))


def search_regulations(query: str) -> dict:
    """Ищет регламенты по словам запроса и возвращает до трёх документов."""
    tokens = _tokens(query or "")
    if not tokens:
        return {"found": []}
    scored: list[tuple[int, dict]] = []
    for document in REGULATIONS:
        title = _tokens(document["title"])
        body = _tokens(document["text"])
        code = document["code"].casefold().replace("ё", "е")
        score = 0
        for token in tokens:
            if token in title:
                score += 3
            if token in body:
                score += 1
            if token in code:
                score += 2
        if score:
            scored.append((score, document))
    scored.sort(key=lambda item: (-item[0], item[1]["code"]))
    found = []
    for _, document in scored[:3]:
        text = document["text"]
        if len(text) > 700:
            text = text[:700].rstrip() + "…"
        found.append(
            {"code": document["code"], "title": document["title"], "text": text}
        )
    return {"found": found}


def get_order(order_id: str) -> dict:
    """Возвращает копию карточки заказа или ошибку, если номера нет в базе."""
    item = ORDERS.get(str(order_id))
    if item is None:
        return {"error": "заказ не найден", "order_id": str(order_id)}
    return dict(item)
