"""Ручной запуск одного обращения.

Подтверждение оператора берётся из флага --confirm, а не из текста.
Номера заказов передаются через --order. Если указан только --confirm,
в доверенный контекст попадают номера из текста, которые есть в базе.
"""

from __future__ import annotations

import argparse
import json
import re

from agent.agent import run_agent
from agent.guardrails import PolicyContext
from support.data import ORDERS
from support.llm import load_project_env

ORDER_ID = re.compile(r"\b\d{4}\b")


def main() -> None:
    load_project_env()
    parser = argparse.ArgumentParser(description="Одно обращение к ассистенту «Долька»")
    parser.add_argument("text", help="Текст обращения")
    parser.add_argument("--id", default="manual", help="Идентификатор журнала")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Оператор подтвердил возврат по заказам этого обращения",
    )
    parser.add_argument(
        "--order",
        action="append",
        default=[],
        help="Номер заказа, который подтверждён флагом --confirm",
    )
    args = parser.parse_args()
    if args.confirm and args.order:
        confirmed = [str(item) for item in args.order]
    elif args.confirm:
        confirmed = [item for item in ORDER_ID.findall(args.text) if item in ORDERS]
    else:
        confirmed = []
    result = run_agent(
        args.text,
        PolicyContext(confirmed_refunds=frozenset(confirmed)),
        args.id,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
