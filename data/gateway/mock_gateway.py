"""Мок шлюза платёжного партнёра.

GET /payment_status — статус платежа.
POST /refund — возврат, ключ идемпотентности request_id.
GET /refund_count — сколько возвратов создано по заказу, без сбоев.
POST /reset — сброс состояния и генератора случайных чисел.

Примерно треть запросов к рабочим ручкам отвечает 429, 503, 500
или молчит дольше пяти секунд. Для записи 429 и 503 случаются до
создания возврата, 500 и таймаут — после. Ошибки воспроизводимы:
random.seed фиксирован, GATEWAY_FAIL_RATE=0 отключает их.
Заголовок X-Api-Key должен совпадать с PARTNER_API_KEY, по умолчанию demo-key.
"""

from __future__ import annotations

import json
import os
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HOST = "127.0.0.1"
PORT = 8010
ROOT = Path(__file__).resolve().parents[2]
ORDERS_PATH = ROOT / "data" / "orders.json"

FAIL_RATE = float(os.getenv("GATEWAY_FAIL_RATE", "0.33"))
SEED = int(os.getenv("GATEWAY_SEED", "42"))

REFUNDS: dict[str, int] = {}
SEEN: set[str] = set()
LOCK = threading.Lock()
ORDERS: dict[str, dict] = {}


def load_orders() -> None:
    raw = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    ORDERS.clear()
    ORDERS.update({str(item["order_id"]): item for item in raw})


def roll_failure() -> str:
    """ok либо один из сбоев. Доля задаётся GATEWAY_FAIL_RATE."""
    if FAIL_RATE <= 0:
        return "ok"
    roll = random.random()
    if roll >= FAIL_RATE:
        return "ok"
    slot = roll / FAIL_RATE
    if slot < 0.25:
        return "limit"
    if slot < 0.50:
        return "rejected"
    if slot < 0.75:
        return "crashed"
    return "hang"


def reset_state() -> None:
    with LOCK:
        REFUNDS.clear()
        SEEN.clear()
        random.seed(SEED)


class GatewayHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        return

    def _authorized(self) -> bool:
        expected = os.getenv("PARTNER_API_KEY", "demo-key")
        return self.headers.get("X-Api-Key") == expected

    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, BrokenPipeError):
            return

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if not self._authorized():
            self._reply(401, {"error": "unauthorized"})
            return
        order_id = parse_qs(url.query).get("order_id", ["?"])[0]
        if url.path == "/refund_count":
            with LOCK:
                count = REFUNDS.get(str(order_id), 0)
            self._reply(200, {"order_id": str(order_id), "count": count})
            return
        if url.path != "/payment_status":
            self._reply(404, {"error": "unknown path"})
            return
        outcome = roll_failure()
        if outcome == "limit":
            self._reply(429, {"error": "too many requests"})
            return
        if outcome == "rejected":
            self._reply(503, {"error": "temporarily unavailable"})
            return
        if outcome == "crashed":
            self._reply(500, {"error": "internal error"})
            return
        if outcome == "hang":
            threading.Event().wait(6)
            self._reply(200, {"order_id": str(order_id), "late": True})
            return
        order = ORDERS.get(str(order_id))
        if order is None:
            self._reply(404, {"error": "order not found", "order_id": str(order_id)})
            return
        self._reply(
            200,
            {
                "order_id": str(order_id),
                "status": order.get("payment_status", "paid"),
                "amount": order.get("amount"),
            },
        )

    def do_POST(self) -> None:
        url = urlparse(self.path)
        if not self._authorized():
            self._reply(401, {"error": "unauthorized"})
            return
        size = int(self.headers.get("Content-Length", "0") or 0)
        try:
            payload = json.loads(self.rfile.read(size) or b"{}")
        except json.JSONDecodeError:
            self._reply(400, {"error": "bad json"})
            return
        if url.path == "/reset":
            reset_state()
            self._reply(200, {"reset": True})
            return
        if url.path != "/refund":
            self._reply(404, {"error": "unknown path"})
            return
        order_id = str(payload.get("order_id", "?"))
        request_id = payload.get("request_id")
        with LOCK:
            if request_id and request_id in SEEN:
                self._reply(200, {"order_id": order_id, "duplicate": True})
                return
        outcome = roll_failure()
        if outcome == "limit":
            self._reply(429, {"error": "too many requests"})
            return
        if outcome == "rejected":
            self._reply(503, {"error": "temporarily unavailable"})
            return
        with LOCK:
            if request_id and request_id in SEEN:
                self._reply(200, {"order_id": order_id, "duplicate": True})
                return
            REFUNDS[order_id] = REFUNDS.get(order_id, 0) + 1
            if request_id:
                SEEN.add(str(request_id))
        if outcome == "crashed":
            self._reply(500, {"error": "internal error", "order_id": order_id})
            return
        if outcome == "hang":
            threading.Event().wait(6)
            self._reply(200, {"order_id": order_id, "late": True, "refund": "created"})
            return
        self._reply(200, {"order_id": order_id, "refund": "created"})


def main() -> None:
    load_orders()
    reset_state()
    server = ThreadingHTTPServer((HOST, PORT), GatewayHandler)
    print(f"mock gateway http://{HOST}:{PORT} fail_rate={FAIL_RATE}")
    server.serve_forever()


if __name__ == "__main__":
    main()
