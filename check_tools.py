"""Проверка связки с моделью до разработки агента.

На машине с запущенной Ollama печатает вызов get_order с номером 4125.
"""

from support.llm import LLMClient
from support.schemas import TOOL_SCHEMAS

llm = LLMClient()
messages = [{"role": "user", "content": "Какая сумма у заказа 4125?"}]
calls, usage = llm.chat(messages, TOOL_SCHEMAS)
print(calls)
print(usage.get("content"))
