"""
LangChain Knowledge Agent — демонстрационный проект.
Агент специализируется на теме искусственного интеллекта и LLM-разработке.
Использует структурированный вывод, память и кастомные tools.
"""

import os
import random
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

load_dotenv()

# ─────────────────────────────────────────────
# Системный промпт
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """
Ты — опытный AI-разработчик и технический наставник.
Специализируешься на практическом применении LLM, построении агентов и RAG-систем.

Отвечай чётко и по делу. Используй доступные инструменты, когда нужны конкретные данные.
Если пользователь спрашивает о фреймворке или технологии — вызывай get_framework_info.
Если пользователь хочет оценить архитектуру — вызывай evaluate_architecture.
Для подбора стека под задачу — вызывай recommend_stack.

Отвечай на том языке, на котором задан вопрос.
""".strip()

# ─────────────────────────────────────────────
# База знаний (статическая, без внешних API)
# ─────────────────────────────────────────────

FRAMEWORK_DB: dict[str, dict] = {
    "langchain": {
        "description": "Экосистема для построения агентов, цепочек и систем с памятью.",
        "best_for": ["агенты", "RAG", "быстрый прототип", "multi-tool"],
        "pros": ["Огромная экосистема", "Отличная документация", "LangGraph для сложных графов"],
        "cons": ["API быстро меняется", "Избыточен для простых задач"],
        "install": "pip install langchain langchain-openai langgraph",
    },
    "llamaindex": {
        "description": "Фреймворк для индексации документов и связки с LLM.",
        "best_for": ["RAG по документам", "корпоративный поиск", "многоисточниковые системы"],
        "pros": ["Лучший в классе для RAG", "Много адаптеров источников данных"],
        "cons": ["Сложнее для интерактивных агентов", "Меньше community"],
        "install": "pip install llama-index",
    },
    "haystack": {
        "description": "Pipeline-фреймворк для поиска и QA-систем.",
        "best_for": ["enterprise поиск", "retrieval QA", "интеграция с Elasticsearch"],
        "pros": ["Стабильная архитектура", "Надёжен в продакшене"],
        "cons": ["Менее гибок для динамических агентов", "Сложнее начать"],
        "install": "pip install haystack-ai",
    },
    "semantic_kernel": {
        "description": "Фреймворк от Microsoft для управления цепочками и функциями.",
        "best_for": ["Azure-экосистема", "C#/.NET проекты", "enterprise MS-stack"],
        "pros": ["Глубокая интеграция с Azure OpenAI", "Поддержка .NET и Python"],
        "cons": ["Тяжеловесен вне Azure", "Меньше гибкости для нестандартных задач"],
        "install": "pip install semantic-kernel",
    },
}

ARCHITECTURE_TIPS: list[str] = [
    "Разделяй retrieval и generation — не смешивай логику поиска с промптом.",
    "Используй async везде, где есть I/O: FastAPI + aiogram + async LLM клиент.",
    "Храни векторы отдельно от метаданных: ChromaDB/Pinecone для векторов, PostgreSQL для остального.",
    "Всегда добавляй rate limiting перед LLM-вызовами — защита от перерасхода токенов.",
    "Логируй каждый вызов инструмента с latency и результатом — это ускорит отладку.",
    "Тестируй агентов через pytest с моками LLM — не трать токены на юнит-тесты.",
    "Для production RAG: chunk size 512-1024 токенов с перекрытием 10-20%.",
    "Thread ID в LangGraph — не забудь передавать его для корректной работы памяти.",
]

STACK_RECOMMENDATIONS: dict[str, dict] = {
    "telegram_bot": {
        "core": ["aiogram 3.x", "LangChain", "OpenAI API"],
        "storage": ["SQLite (прототип)", "PostgreSQL (продакшн)"],
        "extras": ["Redis для rate limiting", "Docker для деплоя"],
        "note": "Используй AiohttpSession(proxy=...) для работы через SOCKS5.",
    },
    "rag_system": {
        "core": ["FastAPI", "LangChain / LlamaIndex", "OpenAI Embeddings"],
        "storage": ["ChromaDB или Pinecone", "PostgreSQL для метаданных"],
        "extras": ["Alembic для миграций", "pytest для тестов", "Docker Compose"],
        "note": "Для корпоративного RAG: LlamaIndex даст больше адаптеров источников.",
    },
    "api_service": {
        "core": ["FastAPI", "Pydantic v2", "OpenAI API"],
        "storage": ["SQLite (MVP)", "PostgreSQL + asyncpg"],
        "extras": ["GitHub Actions CI/CD", "Loki + Grafana для логов"],
        "note": "Добавь /health и /metrics эндпоинты с первого дня.",
    },
}

# ─────────────────────────────────────────────
# Tools
# ─────────────────────────────────────────────

@tool
def get_framework_info(framework_name: str) -> str:
    """
    Возвращает информацию о LLM-фреймворке: описание, плюсы, минусы, команду установки.
    Поддерживает: langchain, llamaindex, haystack, semantic_kernel.
    """
    key = framework_name.lower().replace(" ", "_").replace("-", "_")
    data = FRAMEWORK_DB.get(key)

    if not data:
        available = ", ".join(FRAMEWORK_DB.keys())
        return f"Фреймворк '{framework_name}' не найден. Доступные: {available}"

    pros = "\n  + ".join(data["pros"])
    cons = "\n  - ".join(data["cons"])
    best = ", ".join(data["best_for"])

    return (
        f"📦 {framework_name.upper()}\n"
        f"{data['description']}\n\n"
        f"✅ Лучше всего для: {best}\n\n"
        f"Плюсы:\n  + {pros}\n\n"
        f"Минусы:\n  - {cons}\n\n"
        f"Установка: {data['install']}"
    )


@tool
def evaluate_architecture(description: str) -> str:
    """
    Оценивает описание архитектуры AI-системы и даёт 2-3 практических совета.
    Передай краткое описание системы, которую строишь.
    """
    tips = random.sample(ARCHITECTURE_TIPS, k=min(3, len(ARCHITECTURE_TIPS)))
    formatted = "\n".join(f"  • {t}" for t in tips)

    return (
        f"Архитектурный разбор для: «{description}»\n\n"
        f"Рекомендации:\n{formatted}\n\n"
        f"Если хочешь детальный разбор конкретного компонента — уточни."
    )


@tool
def recommend_stack(task_type: str) -> str:
    """
    Рекомендует технологический стек под задачу.
    Типы задач: telegram_bot, rag_system, api_service.
    """
    key = task_type.lower().replace(" ", "_").replace("-", "_")
    data = STACK_RECOMMENDATIONS.get(key)

    if not data:
        available = ", ".join(STACK_RECOMMENDATIONS.keys())
        return f"Тип задачи '{task_type}' не распознан. Доступные: {available}"

    core = ", ".join(data["core"])
    storage = ", ".join(data["storage"])
    extras = ", ".join(data["extras"])

    return (
        f"🛠 Стек для: {task_type}\n\n"
        f"Ядро: {core}\n"
        f"Хранилище: {storage}\n"
        f"Дополнительно: {extras}\n\n"
        f"💡 {data['note']}"
    )


# ─────────────────────────────────────────────
# Формат ответа
# ─────────────────────────────────────────────

@dataclass
class AgentResponse:
    answer: str
    tool_used: str | None = None


# ─────────────────────────────────────────────
# Сборка агента
# ─────────────────────────────────────────────

def build_agent() -> Any:
    model = ChatOpenAI(
        model="gpt-4o-mini",
        max_tokens=1500,
        base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    tools = [get_framework_info, evaluate_architecture, recommend_stack]
    memory = MemorySaver()

    agent = create_react_agent(
        model=model,
        tools=tools,
        checkpointer=memory,
        prompt=SYSTEM_PROMPT,
    )
    return agent


# ─────────────────────────────────────────────
# Вспомогательная функция: показать, какие tools вызвал агент
# ─────────────────────────────────────────────

def print_tool_calls(result: dict) -> None:
    """Печатает, какие инструменты были вызваны в рамках одного ответа."""
    for msg in result["messages"]:
        if hasattr(msg, "tool_calls") and msg.tool_calls:
            for call in msg.tool_calls:
                print(f"   🔧 Вызван инструмент: {call['name']}({call['args']})")


# ─────────────────────────────────────────────
# Демо-режим: прогон заранее заданных вопросов
# ─────────────────────────────────────────────

def run_demo() -> None:
    agent = build_agent()
    config = {"configurable": {"thread_id": "demo-session-1"}}

    queries = [
        "Расскажи про LangChain — что это и когда использовать?",
        "Посоветуй стек для RAG-системы с Telegram-ботом",
        "Я строю FastAPI + ChromaDB + aiogram систему. Дай советы по архитектуре.",
    ]

    print("=" * 60)
    print("LangChain Knowledge Agent — демонстрация")
    print("=" * 60)

    for query in queries:
        print(f"\n👤 Вопрос: {query}")
        print("-" * 40)

        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
        )

        print_tool_calls(result)

        last_message = result["messages"][-1]
        print(f"🤖 Агент: {last_message.content}")
        print()


# ─────────────────────────────────────────────
# Интерактивный режим: живой чат в консоли
# ─────────────────────────────────────────────

def run_chat() -> None:
    agent = build_agent()
    config = {"configurable": {"thread_id": "interactive-session-1"}}

    print("=" * 60)
    print("LangChain Knowledge Agent — интерактивный чат")
    print("Пиши свои вопросы. Команда 'exit' — выход.")
    print("=" * 60)

    while True:
        query = input("\n👤 Ты: ").strip()

        if not query:
            continue
        if query.lower() in {"exit", "quit", "выход"}:
            print("Чат завершён.")
            break

        result = agent.invoke(
            {"messages": [{"role": "user", "content": query}]},
            config=config,
        )

        print_tool_calls(result)

        last_message = result["messages"][-1]
        print(f"🤖 Агент: {last_message.content}")


# ─────────────────────────────────────────────
# Точка входа: выбор режима
# ─────────────────────────────────────────────

def main() -> None:
    print("Выбери режим:")
    print("  1 — демо-режим (3 готовых вопроса)")
    print("  2 — интерактивный чат (свои вопросы)")

    choice = input("Введи 1 или 2: ").strip()

    if choice == "2":
        run_chat()
    else:
        run_demo()


if __name__ == "__main__":
    main()