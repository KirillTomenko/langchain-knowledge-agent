# LangChain Knowledge Agent

Демонстрационный проект: LangChain-агент с памятью, структурированным выводом и тремя кастомными инструментами. Специализируется на теме AI-разработки и помогает выбирать фреймворки, стеки и архитектурные подходы.

## Стек

| Компонент | Технология |
|---|---|
| LLM Framework | LangChain + LangGraph |
| Модель | GPT-4o-mini (через ProxyAPI) |
| Память | `MemorySaver` (InMemory) |
| Инструменты | 3 кастомных `@tool` |
| Формат ответа | `@dataclass` |

## Архитектура

```
main.py
├── SYSTEM_PROMPT          — роль и поведение агента
├── FRAMEWORK_DB           — база знаний по фреймворкам
├── ARCHITECTURE_TIPS      — советы по проектированию
├── STACK_RECOMMENDATIONS  — стеки под типы задач
│
├── get_framework_info()   — Tool: информация о фреймворке
├── evaluate_architecture()— Tool: советы по архитектуре ⭐ кастомный
├── recommend_stack()      — Tool: стек под задачу
│
├── AgentResponse          — dataclass формат ответа
├── build_agent()          — сборка агента с памятью
├── print_tool_calls()     — отладочный вывод вызванных tools
├── run_demo()             — режим: 3 готовых вопроса
├── run_chat()             — режим: интерактивный чат
└── main()                 — точка входа, выбор режима
```

## Инструменты (Tools)

### `get_framework_info(framework_name)`
Возвращает описание, плюсы, минусы и команду установки для фреймворка.  
Поддерживает: `langchain`, `llamaindex`, `haystack`, `semantic_kernel`.

### `evaluate_architecture(description)` ⭐
Кастомный инструмент. Принимает описание системы и возвращает 2–3 практических совета по архитектуре из базы знаний. Советы охватывают async, хранилища, тестирование, rate limiting и другие паттерны.

### `recommend_stack(task_type)`
Подбирает технологический стек под тип задачи.  
Поддерживает: `telegram_bot`, `rag_system`, `api_service`.

## Быстрый старт

```bash
# 1. Клонировать репозиторий
git clone https://github.com/KirillTomenko/langchain-knowledge-agent.git
cd langchain-knowledge-agent

# 2. Создать виртуальное окружение (Python 3.12)
py -3.12 -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/Mac

# 3. Установить зависимости
pip install -r requirements.txt

# 4. Настроить переменные окружения
copy .env.example .env
# Вписать OPENAI_API_KEY и OPENAI_BASE_URL в .env

# 5. Запустить агента
python main.py
```

При запуске скрипт спросит, в каком режиме работать:

```
Выбери режим:
  1 — демо-режим (3 готовых вопроса)
  2 — интерактивный чат (свои вопросы)
Введи 1 или 2:
```

## Режимы работы

### Демо-режим
Прогоняет три заранее заданных вопроса, чтобы быстро показать, как агент использует разные инструменты. Подходит для первого знакомства с проектом.

### Интерактивный чат
Позволяет писать собственные вопросы прямо в консоли и получать ответы в реальном времени. Память сохраняется в рамках сессии — агент помнит предыдущие сообщения и может отвечать с учётом контекста. Для выхода — команда `exit`.

```
👤 Ты: Какой стек выбрать для Telegram-бота с RAG?
🔧 Вызван инструмент: recommend_stack({'task_type': 'rag_system'})
🤖 Агент: 🛠 Стек для: rag_system ...

👤 Ты: А какие есть минусы у LangChain?
🔧 Вызван инструмент: get_framework_info({'framework_name': 'langchain'})
🤖 Агент: 📦 LANGCHAIN ...
```

Перед каждым ответом агента в консоли отображается строка `🔧 Вызван инструмент: ...` — она показывает, какой именно tool был использован и с какими аргументами. Если строки нет — агент ответил из общих знаний модели, без вызова инструментов.

## Пример вывода (демо-режим)

```
👤 Вопрос: Расскажи про LangChain — что это и когда использовать?
🤖 Агент: LangChain — это экосистема для построения агентов и RAG-систем...

👤 Вопрос: Посоветуй стек для RAG-системы с Telegram-ботом
🤖 Агент: Для RAG + Telegram рекомендую: FastAPI, LangChain, aiogram 3.x...
```

## Концепции из урока

- **Агент** — `create_react_agent` из LangGraph принимает модель, tools, память и промпт
- **Tools** — Python-функции с декоратором `@tool`, агент вызывает их самостоятельно
- **Память** — `MemorySaver` сохраняет историю диалога между вызовами
- **Структурированный вывод** — `@dataclass AgentResponse` фиксирует формат ответа
- **Thread ID** — каждая сессия имеет уникальный идентификатор для изоляции контекста

## Автор

**Kirill Tomenko** — Python Developer | AI Agents | Automation  
GitHub: [@KirillTomenko](https://github.com/KirillTomenko)  
Telegram: [@kirill_ai_lab](https://t.me/kirill_ai_lab)